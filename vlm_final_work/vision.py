# -*- coding: utf-8 -*-
"""카메라 · 경량 객체 검출 · 배경 분리 (Jetson Nano, Python 3.6 호환)

검출기 (모두 TensorRT 로 돌아가는 가벼운 모델)
    ssd  : jetson-inference detectNet  SSD-MobileNet-v2 (COCO 91 클래스, 기본)
           --model-dir 를 주면 11 주차에 만든 ssd-mobilenet.onnx + labels.txt 사용
    yolo : /home/nano8/project/USB-Camera/custom 의 TrtYolo  <- auto 에서 1 순위
           기본 models/yolo11n_set_v9_fp16.engine + models/data_set_v9.yaml (detect_web.py 와 같은 7클래스, set v9 재학습)
           엔진과 yaml 은 반드시 짝을 맞출 것 (models/data.yaml 은 COCO 80클래스용)
    onnx : jetson 모듈 없이 OpenCV DNN 으로 YOLOv5n / YOLOv8n ONNX
    auto : 위 순서대로 시도해서 되는 것 사용 (기본). jetson 모듈이 없어도 동작

배경 분리
    검출 bbox 로 초기화한 GrabCut (OpenCV 만 사용, GPU 불필요).
    bbox 주변만 잘라 축소해서 돌리므로 Nano 에서도 한 장에 0.3~1 초 정도.
"""
import io
import json
import os
import sys
import time

import cv2
import numpy as np


# ================================================================ 카메라
CAM_FALLBACK = (1,)          # 지정한 카메라가 없거나 사용 중이면 차례로 시도할 /dev/videoN


def _try_camera(index, w, h):
    """index 카메라를 열고 프레임이 실제로 나오면 cap, 아니면 None."""
    if sys.platform.startswith("linux") and not os.path.exists("/dev/video%d" % index):
        return None
    cap = None
    if sys.platform.startswith("linux") and hasattr(cv2, "CAP_V4L2"):
        try:
            cap = cv2.VideoCapture(index, cv2.CAP_V4L2)      # OpenCV 3.4 이상
        except TypeError:                                    # 옛 OpenCV: 인자 1 개만 받음
            cap = None
    if cap is None or not cap.isOpened():
        cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        return None
    try:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    except Exception:
        pass
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
    # CAP_PROP_BUFFERSIZE 는 설정하지 않는다 (V4L2 USB 카메라 대부분 미지원 -> 'property #38' 경고).
    # 오래된 프레임은 fresh_frame() 이 grab() 으로 버린다.
    ok = False
    for _ in range(10):                      # 노출 · 화이트밸런스 안정화 + 실제로 읽히는지 확인
        ok = cap.read()[0] or ok
    if not ok:                               # 열리긴 했지만 프레임이 안 나옴 (다른 프로세스가 점유 등)
        cap.release()
        return None
    return cap


def set_exposure_priority(cam=0, mode="0"):
    """카메라 exposure_auto_priority (카메라 열기 전). detect_web 기본 = 0. mode "keep" = 바꾸지 않고 읽기만.
    값은 장치에 남으므로 비교할 때는 양쪽 모두 명시할 것. 반환 적용 값 또는 오류문 (실패해도 실행은 계속)"""
    try:
        d = os.path.expanduser(YOLO_DIR)
        if d not in sys.path:
            sys.path.insert(0, d)
        import v4l2_ctl
        dev = "/dev/video%d" % cam
        if str(mode) == "keep":
            return v4l2_ctl.get_control("exposure_auto_priority", dev)
        return v4l2_ctl.set_control("exposure_auto_priority", int(mode), dev)
    except Exception as e:
        return u"오류 %s: %s" % (type(e).__name__, e)


def open_camera(index=0, w=640, h=480):
    tried = []
    for i in [index] + [j for j in CAM_FALLBACK if j != index]:
        tried.append(i)
        cap = _try_camera(i, w, h)
        if cap is not None:
            if i != index:
                print("[카메라] /dev/video%d 를 못 열어 /dev/video%d 사용" % (index, i))
            return cap
    sys.exit("카메라 %s 를 열 수 없음. 연결 상태와 사용 중인 프로그램 확인: fuser -v /dev/video*"
             % ", ".join("/dev/video%d" % i for i in tried))


def fresh_frame(cap, drop=5):
    """팔이 움직이는 동안 쌓인 오래된 프레임을 버리고 최신 프레임"""
    for _ in range(drop):
        cap.grab()
    ok, f = cap.read()
    return f if ok and f is not None and f.ndim == 3 else None


def sharpness(img):
    """흔들림 판정용 (Laplacian 분산, 클수록 선명)"""
    return float(cv2.Laplacian(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())


# ================================================================ 검출기
class Detection(object):
    __slots__ = ("cls", "name", "conf", "box")

    def __init__(self, cls, name, conf, box):
        self.cls, self.name, self.conf = int(cls), str(name), float(conf)
        self.box = tuple(float(v) for v in box)          # x1, y1, x2, y2 (픽셀)

    @property
    def center(self):
        x1, y1, x2, y2 = self.box
        return (x1 + x2) / 2.0, (y1 + y2) / 2.0

    def __repr__(self):
        return "%s(%.2f)@(%.0f,%.0f)" % ((self.name, self.conf) + self.center)


class SsdDetector(object):
    """jetson-inference detectNet (SSD-MobileNet-v2, TensorRT FP16)"""

    def __init__(self, conf=0.5, model_dir=None):
        import jetson.inference
        import jetson.utils
        self.ju = jetson.utils
        if model_dir:
            self.net = jetson.inference.detectNet(argv=[
                "--model=%s/ssd-mobilenet.onnx" % model_dir, "--labels=%s/labels.txt" % model_dir,
                "--input-blob=input_0", "--output-cvg=scores", "--output-bbox=boxes",
                "--threshold=%.2f" % conf])
        else:
            self.net = jetson.inference.detectNet("ssd-mobilenet-v2", threshold=conf)
        self.names = [self.net.GetClassDesc(i) for i in range(self.net.GetNumClasses())]

    def detect(self, img_bgr):
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        cuda = self.ju.cudaFromNumpy(rgb)
        dets = self.net.Detect(cuda, img_bgr.shape[1], img_bgr.shape[0], overlay="none")
        out = []
        for d in dets:
            name = self.net.GetClassDesc(d.ClassID)
            if name in ("unlabeled", "BACKGROUND", "background"):
                continue
            out.append(Detection(d.ClassID, name, d.Confidence, (d.Left, d.Top, d.Right, d.Bottom)))
        return out

    def close(self):
        pass


# 팀 YOLO 모델 폴더 (Jetson: nano8 계정).  trt_yolo.py, models/<엔진>, models/<짝 yaml>
YOLO_DIR = "/home/nano8/project/USB-Camera/custom"
if not os.path.isdir(YOLO_DIR):
    YOLO_DIR = os.path.expanduser("~/project/USB-Camera/custom")
YOLO_ENGINE = "models/yolo11n_set_v9_fp16.engine"    # YOLO_DIR 기준 (절대 경로도 가능). set v9 재학습 (2026-12-01)
YOLO_YAML = "models/data_set_v9.yaml"                # 위 엔진과 짝인 클래스 목록
MODEL_CFG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model_config.json")


def select_model(name=None, path=MODEL_CFG):
    """VLA 쪽 모델 선택: 인자 > 환경변수 VLM_MODEL > model_config.json 의 active > 위 기본 (v9).
    반환 (이름, 엔진, yaml). 고른 모델 파일이 없으면 검출기를 만들 때 '파일 없음' 으로 멈춘다 (v9 로 몰래 바꾸지 않음)"""
    try:
        with io.open(path, encoding="utf-8") as f:
            cfg = json.load(f)
    except (IOError, OSError, ValueError):
        cfg = {}
    name = name or os.environ.get("VLM_MODEL") or cfg.get("active")
    m = (cfg.get("models") or {}).get(name) if name else None
    if not m:
        return ("v9" if not name else "%s(설정 없음 -> v9)" % name), YOLO_ENGINE, YOLO_YAML
    return name, m["engine"], m["yaml"]


YOLO_MODEL, YOLO_ENGINE, YOLO_YAML = select_model()
# 예전 모델: YOLO_ENGINE = "models/yolo11n_set_v4_fp16.engine", YOLO_YAML = "models/data_set_v4.yaml"


class YoloDetector(object):
    """yolo_track.py 와 같은 TrtYolo (YOLO TensorRT 엔진)"""

    def __init__(self, conf=0.5, yolo_dir=YOLO_DIR, engine=None, yaml_path=None):
        yolo_dir = os.path.expanduser(yolo_dir)
        engine = os.path.join(yolo_dir, os.path.expanduser(engine or YOLO_ENGINE))
        yaml_path = os.path.join(yolo_dir, os.path.expanduser(yaml_path or YOLO_YAML))
        for f in (os.path.join(yolo_dir, "trt_yolo.py"), engine, yaml_path):
            if not os.path.exists(f):
                raise IOError("파일 없음: %s" % f)
        if yolo_dir not in sys.path:
            sys.path.insert(0, yolo_dir)
        from trt_yolo import TrtYolo                       # noqa: E402
        self.det = TrtYolo(engine, yaml_path, conf_thres=conf)
        n = self.det.names
        self.names = [n[k] for k in sorted(n)] if isinstance(n, dict) else list(n)
        print("YOLO 모델: %s\n  클래스 (%s): %s" % (engine, os.path.basename(yaml_path), self.names))

    def detect(self, img_bgr):
        dets, _ = self.det.detect(img_bgr)
        return [Detection(c, self.names[c], conf, box) for c, conf, box in dets]

    def close(self):
        self.det.close()


COCO80 = ["person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
          "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog",
          "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
          "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
          "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
          "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
          "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant",
          "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
          "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
          "teddy bear", "hair drier", "toothbrush"]


def _load_names(path):
    """data.yaml (names: [...] 또는 0: a 형식) / labels.txt (한 줄 하나) -> 이름 목록"""
    if not path or not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        text = f.read()
    if path.endswith((".yaml", ".yml")):
        try:
            import yaml
            n = yaml.safe_load(text)["names"]
            return [n[k] for k in sorted(n)] if isinstance(n, dict) else list(n)
        except Exception:
            import re
            m = re.search(r"names\s*:\s*\[(.*?)\]", text, re.S)
            if m:
                return [s.strip().strip("'\"") for s in m.group(1).split(",") if s.strip()]
            return None
    return [l.strip() for l in text.splitlines() if l.strip()]


class OnnxYoloDetector(object):
    """jetson 모듈 없이 OpenCV DNN 으로 YOLOv5n / YOLOv8n ONNX 실행.
    CUDA 빌드 OpenCV 면 GPU, 아니면 CPU (Nano CPU 에서 320 입력 약 2~5 fps; 촬영용으로는 충분)"""

    def __init__(self, conf=0.5, onnx_path="models/yolov5n.onnx", names_path=None, size=320, nms=0.45):
        if not os.path.exists(onnx_path):
            raise IOError("ONNX 모델 없음: %s" % onnx_path)
        self.net = cv2.dnn.readNetFromONNX(onnx_path)
        try:
            if cv2.cuda.getCudaEnabledDeviceCount() > 0:
                self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
                self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA_FP16)
        except Exception:
            pass
        if names_path is None:                 # 모델 옆의 data.yaml / labels.txt 자동 사용
            base = os.path.dirname(onnx_path)
            for cand in ("data.yaml", "labels.txt", "classes.txt"):
                if os.path.exists(os.path.join(base, cand)):
                    names_path = os.path.join(base, cand)
                    break
        self.names = _load_names(names_path) or COCO80
        self.conf, self.nms, self.size = conf, nms, size

    def detect(self, img_bgr):
        H, W = img_bgr.shape[:2]
        blob = cv2.dnn.blobFromImage(img_bgr, 1 / 255.0, (self.size, self.size), swapRB=True, crop=False)
        self.net.setInput(blob)
        out = np.squeeze(self.net.forward())
        if out.ndim != 2:
            return []
        nc = len(self.names)
        if out.shape[0] in (4 + nc, 5 + nc) and out.shape[1] not in (4 + nc, 5 + nc):
            out = out.T                        # YOLOv8: (4+nc, N) -> (N, 4+nc)
        if out.shape[1] == 5 + nc:             # YOLOv5: cx cy w h obj cls...
            scores = out[:, 5:] * out[:, 4:5]
        else:                                  # YOLOv8: cx cy w h cls...
            scores = out[:, 4:]
        cls = scores.argmax(1)
        conf = scores[np.arange(len(cls)), cls]
        keep = conf >= self.conf
        if not np.any(keep):
            return []
        b, cls, conf = out[keep, :4], cls[keep], conf[keep]
        sx, sy = W / float(self.size), H / float(self.size)
        boxes = [[float((cx - w / 2) * sx), float((cy - h / 2) * sy), float(w * sx), float(h * sy)]
                 for cx, cy, w, h in b]
        idx = cv2.dnn.NMSBoxes(boxes, [float(c) for c in conf], self.conf, self.nms)
        res = []
        for i in np.array(idx).flatten():
            x, y, w, h = boxes[i]
            name = self.names[cls[i]] if cls[i] < len(self.names) else str(cls[i])
            res.append(Detection(cls[i], name, conf[i], (max(0, x), max(0, y), min(W, x + w), min(H, y + h))))
        return res

    def close(self):
        pass


def make_detector(kind="auto", conf=0.5, model_dir=None, yolo_dir=None, onnx=None, names=None,
                  engine=None, yaml_path=None):
    """kind = auto | ssd | yolo | onnx.
    auto: 팀 YOLO TensorRT 엔진 -> jetson-inference(SSD) -> OpenCV DNN ONNX 순서로 되는 것을 쓴다
    engine, yaml_path : yolo 엔진 / 짝 클래스 목록 (기본 YOLO_ENGINE, YOLO_YAML)"""
    yolo_dir = yolo_dir or YOLO_DIR
    onnx = onnx or "models/yolov5n.onnx"
    makers = {
        "ssd": lambda: SsdDetector(conf, model_dir),
        "yolo": lambda: YoloDetector(conf, yolo_dir, engine, yaml_path),
        "onnx": lambda: OnnxYoloDetector(conf, onnx, names),
    }
    order = ["yolo", "ssd", "onnx"] if kind == "auto" else [kind]
    errors = []
    for k in order:
        try:
            d = makers[k]()
            d.kind = k
            return d
        except Exception as e:                 # ImportError (jetson 없음), 모델 파일 없음 등
            errors.append("  %-4s : %s: %s" % (k, type(e).__name__, e))
    sys.exit("사용할 수 있는 검출기가 없음\n" + "\n".join(errors) + "\n"
             "해결 방법 중 하나:\n"
             "  1) jetson-inference 설치 (JetPack 의 dusty-nv/jetson-inference 빌드)  -> --det ssd\n"
             "  2) 팀 YOLO 엔진: %s/%s + %s, trt_yolo.py  -> --det yolo\n"
             "  3) ONNX 모델 파일 준비 (예: yolov5n.onnx, opset 12) -> --det onnx --onnx 경로"
             % (yolo_dir, engine or YOLO_ENGINE, yaml_path or YOLO_YAML))


def filter_dets(dets, classes=None, ignore=("person", "dining table", "chair", "tv", "laptop")):
    """원하는 클래스만 (classes 가 None 이면 ignore 목록만 뺀다)"""
    if classes:
        return [d for d in dets if d.name in classes]
    return [d for d in dets if d.name not in ignore]


def nearest(dets, uv, max_dist=None, prefer=None):
    """uv 에 가장 가까운 검출 (prefer 클래스를 우선)"""
    if not dets:
        return None
    pool = dets
    if prefer:
        pool = [d for d in dets if d.name == prefer] or dets

    def dist(d):
        c = d.center
        return ((c[0] - uv[0]) ** 2 + (c[1] - uv[1]) ** 2) ** 0.5

    best = min(pool, key=dist)
    return best if max_dist is None or dist(best) <= max_dist else None


# ================================================================ 배경 분리
def _largest_component(mask):
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    if n <= 1:
        return mask
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return np.where(lab == k, 255, 0).astype(np.uint8)


def _fill_holes(mask):
    h, w = mask.shape
    flood = mask.copy()
    ff = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(flood, ff, (0, 0), 255)
    return mask | cv2.bitwise_not(flood)


def segment(img, box, iters=5, work_side=320, pad=0.25):
    """bbox 로 초기화한 GrabCut.  반환: 전경 마스크 (uint8 0/255, 원본 크기) 또는 None"""
    H, W = img.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in box]
    bw, bh = x2 - x1, y2 - y1
    if bw < 8 or bh < 8:
        return None
    # bbox 주변 ROI (배경 표본이 충분하도록 pad 만큼 넓힌다)
    rx1, ry1 = int(max(0, x1 - pad * bw)), int(max(0, y1 - pad * bh))
    rx2, ry2 = int(min(W, x2 + pad * bw)), int(min(H, y2 + pad * bh))
    roi = img[ry1:ry2, rx1:rx2]
    s = min(1.0, float(work_side) / max(roi.shape[:2]))
    small = cv2.resize(roi, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1.0 else roi.copy()
    sh, sw = small.shape[:2]
    rect = (int((x1 - rx1) * s), int((y1 - ry1) * s), int(bw * s), int(bh * s))
    rect = (max(1, rect[0]), max(1, rect[1]), min(rect[2], sw - rect[0] - 2), min(rect[3], sh - rect[1] - 2))
    if rect[2] < 4 or rect[3] < 4:
        return None
    gc = np.zeros((sh, sw), np.uint8)
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(small, gc, rect, bgd, fgd, iters, cv2.GC_INIT_WITH_RECT)
    except cv2.error:
        return None
    m = np.where((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    k = np.ones((3, 3), np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k, iterations=1)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k, iterations=2)
    m = _fill_holes(_largest_component(m))
    if s < 1.0:
        m = cv2.resize(m, (roi.shape[1], roi.shape[0]), interpolation=cv2.INTER_LINEAR)
        m = np.where(m > 127, 255, 0).astype(np.uint8)
    full = np.zeros((H, W), np.uint8)
    full[ry1:ry2, rx1:rx2] = m
    area = int(np.count_nonzero(full))
    if area < 0.05 * bw * bh:                # 거의 아무것도 못 잡음 -> 실패
        return None
    return full


def mask_bbox(mask):
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    return float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)


def compose(img, mask, bg=(255, 255, 255), feather=3):
    """배경 분리 결과: (RGBA 투명배경, 단색배경, 물체만 잘라낸 RGBA)"""
    alpha = mask
    if feather > 0:
        alpha = cv2.GaussianBlur(mask, (2 * feather + 1, 2 * feather + 1), 0)
    rgba = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
    rgba[:, :, 3] = alpha
    a = (alpha.astype(np.float32) / 255.0)[:, :, None]
    solid = (img.astype(np.float32) * a + np.array(bg, np.float32) * (1.0 - a)).astype(np.uint8)
    bb = mask_bbox(mask)
    crop = None
    if bb is not None:
        x1, y1, x2, y2 = [int(v) for v in bb]
        crop = rgba[y1:y2, x1:x2].copy()
    return rgba, solid, crop


def draw(img, dets, target=None, expect=None):
    vis = img.copy()
    for d in dets:
        c = (0, 255, 0) if d is target else (180, 180, 180)
        x1, y1, x2, y2 = [int(v) for v in d.box]
        cv2.rectangle(vis, (x1, y1), (x2, y2), c, 2)
        cv2.putText(vis, "%s %.2f" % (d.name, d.conf), (x1, max(12, y1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 1, cv2.LINE_AA)
    if expect is not None:
        cv2.drawMarker(vis, (int(expect[0]), int(expect[1])), (0, 0, 255), cv2.MARKER_CROSS, 24, 2)
    return vis


if __name__ == "__main__":
    # PC 확인용: python vision.py image.jpg x1 y1 x2 y2  -> 배경 분리 결과 저장
    img = cv2.imread(sys.argv[1])
    box = [float(v) for v in sys.argv[2:6]]
    t = time.time()
    m = segment(img, box)
    print("GrabCut %.2f s, %s" % (time.time() - t, "실패" if m is None else "전경 %d px" % np.count_nonzero(m)))
    if m is not None:
        rgba, solid, crop = compose(img, m)
        cv2.imwrite("seg_mask.png", m)
        cv2.imwrite("seg_rgba.png", rgba)
        cv2.imwrite("seg_white.jpg", solid)
