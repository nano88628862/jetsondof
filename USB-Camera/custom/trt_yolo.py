#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""TensorRT YOLOv8 검출기 (NMS 없이 export 된 모델용). PyCUDA 없이 ctypes 로 libcudart 사용.

자가 점검:  python3 trt_yolo.py [models/best.engine] [이미지.jpg]
  -> 엔진 로드, 입력/출력 이름·shape·dtype 출력, 실제 추론 1회, 검출 결과 출력
"""
import ctypes
import json
import os
import sys
import time

import cv2
import numpy as np
import tensorrt as trt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from check_yolo_export import read_yaml_names  # noqa: E402  (PyYAML 없이 names 읽기, 기존 코드 재사용)

DEFAULT_ENGINE = os.path.join(HERE, "models", "yolo11n_fp16.engine")
DEFAULT_YAML = os.path.join(HERE, "models", "data.yaml")


# ------------------------------------------------------------------ CUDA (ctypes)
def _load_cudart():
    cands = ["libcudart.so", "libcudart.so.10.2",
             "/usr/local/cuda/lib64/libcudart.so.10.2",
             "/usr/local/cuda-10.2/targets/aarch64-linux/lib/libcudart.so.10.2"]
    for c in cands:
        try:
            lib = ctypes.CDLL(c)
            break
        except OSError:
            continue
    else:
        raise OSError("libcudart 를 찾을 수 없습니다 (cuda-cudart-10-2 설치 확인)")
    lib.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
    lib.cudaFree.argtypes = [ctypes.c_void_p]
    lib.cudaMemcpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    lib.cudaGetErrorString.restype = ctypes.c_char_p
    return lib


_cudart = None
H2D, D2H = 1, 2


def _ck(err, what):
    if err != 0:
        raise RuntimeError("{} 실패: CUDA 오류 {} ({})".format(
            what, err, _cudart.cudaGetErrorString(err).decode()))


# ------------------------------------------------------------------ 검출기
class TrtYolo:
    def __init__(self, engine_path=DEFAULT_ENGINE, yaml_path=DEFAULT_YAML,
                 conf_thres=0.25, iou_thres=0.45):
        global _cudart
        if _cudart is None:
            _cudart = _load_cudart()
        self.names = read_yaml_names(yaml_path)
        self.conf_thres, self.iou_thres = conf_thres, iou_thres
        self.logger = trt.Logger(trt.Logger.WARNING)
        trt.init_libnvinfer_plugins(self.logger, "")
        with open(engine_path, "rb") as f, trt.Runtime(self.logger) as rt:
            self.engine = rt.deserialize_cuda_engine(f.read())
        if self.engine is None:
            raise RuntimeError("엔진 로드 실패: {} (이 보드/TensorRT 버전에서 만든 엔진인지 확인)".format(engine_path))
        self.ctx = self.engine.create_execution_context()
        self.bindings, self.dptr, self.host = [], [], {}
        self.inputs, self.outputs = [], []
        for i in range(self.engine.num_bindings):
            name = self.engine.get_binding_name(i)
            shape = tuple(self.engine.get_binding_shape(i))
            dtype = trt.nptype(self.engine.get_binding_dtype(i))
            if any(d < 0 for d in shape):
                raise RuntimeError("동적 shape 엔진은 지원하지 않습니다: {} {}".format(name, shape))
            host = np.empty(shape, dtype=dtype)
            p = ctypes.c_void_p()
            _ck(_cudart.cudaMalloc(ctypes.byref(p), host.nbytes), "cudaMalloc")
            self.dptr.append(p)
            self.bindings.append(p.value)
            self.host[name] = host
            info = {"index": i, "name": name, "shape": shape, "dtype": np.dtype(dtype).name}
            (self.inputs if self.engine.binding_is_input(i) else self.outputs).append(info)
        if len(self.inputs) != 1 or len(self.outputs) != 1:
            raise RuntimeError("입력 1개/출력 1개 엔진이어야 합니다: {} / {}".format(self.inputs, self.outputs))
        self.in_info, self.out_info = self.inputs[0], self.outputs[0]
        _, c, self.in_h, self.in_w = self.in_info["shape"]
        # 출력 해석: (1, 4+nc, N) 또는 (1, N, 4+nc)
        oshape = self.out_info["shape"]
        nc4 = 4 + len(self.names)
        if len(oshape) == 3 and oshape[1] == nc4:
            self.out_transpose = True
        elif len(oshape) == 3 and oshape[2] == nc4:
            self.out_transpose = False
        else:
            raise RuntimeError("출력 shape {} 가 4+클래스수({}) 와 맞지 않습니다. data.yaml 클래스 수 확인".format(
                oshape, nc4))

    def close(self):
        for p in self.dptr:
            _cudart.cudaFree(p)
        self.dptr = []

    # ---------------- 전처리: letterbox -> BGR→RGB -> 0~1 -> NCHW
    def preprocess(self, bgr):
        """빠른 버전: 114 회색 캔버스 재사용 + cvtColor + (transpose·/255) 한 번에 입력 버퍼로 기록.
        결과는 preprocess_ref 와 동일 (같은 letterbox 계산)"""
        h0, w0 = bgr.shape[:2]
        key = (h0, w0)
        if getattr(self, "_lb_key", None) != key:
            r = min(self.in_h / float(h0), self.in_w / float(w0))
            nw, nh = int(round(w0 * r)), int(round(h0 * r))
            padw, padh = (self.in_w - nw) / 2.0, (self.in_h - nh) / 2.0
            top, left = int(round(padh - 0.1)), int(round(padw - 0.1))
            self._lb = (r, nw, nh, top, left)
            self._canvas = np.full((self.in_h, self.in_w, 3), 114, np.uint8)
            self._lb_key = key
        r, nw, nh, top, left = self._lb
        img = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR) if (nw, nh) != (w0, h0) else bgr
        self._canvas[top:top + nh, left:left + nw] = img               # 테두리는 114 그대로 유지
        rgb = cv2.cvtColor(self._canvas, cv2.COLOR_BGR2RGB)
        hin = self.host[self.in_info["name"]]
        np.multiply(rgb.transpose(2, 0, 1), np.float32(1.0 / 255.0), out=hin[0], casting="unsafe")
        return r, left, top

    def preprocess_ref(self, bgr):
        """기존(검증용) 전처리"""
        h0, w0 = bgr.shape[:2]
        r = min(self.in_h / float(h0), self.in_w / float(w0))
        nw, nh = int(round(w0 * r)), int(round(h0 * r))
        padw, padh = (self.in_w - nw) / 2.0, (self.in_h - nh) / 2.0
        img = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR) if (nw, nh) != (w0, h0) else bgr
        top, bottom = int(round(padh - 0.1)), int(round(padh + 0.1))
        left, right = int(round(padw - 0.1)), int(round(padw + 0.1))
        img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
        img = img[:, :, ::-1].transpose(2, 0, 1)                      # BGR->RGB, HWC->CHW
        x = np.ascontiguousarray(img, dtype=np.float32) / 255.0
        self.host[self.in_info["name"]][...] = x[None].astype(self.host[self.in_info["name"]].dtype)
        return r, left, top

    def infer(self):
        hin = self.host[self.in_info["name"]]
        hout = self.host[self.out_info["name"]]
        _ck(_cudart.cudaMemcpy(self.bindings[self.in_info["index"]], hin.ctypes.data, hin.nbytes, H2D), "H2D")
        if not self.ctx.execute_v2(self.bindings):
            raise RuntimeError("execute_v2 실패")
        _ck(_cudart.cudaMemcpy(hout.ctypes.data, self.bindings[self.out_info["index"]], hout.nbytes, D2H), "D2H")
        return hout

    # ---------------- 후처리: conf=max(class scores) -> 클래스별 NMS -> 원본 좌표
    def postprocess(self, out, r, padx, pady, w0, h0):
        p = out[0].astype(np.float32)
        if self.out_transpose:
            p = p.T                                    # (N, 4+nc)
        scores = p[:, 4:]
        cls = scores.argmax(1)
        conf = scores[np.arange(len(cls)), cls]
        keep = conf >= self.conf_thres
        p, cls, conf = p[keep], cls[keep], conf[keep]
        if len(p) == 0:
            return []
        cx, cy, w, h = p[:, 0], p[:, 1], p[:, 2], p[:, 3]
        boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)
        idx = nms_per_class(boxes, conf, cls, self.iou_thres)
        boxes, conf, cls = boxes[idx], conf[idx], cls[idx]
        boxes[:, [0, 2]] = ((boxes[:, [0, 2]] - padx) / r).clip(0, w0)
        boxes[:, [1, 3]] = ((boxes[:, [1, 3]] - pady) / r).clip(0, h0)
        return [(int(c), float(s), b.tolist()) for b, s, c in zip(boxes, conf, cls)]

    def detect(self, bgr):
        t0 = time.time()
        r, px, py = self.preprocess(bgr)
        t1 = time.time()
        out = self.infer()
        t2 = time.time()
        dets = self.postprocess(out, r, px, py, bgr.shape[1], bgr.shape[0])
        t3 = time.time()
        return dets, {"pre_ms": (t1 - t0) * 1e3, "infer_ms": (t2 - t1) * 1e3, "post_ms": (t3 - t2) * 1e3}


def nms_per_class(boxes, scores, classes, iou_thres, max_det=300):
    """클래스별 NMS: 클래스마다 좌표를 크게 띄워 한 번에 처리 (다른 클래스끼리는 억제 안 됨)"""
    off = classes.astype(np.float32)[:, None] * 4096.0
    b = boxes + off
    x1, y1, x2, y2 = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    area = (x2 - x1).clip(0) * (y2 - y1).clip(0)
    order = scores.argsort()[::-1]
    keep = []
    while order.size and len(keep) < max_det:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = (xx2 - xx1).clip(0) * (yy2 - yy1).clip(0)
        iou = inter / (area[i] + area[order[1:]] - inter + 1e-9)
        order = order[1:][iou <= iou_thres]
    return np.array(keep, dtype=np.int64)


def class_colors(names):
    """cvat_labels.json 의 클래스 색 재사용 (BGR). 없으면 기본색"""
    cols = {}
    try:
        with open(os.path.join(HERE, "cvat_labels.json"), encoding="utf-8") as f:
            for l in json.load(f):
                h = l["color"].lstrip("#")
                cols[l["name"]] = (int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16))
    except (OSError, ValueError, KeyError):
        pass
    return [cols.get(n, (0, 255, 0)) for n in names]


def draw(img, dets, names, colors):
    for c, s, (x1, y1, x2, y2) in dets:
        col = colors[c] if c < len(colors) else (0, 255, 0)
        p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
        cv2.rectangle(img, p1, p2, col, 2)
        label = "{} {:.2f}".format(names[c] if c < len(names) else c, s)
        (tw, th), bl = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        ty = p1[1] - 4 if p1[1] - th - 6 > 0 else p1[1] + th + 6
        cv2.rectangle(img, (p1[0], ty - th - 4), (p1[0] + tw + 4, ty + bl - 2), col, -1)
        cv2.putText(img, label, (p1[0] + 2, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def main():
    eng = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_ENGINE
    img_path = sys.argv[2] if len(sys.argv) > 2 else None
    print("TensorRT", trt.__version__)
    det = TrtYolo(eng)
    print("엔진:", eng)
    for b in det.inputs:
        print("  입력  [{}] {}  shape={}  dtype={}".format(b["index"], b["name"], b["shape"], b["dtype"]))
    for b in det.outputs:
        print("  출력  [{}] {}  shape={}  dtype={}".format(b["index"], b["name"], b["shape"], b["dtype"]))
    print("  해석: (1, 4+{}, N)".format(len(det.names)) if det.out_transpose else "  해석: (1, N, 4+nc)",
          " 클래스:", det.names)
    img = cv2.imread(img_path) if img_path else None
    if img is None:
        print("  이미지 없음 -> 회색 640x480 으로 추론")
        img = np.full((480, 640, 3), 114, np.uint8)
    det.detect(img)                                  # 워밍업
    dets, t = det.detect(img)
    print("추론 1회: 전처리 {pre_ms:.1f} ms, 추론 {infer_ms:.1f} ms, 후처리 {post_ms:.1f} ms".format(**t))
    out = det.host[det.out_info["name"]]
    print("  출력 값 범위: min={:.3f} max={:.3f}  NaN={}".format(float(out.min()), float(out.max()),
                                                           bool(np.isnan(out).any())))
    print("  검출 {}개".format(len(dets)))
    for c, s, b in dets[:10]:
        print("   {:<15} conf={:.3f} box=({:.0f},{:.0f},{:.0f},{:.0f})".format(det.names[c], s, *b))
    if img_path:
        o = "/tmp/trt_yolo_selftest.jpg"
        cv2.imwrite(o, draw(img.copy(), dets, det.names, class_colors(det.names)))
        print("  박스 그린 결과:", o)
    det.close()


if __name__ == "__main__":
    main()
