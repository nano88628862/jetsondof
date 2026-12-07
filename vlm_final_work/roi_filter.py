# -*- coding: utf-8 -*-
"""P4 작업 영역(ROI) 필터 - LOOK 영상 픽셀 좌표의 다각형 (모터 · 호모그래피 · IK 와 무관, 검출 결과만 나눈다)

  roi_config.json (capture_web 원본 촬영 화면 [작업 영역 (ROI)] 에서 저장)
    pick      : 집을 물체가 있는 작업 영역      (없으면 미설정 = 기존처럼 모든 검출이 후보)
    left_box  : 왼쪽 상자 안 (LOOK 에서 안 보이면 미설정)
    right_box : 오른쪽 상자 안 (LOOK 에서 안 보이면 미설정)

판단 기준 (검출 박스 bbox 기준. ROI 밖 물체도 '검출' 은 그대로, 작업 후보에서만 뺀다)
  - 상자 ROI: bbox 중심이 상자 다각형 안 (pointPolygonTest >= 0) 이거나 bbox 넓이의 50 % 이상이 상자 안
              -> '상자 안' (이미 분류된 물체, 후보 제외. pick 과 겹쳐도 상자가 우선)
  - pick ROI: bbox 중심이 다각형 안 또는 경계 밖 MARGIN_PX(15 px) 이내 (pointPolygonTest 거리)
              이거나 bbox 넓이의 50 % 이상이 다각형 안 -> 후보
              15 px = LOOK 복귀 재현성 실측 (13~17 px) 만큼 여유. 경계에 걸친 물체 · 중심이 살짝 밖인 큰 물체
              (비타500 처럼 키 커서 bbox 가 길게 나오는 경우) 를 잘못 빼지 않기 위함
  - 그 밖 -> 'ROI 밖' (후보 제외)
ROI 는 후보 선택만 한다. 파지 안전 검사 · IK 검사 (homography_move / dofbot_arm) 는 그대로 거친다.
"""
import datetime
import io
import json
import os

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROI_FILE = os.path.join(HERE, "roi_config.json")
HIST_DIR = os.path.join(HERE, "roi_history")
KEYS = ("pick", "left_box", "right_box")
NAMES = {"pick": "Pick ROI", "left_box": "Left ROI", "right_box": "Right ROI"}
VERSION = 1
MARGIN_PX = 15.0          # pick 경계 밖 허용 거리 (px)
OVERLAP_MIN = 0.5         # bbox 넓이 중 ROI 안 비율
MIN_AREA = 400.0          # 다각형 최소 넓이 (px^2) - 실수로 찍은 점 세 개 방지
LOOK_TOL = 0.5            # 저장 때 LOOK 과 현재 dofbot_arm.LOOK 의 허용 차이 (도)
COLORS = {"pick": (0, 220, 0), "left_box": (255, 160, 0), "right_box": (255, 0, 200)}


class RoiError(Exception):
    """ROI 설정 손상 · 촬영 조건 불일치 -> ROI 기반 실행 중단"""


def _segments_cross(p1, p2, p3, p4):
    def orient(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    d1, d2 = orient(p3, p4, p1), orient(p3, p4, p2)
    d3, d4 = orient(p1, p2, p3), orient(p1, p2, p4)
    return ((d1 > 0) != (d2 > 0)) and ((d3 > 0) != (d4 > 0)) and d1 * d2 < 0 and d3 * d4 < 0


def check_polygon(key, pts, size):
    """점 목록 검사 -> float32 (N,2). 잘못되면 RoiError"""
    w, h = size
    try:
        P = np.array(pts, dtype=np.float64)
    except (TypeError, ValueError):
        raise RoiError("%s: 좌표 형식 오류" % NAMES[key])
    if P.ndim != 2 or P.shape[1] != 2 or len(P) < 3:
        raise RoiError("%s: 꼭짓점 3 개 이상 [x, y] 필요" % NAMES[key])
    if len(P) > 50:
        raise RoiError("%s: 꼭짓점이 너무 많음 (%d)" % (NAMES[key], len(P)))
    if not np.all(np.isfinite(P)) or P[:, 0].min() < 0 or P[:, 1].min() < 0 or P[:, 0].max() > w - 1 or P[:, 1].max() > h - 1:
        raise RoiError("%s: 화면 %dx%d 밖 좌표" % (NAMES[key], w, h))
    area = abs(float(cv2.contourArea(P.astype(np.float32))))
    if area < MIN_AREA:
        raise RoiError("%s: 넓이 %.0f px^2 가 너무 작음 (%.0f 이상)" % (NAMES[key], area, MIN_AREA))
    n = len(P)
    for i in range(n):
        for j in range(i + 1, n):
            if j == i + 1 or (i == 0 and j == n - 1):
                continue                                     # 이웃 변
            if _segments_cross(P[i], P[(i + 1) % n], P[j], P[(j + 1) % n]):
                raise RoiError("%s: 변이 서로 교차함 (꼭짓점을 둘레 순서대로 찍을 것)" % NAMES[key])
    return P.astype(np.float32)


def parse(d):
    """dict -> 검사된 설정 {size, look, rois{key: (N,2) 또는 None}, raw}. 잘못되면 RoiError"""
    if not isinstance(d, dict) or d.get("version") != VERSION:
        raise RoiError("version %r 이 아님" % VERSION)
    if d.get("observe_pose") != "LOOK":
        raise RoiError("촬영 자세가 LOOK 이 아님 (%r)" % d.get("observe_pose"))
    try:
        size = (int(d["image_size"][0]), int(d["image_size"][1]))
        look = [float(v) for v in d["look_servo"]]
    except (KeyError, TypeError, ValueError, IndexError):
        raise RoiError("image_size / look_servo 없음 또는 형식 오류")
    if size[0] <= 0 or size[1] <= 0 or len(look) != 5:
        raise RoiError("image_size / look_servo 값 오류")
    rr = d.get("rois")
    if not isinstance(rr, dict) or set(rr) - set(KEYS):
        raise RoiError("rois 형식 오류 (키: %s)" % ", ".join(KEYS))
    rois = {}
    for k in KEYS:
        v = rr.get(k)
        rois[k] = None if v is None else check_polygon(k, v, size)
    return dict(size=size, look=look, rois=rois, raw=d)


def load(path=None):
    """파일 없으면 None (미설정). 손상되면 RoiError"""
    path = path or ROI_FILE
    if not os.path.exists(path):
        return None
    try:
        with io.open(path, encoding="utf-8") as f:
            d = json.load(f)
    except (IOError, OSError, ValueError) as e:
        raise RoiError("%s 읽기 실패 (손상): %s" % (os.path.basename(path), e))
    return parse(d)


def check_context(cfg, size=None, look=None):
    """지금 카메라 해상도 · LOOK 각도가 저장 때와 같은지. 다르면 RoiError"""
    if size is not None and tuple(int(v) for v in size) != tuple(cfg["size"]):
        raise RoiError("해상도 불일치: ROI 는 %dx%d, 지금 카메라 %dx%d" % (cfg["size"] + tuple(int(v) for v in size)))
    if look is not None:
        e = max(abs(float(a) - b) for a, b in zip(look, cfg["look"]))
        if e > LOOK_TOL:
            raise RoiError("LOOK 불일치: ROI 저장 때 %s, 지금 %s (최대 %.1f도)" % (cfg["look"], list(look), e))


def save(rois, size, look, servo_actual=None, note="", path=None):
    """검사 후 저장 (기존 파일은 roi_history/ 에 사본). 반환: 저장한 dict"""
    path = path or ROI_FILE
    d = dict(version=VERSION, observe_pose="LOOK", image_size=[int(size[0]), int(size[1])],
             look_servo=[float(v) for v in look], servo_actual=servo_actual,
             saved_at=datetime.datetime.now().isoformat(), note=note,
             rule=dict(margin_px=MARGIN_PX, overlap_min=OVERLAP_MIN, coords="카메라 원본 프레임 픽셀 (x 오른쪽, y 아래)"),
             rois={k: (None if rois.get(k) is None else [[round(float(x), 1), round(float(y), 1)] for x, y in rois[k]])
                   for k in KEYS})
    parse(d)                                              # 저장 전 같은 검사
    if os.path.exists(path):
        hd = os.path.join(os.path.dirname(path), "roi_history")
        if not os.path.isdir(hd):
            os.makedirs(hd)
        with io.open(path, "rb") as f:
            old = f.read()
        with io.open(os.path.join(hd, "roi_config_%s.json" % datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")), "wb") as f:
            f.write(old)
    tmp = path + ".tmp"
    with io.open(tmp, "w", encoding="utf-8") as f:
        f.write(json.dumps(d, ensure_ascii=False, indent=1))
    os.replace(tmp, path)
    return d


class Filter(object):
    def __init__(self, cfg):
        self.cfg = cfg
        self.rois = cfg["rois"]
        w, h = cfg["size"]
        self.masks = {}
        for k, P in self.rois.items():
            if P is not None:
                m = np.zeros((h, w), np.uint8)
                cv2.fillPoly(m, [np.round(P).astype(np.int32).reshape(-1, 1, 2)], 1)
                self.masks[k] = m

    def summary(self):
        return ", ".join("%s %s" % (NAMES[k], "설정 (%d점)" % len(P) if P is not None else "미설정") for k, P in self.rois.items())

    def _hit(self, k, box, margin):
        P = self.rois.get(k)
        if P is None:
            return None
        x1, y1, x2, y2 = [float(v) for v in box]
        c = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
        dist = float(cv2.pointPolygonTest(P.reshape(-1, 1, 2), c, True))      # + 안, - 밖 (px)
        h, w = self.masks[k].shape
        a1, b1 = int(max(0, np.floor(x1))), int(max(0, np.floor(y1)))
        a2, b2 = int(min(w, np.ceil(x2))), int(min(h, np.ceil(y2)))
        ov = float(self.masks[k][b1:b2, a1:a2].mean()) if a2 > a1 and b2 > b1 else 0.0
        return dict(inside=dist >= -margin or ov >= OVERLAP_MIN, dist=round(dist, 1), overlap=round(ov, 2))

    def judge(self, box):
        """반환 dict(zone='pick'|'left_box'|'right_box'|'outside'|'unset', candidate, why)"""
        for k in ("left_box", "right_box"):
            r = self._hit(k, box, 0.0)
            if r and r["inside"]:
                return dict(zone=k, candidate=False, why="%s 안 (이미 분류됨, 중심거리 %.0f px, 겹침 %.0f%%)" % (
                    NAMES[k], r["dist"], 100 * r["overlap"]))
        r = self._hit("pick", box, MARGIN_PX)
        if r is None:
            return dict(zone="unset", candidate=True, why="Pick ROI 미설정 (기존 동작)")
        if r["inside"]:
            return dict(zone="pick", candidate=True, why="Pick ROI (중심거리 %.0f px, 겹침 %.0f%%)" % (r["dist"], 100 * r["overlap"]))
        return dict(zone="outside", candidate=False, why="Pick ROI 밖 (중심거리 %.0f px, 겹침 %.0f%%)" % (r["dist"], 100 * r["overlap"]))

    def split_rows(self, rows):
        """homography_move.observe 의 rows [(d, label, p, x, y, info)] -> (후보 rows, [(row, 판정)] 제외)"""
        keep, out = [], []
        for r in rows or []:
            j = self.judge(r[0].box)
            (keep if j["candidate"] else out).append(r if j["candidate"] else (r, j))
        return keep, out


def draw(vis, flt, dets):
    """ROI 다각형 + 검출마다 후보 / 제외 표시 (검출 박스 자체는 이미 그려져 있다고 가정)"""
    for k, P in flt.rois.items():
        if P is None:
            continue
        pts = np.round(P).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(vis, [pts], True, COLORS[k], 2, cv2.LINE_AA)
        x0, y0 = int(P[:, 0].min()), int(P[:, 1].min())
        cv2.putText(vis, NAMES[k], (x0 + 3, max(14, y0 + 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLORS[k], 1, cv2.LINE_AA)
    for d in dets:
        j = flt.judge(d.box)
        x1, y1, x2, y2 = [int(v) for v in d.box]
        if j["candidate"]:
            txt, col = "CANDIDATE", (0, 220, 0)
        elif j["zone"] == "outside":
            txt, col = "OUTSIDE ROI (excluded)", (160, 160, 160)
            cv2.line(vis, (x1, y1), (x2, y2), col, 1, cv2.LINE_AA)
            cv2.line(vis, (x1, y2), (x2, y1), col, 1, cv2.LINE_AA)
        else:
            txt, col = "IN BOX (excluded)", COLORS[j["zone"]]
        cv2.putText(vis, txt, (x1, min(vis.shape[0] - 4, y2 + 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
    return vis


def apply_rows(flt, rows, img_path=None):
    """run_command 최초 관측 · 재관측 공용. img_path (homography_move.OUT_IMG) 로 실제 프레임 해상도 확인 + ROI 그림.
    반환 (후보 rows, 제외 목록). 해상도가 다르면 RoiError"""
    if rows is None:
        return None, []
    if img_path:
        im = cv2.imread(img_path)
        if im is None:
            raise RoiError("관측 영상을 읽지 못함: %s" % img_path)
        check_context(flt.cfg, (im.shape[1], im.shape[0]))
    keep, out = flt.split_rows(rows)
    for r, j in out:
        print("  [ROI 제외] %-22s conf %.2f -> %s (검출은 됨, 작업 후보에서만 제외)" % (r[1], r[0].conf, j["why"]))
    if img_path:
        draw(im, flt, [r[0] for r in rows])
        cv2.imwrite(img_path, im)
    return keep, out
