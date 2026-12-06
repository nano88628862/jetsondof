# -*- coding: utf-8 -*-
"""호모그래피 H (calib_homography.py 가 만든 H.npy) 로 픽셀 -> 베이스 좌표를 구해 로봇팔을 보낸다

전제
    - H.npy 는 관측 자세 LOOK (dofbot_arm.LOOK) 에서 찍은 영상으로 만든 것.
      그래서 영상도 반드시 LOOK 자세에서 찍어야 같은 H 를 쓸 수 있다 (이 스크립트가 먼저 LOOK 으로 보낸다).
    - H 는 작업대 면(z = 0) 기준. 높이 h 인 점은 렌즈 위치(cam)로 닮은 삼각형 보정 (pix2base).
      cam 은 view_planner.chain(LOOK) 로 계산한 값을 기본으로 쓰고, 실측값이 있으면 --cam 으로 바꾼다.

사용법 (Jetson, ~/project/vlm. 다른 카메라 프로그램은 끌 것)
    python3 homography_move.py --check                    # H 검증: 시트 기준점 4 곳 위로 차례로 이동
    python3 homography_move.py --pix 320 240              # 픽셀 -> 좌표 출력, 확인 후 그 위 80 mm 로 이동
    python3 homography_move.py --pix 320 240 --h 20 --pick          # 높이 20 mm 점으로 보고 집기
    python3 homography_move.py --detect                   # YOLO 로 찾은 물체 위로 이동
    python3 homography_move.py --detect --cls table_tennis_ball --pick --place 45 -215
    python3 homography_move.py --detect --sort --loop     # 분류: 불량품(defective item) -> 왼쪽 상자, 나머지 -> 오른쪽
    python3 homography_move.py --detect --sort --loop --box-left 45 215 --box-right 45 -215   # 상자 위치 바꾸기
    python3 homography_move.py --detect --scan --sort --loop    # 베이스만 110/90/70 도로 돌려 3 장 -> 넓은 범위 검출
    python3 homography_move.py --detect --scan 115 90 65        # 각도 직접 지정 (서보 1, 40~140)
      (--scan: LOOK 의 서보 2~5 와 H.npy 는 그대로. 각 장의 좌표를 베이스 회전각(명령 x BASE_GAIN)만큼 돌려 합친다.
       H 는 LOOK 정면(서보 1 = 90)에서만 보정하면 된다. 같은 물체가 두 장에 잡히면 가장자리에 안 걸린 쪽을 쓴다)
    python3 homography_move.py --tune --cls cube          # 클래스별 집기 · 놓기 시험 + 파라미터 조정 · 저장
    python3 homography_move.py --params                   # 저장된 클래스별 파라미터 보기
    python3 homography_move.py --detect --engine models/best_100_fp16.engine --yaml models/data_best100.yaml
    (기본 모델: vision.py 의 YOLO_ENGINE = YOLO11n set v9 = models/yolo11n_set_v9_fp16.engine + models/data_set_v9.yaml, 7클래스
     Vita 500, battery, cube, defective item, eraser, paper cup, table tennis ball)
    python3 homography_move.py ... --dry                  # 팔은 안 움직이고 계산만 (PC 에서도 --pix 가능)
    python3 homography_move.py ... --yes                  # 이동 전 확인(y/n) 생략

클래스별 파라미터 (grasp_params.json, --tune 에서 save 하면 생김)
    기본값 -> 파일의 "_default" -> 파일의 클래스 항목 -> 명령줄 옵션(--reach 등) 순서로 덮어쓴다.
    h            물체 높이 (mm). 좌표 높이 보정(bbox 중심 = h/2)과 쥐는 높이에 쓴다
    grasp_z      쥐는 높이 (mm). none 이면 h/2
    grasp_depth  손가락 끝 -> 쥐는 지점(손가락 패드 가운데) 거리 (mm)
    reach        집을 때 로봇에서 멀어지는 쪽 보정 (mm). 로봇 쪽을 잡으면 +
    grip_open    그리퍼 열림 각 (서보 6)       grip_close  닫힘 각 (클수록 세게)
    lift         집은 뒤 들어 올리는 높이 (mm) place_z     상자에 놓는 그리퍼 끝 높이 (mm)
결과 영상(검출 + 변환 좌표)은 /tmp/homography_move.jpg 에 저장된다.
"""
from __future__ import print_function

import argparse
import io
import json
import math
import os
import sys
import time

import numpy as np

import dofbot_kin as K
from calib_homography import WORLD, pix2base

OUT_IMG = "/tmp/homography_move.jpg"
PARAMS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "grasp_params.json")
HOVER_Z = 80.0               # 목표 위 대기 높이 (mm, 그리퍼 끝)
CHECK_Z = 30.0               # --check 때 기준점 위 높이 (mm)
# 집기: 기구학은 '손가락 끝'을 보내지만 물체를 쥐는 곳은 손가락 가운데(패드).
#   팔이 수직으로 못 내려가 그리퍼가 기울면 그 지점이 로봇 쪽 · 위로 밀린다 -> 쥐는 지점이 물체 중심에 오게 끝 위치를 계산
TIP_Z_MIN = 8.0              # 손가락 끝 최저 높이 (mm). 책상 충돌 방지
# 옮기기 경로: 쥔 물체가 다른 물체를 치지 않게 '높이 들고 -> 높이에서 이동 -> 상자 위에서 내려 놓기'
#   이동 높이(손가락 끝) = 쥐는 끝 높이 + max(lift, 다른 물체 중 가장 큰 높이 + TRAVEL_MARGIN), 최소 높이는 TRAVEL_CLEAR_MIN 기준
#   팔이 그 높이에 못 가면 갈 수 있는 만큼만 (그리퍼는 쥔 각도에서 TRAVEL_PITCH_MIN 까지만 눕힌다)
TRAVEL_MARGIN = 20.0         # 다른 물체 꼭대기 위 여유 (mm)
TRAVEL_CLEAR_MIN = 60.0      # 다른 물체가 안 보여도 이 높이는 넘는다 (화면 밖 물체 대비, mm)
TRAVEL_PITCH_MIN = 110       # 이동 중 그리퍼 기울기 하한 (180 = 수직 아래, 90 = 수평). 2026-12-03 Jetson 기구학:
                             #   기울기 140 이면 끝 높이 ~90 mm, 130 -> ~125, 120 -> ~160, 110 -> ~190 까지
TRAVEL_STEP_DEG = 40.0       # 높이에서 옮길 때 베이스가 이보다 많이 돌면 중간점을 넣는다 (관절 보간이 처지지 않게)
# 클래스별 파라미터의 기본값 (grasp_params.json 으로 클래스마다 덮어쓴다)
PARAM_DEFAULTS = {
    "h": None,               # None -> OBJ_H 표
    "grasp_z": None,         # None -> h / 2
    "grasp_depth": 15.0,     # 자로 재서 고칠 것
    "reach": 4.0,            # 2026-11-23 탁구공 실측으로 맞춘 값
    "grip_open": 30.0,
    "grip_close": 135.0,
    "lift": 60.0,
    "place_z": 95.0,
}
PARAM_KEYS = ("h", "grasp_z", "grasp_depth", "reach", "grip_open", "grip_close", "lift", "place_z")
PARAM_RANGE = {"h": (0, 200), "grasp_z": (0, 150), "grasp_depth": (0, 60), "reach": (-40, 40),
               "grip_open": (0, 180), "grip_close": (0, 180), "lift": (10, 150), "place_z": (20, 200)}
# --sort: 클래스별 상자 (베이스 mm, 그리퍼 끝 x, y).  불량품 -> 왼쪽, 나머지 -> 오른쪽
BOX_LEFT = (45.0, 215.0)
BOX_RIGHT = (45.0, -215.0)
DEFECT_CLASSES = ("defective item", "defective")   # 불량품으로 보는 클래스 이름
# 불량품 하위 종류: 모델은 한 클래스(defective item)로 내므로 bbox 의 크기 · 색으로 다시 나눈다.
#   이름은 "defective item:ball" 처럼 붙고, 파라미터는 짝인 정상품 클래스 값을 물려받은 뒤 따로 조정한다.
DEFECT_PARENT = {"ball": "table tennis ball", "vita": "Vita 500", "cup": "paper cup", "cube": "cube"}
DEFECT_RULES = {             # grasp_params.json 의 "_defect_rules" 로 덮어쓸 수 있다
    "brown_frac": 0.20,      # bbox 가운데의 '어두운 갈색' 픽셀 비율이 이 이상이면 vita (라벨 없는 갈색 병)
    "brown_v_max": 150,      # 갈색으로 보는 밝기 상한 (0~255). 나무 책상(밝은 주황)과 구분
    "dark_frac": 0.35,       # bbox 가운데의 '어두운' 픽셀 비율이 이 이상이어도 vita (갈색 유리병 몸통)
    "dark_v_max": 90,        # 어둡다고 보는 밝기 상한. 2026-12-03 실측: 병 몸통 V 39~67 (이 카메라에선 색상이 보라로 찍혀
                             #   갈색 규칙에 안 걸림), 나무 책상 V 180~240, 공 · 종이컵은 밝다
    # cube (얼룩 · 테이프 붙은 큐브). 2026-12-03 retrain_raw 큐브 사진 80 장 실측: 바닥 폭 35~67 mm 라 폭으로는 ball / cup 과
    #   못 나눔 -> 윤곽 모양(모서리가 각짐)과 옆면 색(초록 · 빨강 · 보라 · 노랑)으로 나눈다
    "cube_round_max": 0.90,  # bbox 안 물체 윤곽(볼록 껍질)의 원형도 4 pi A / P^2 가 이 미만이면 cube. 큐브 0.79~0.92, 공 0.92~0.97
                             #   (화면 왼 · 오른 · 아래 변에 잘린 bbox 는 윤곽을 믿을 수 없어 이 규칙을 안 쓴다)
    "cube_vivid_min": 0.30,  # bbox 전체에서 '주황(나무 · 공)이 아닌 선명한 색' 픽셀 비율이 이 이상이어도 cube. 공 0~0.20, 병 0.13
    "ball_w_max": 55.0,      # 바닥 기준 폭(mm)이 이 이하이면 ball, 넘으면 cup
}
MAX_REPEAT = 2               # --loop: 같은 자리 물체를 연속 이만큼 못 옮기면 중단 (집기 실패 무한 반복 방지)
# --scan: 서보 1 만 돌려 여러 장 찍기 (LOOK 의 나머지 서보 · H.npy 그대로)
SCAN_ANGLES = [110, 90, 70]  # 서보 1 (deg). 90 = LOOK 정면. ±20 이면 바닥 폭이 약 2.5 배
BASE_GAIN = 0.95             # 실제 회전 / 명령 회전. 2026-12-03 ArUco 실측: ±10 -> ±9.5, ±20 -> ±19.0 deg
SCAN_MERGE_MM = 30.0         # 다른 각도에서 이 거리 안에 잡힌 검출은 같은 물체
SCAN_SETTLE = 0.6            # 돈 뒤 흔들림이 멎을 때까지 (s)
# 물체 높이 (mm).  클래스 이름은 소문자 + 띄어쓰기/밑줄 무시로 찾는다 (_key)
OBJ_H = {
    # YOLO11n set v4 / v7 / v9 (models/data_set_v4.yaml, data_set_v7.yaml, data_set_v9.yaml: 클래스 이름 같음)
    "vita 500": 128, "battery": 14, "cube": 30, "defective item": 30, "eraser": 12,
    "paper cup": 56, "table tennis ball": 40,
    # 예전 7클래스 모델 (best.engine, data_7cls.yaml)
    "vita500_capped": 128, "mini_paper_cup": 56, "aa_battery": 14, "box": 50,
    "ping_pong_ball": 40, "defective": 30}


def _key(name):
    return name.lower().replace(" ", "").replace("_", "")


OBJ_H_KEY = {_key(k): v for k, v in OBJ_H.items()}


# ================================================================ 클래스별 파라미터
def load_params(path):
    """{_key(클래스): {파라미터}} 와 원래 이름 {_key: 이름}.  파일이 없으면 빈 것.
    "_defect_rules" 항목은 DEFECT_RULES 에 반영한다"""
    if not os.path.exists(path):
        return {}, {}
    with io.open(path, encoding="utf-8") as f:
        raw = json.load(f)
    data, names = {}, {}
    for name, vals in raw.items():
        if not isinstance(vals, dict):
            continue
        if name == "_defect_rules":
            DEFECT_RULES.update({k: float(v) for k, v in vals.items() if k in DEFECT_RULES})
            continue
        data[_key(name)] = {k: vals[k] for k in PARAM_KEYS if k in vals}
        names[_key(name)] = name
    return data, names


def save_params(path, data, names):
    out = {"_defect_rules": dict(DEFECT_RULES)}
    for k in sorted(data, key=lambda s: (s != "default", s)):   # _default 가 맨 앞
        out[names.get(k, k)] = data[k]
    tmp = path + ".tmp"
    with io.open(tmp, "w", encoding="utf-8") as f:
        f.write(json.dumps(out, ensure_ascii=False, indent=2, sort_keys=False))
    os.replace(tmp, path)
    print("저장: %s" % path)


def is_defect(name):
    return _key(name.split(":")[0]) in {_key(c) for c in DEFECT_CLASSES}


def params_for(name, a, store=None):
    """기본값 -> OBJ_H -> 파일 _default -> 파일 클래스 -> 명령줄 옵션.  name 이 None 이면 _default 까지
    불량 하위 종류 ("defective item:ball") 는 짝 정상품 (table tennis ball) 의 높이 · 파일 값을 물려받고 그 위에 자기 값"""
    store = a.store if store is None else store
    p = dict(PARAM_DEFAULTS)
    p.update(store.get(_key("_default"), {}))
    if name is not None:
        chain = [name]
        if ":" in name:
            parent = DEFECT_PARENT.get(name.split(":", 1)[1])
            if parent:
                chain = [parent, name]
        if p["h"] is None:
            p["h"] = OBJ_H_KEY.get(_key(chain[0]))
        for n in chain:
            p.update(store.get(_key(n), {}))
    for k in PARAM_KEYS:                       # 명령줄에서 준 값이 최우선
        v = getattr(a, "cli_" + k, None)
        if v is not None:
            p[k] = v
    if p["h"] is None:
        p["h"] = 0.0
    return p


def fmt_params(p):
    def f(v):
        return "none" if v is None else ("%g" % v)
    return "  ".join("%s=%s" % (k, f(p[k])) for k in PARAM_KEYS)


def parse_edits(text):
    """'reach=6 grip_close=140 grasp_z=none' -> {키: 값}.  잘못된 키 · 값은 ValueError"""
    out = {}
    for tok in text.replace(",", " ").split():
        if "=" not in tok:
            raise ValueError("'%s' : 키=값 형식이 아님" % tok)
        k, v = tok.split("=", 1)
        k = k.strip().replace("-", "_")
        if k not in PARAM_KEYS:
            raise ValueError("'%s' : 모르는 키. 가능한 키: %s" % (k, ", ".join(PARAM_KEYS)))
        if v.strip().lower() in ("none", "-", ""):
            if k != "grasp_z":
                raise ValueError("'%s' 는 비울 수 없음" % k)
            out[k] = None
            continue
        val = float(v)
        lo, hi = PARAM_RANGE[k]
        if not (lo <= val <= hi):
            raise ValueError("'%s=%g' : 범위 [%g, %g] 밖" % (k, val, lo, hi))
        out[k] = val
    return out


def sort_box(name, a):
    """--sort 규칙: 불량품(하위 종류 포함) -> 왼쪽 상자, 그 밖의 클래스 -> 오른쪽 상자.  반환 (상자 이름, (x, y))"""
    if is_defect(name):
        return "왼쪽(불량)", tuple(a.box_left)
    return "오른쪽(정상)", tuple(a.box_right)


def defect_features(img, box, H):
    """불량품 bbox -> (바닥 기준 폭 mm, 어두운 갈색 픽셀 비율, 어두운 픽셀 비율).
    폭: bbox 아래 변(물체가 바닥에 닿는 쪽)을 z = 0 으로 보고 잰 좌우 길이. 아래 변이 잘렸으면 가운데 줄
    색: bbox 가운데 50 % 영역(배경이 적은 곳)의 HSV 로 '어둡고 채도 높은 갈색' 비율과, 색상과 상관없이 어두운 (V <= dark_v_max) 비율"""
    import cv2
    x1, y1, x2, y2 = [float(v) for v in box]
    row = y2 if y2 < img.shape[0] - 3 else (y1 + y2) / 2.0
    l, r = pix2base(H, x1, row), pix2base(H, x2, row)
    width = float(math.hypot(l[0] - r[0], l[1] - r[1]))
    cx, cy, hw, hh = (x1 + x2) / 2, (y1 + y2) / 2, (x2 - x1) / 4, (y2 - y1) / 4
    crop = img[int(max(0, cy - hh)):int(cy + hh) + 1, int(max(0, cx - hw)):int(cx + hw) + 1]
    if crop.size == 0:
        return width, 0.0, 0.0
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hue, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    brown = (hue <= 30) & (sat >= 80) & (val >= 25) & (val <= DEFECT_RULES["brown_v_max"])
    dark = val <= DEFECT_RULES["dark_v_max"]
    return width, float(brown.mean()), float(dark.mean())


def defect_shape(img, box, size=160):
    """불량품 bbox -> (선명한 색 비율, 윤곽 원형도 또는 None, 잘림 여부).
    색: bbox 전체에서 채도 >= 90, 밝기 >= 60, 색상이 주황(5~30, 나무 책상 · 공) 아닌 픽셀 비율 (큐브 옆면)
    윤곽: bbox 를 GrabCut 으로 배경과 나눈 물체 덩어리의 볼록 껍질 원형도 (원 = 1, 정사각형 = 0.785).
          bbox 가 화면 왼 · 오른 · 아래 변에 닿아 잘렸으면 None (위 변은 키 큰 물체가 늘 닿으므로 봐 준다)"""
    import cv2
    H0, W0 = img.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in box[:4]]
    ix1, iy1, ix2, iy2 = int(max(0, x1)), int(max(0, y1)), int(min(W0, x2)), int(min(H0, y2))
    roi = img[iy1:iy2, ix1:ix2]
    if roi.size == 0:
        return 0.0, None, True
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    hue, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    vivid = float(((sat >= 90) & (val >= 60) & ~((hue >= 5) & (hue <= 30))).mean())
    cut = x1 <= 3 or x2 >= W0 - 4 or y2 >= H0 - 4
    if cut:
        return vivid, None, True
    w, h = x2 - x1, y2 - y1                       # 둘레에 배경을 조금 넣어 GrabCut (작게 줄여 빠르게)
    X1, Y1 = int(max(0, x1 - 0.12 * w)), int(max(0, y1 - 0.12 * h))
    X2, Y2 = int(min(W0, x2 + 0.12 * w)), int(min(H0, y2 + 0.12 * h))
    crop = img[Y1:Y2, X1:X2]
    s = size / float(max(crop.shape[:2]))
    crop = cv2.resize(crop, (max(4, int(crop.shape[1] * s)), max(4, int(crop.shape[0] * s))))
    rx, ry = max(1, int((x1 - X1) * s)), max(1, int((y1 - Y1) * s))
    rect = (rx, ry, max(2, min(int(w * s), crop.shape[1] - rx - 1)), max(2, min(int(h * s), crop.shape[0] - ry - 1)))
    mask = np.zeros(crop.shape[:2], np.uint8)
    try:
        cv2.grabCut(crop, mask, rect, np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64), 4, cv2.GC_INIT_WITH_RECT)
    except cv2.error:
        return vivid, None, False
    m = ((mask == 1) | (mask == 3)).astype(np.uint8)
    cs = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]      # OpenCV 3 / 4 모두
    if not cs:
        return vivid, None, False
    hull = cv2.convexHull(max(cs, key=cv2.contourArea))
    per = cv2.arcLength(hull, True)
    if per < 20:
        return vivid, None, False
    return vivid, float(4 * math.pi * cv2.contourArea(hull) / (per * per)), False


def defect_subtype(width, brown, dark=0.0, vivid=0.0, roundness=None):
    if brown >= DEFECT_RULES["brown_frac"] or dark >= DEFECT_RULES["dark_frac"]:
        return "vita"
    if vivid >= DEFECT_RULES["cube_vivid_min"] or (roundness is not None and roundness < DEFECT_RULES["cube_round_max"]):
        return "cube"
    return "ball" if width <= DEFECT_RULES["ball_w_max"] else "cup"


def label_of(d, img, H, info=None):
    """검출 -> 파라미터 · 출력에 쓸 이름.  불량품이면 "defective item:ball" 처럼 하위 종류를 붙인다.
    info 에 dict 를 주면 측정값을 채운다"""
    if not is_defect(d.name):
        return d.name
    width, brown, dark = defect_features(img, d.box, H)
    vivid, roundness, cut = defect_shape(img, d.box)
    sub = defect_subtype(width, brown, dark, vivid, roundness)
    if info is not None:
        info.update(width=width, brown=brown, dark=dark, vivid=vivid, sub=sub)
        if roundness is not None:
            info["round"] = roundness
    return "%s:%s" % (d.name, sub)


# ================================================================ 좌표 · 기구학
def load_h(path):
    try:
        H = np.load(path)
    except IOError:
        sys.exit("%s 이 없음. 먼저 LOOK 자세에서 python3 calib_homography.py 를 실행해 만들 것" % path)
    if H.shape != (3, 3):
        sys.exit("%s 의 모양이 3x3 이 아님: %s" % (path, H.shape))
    return H


def look_cam(arm):
    """LOOK 자세에서 카메라 렌즈의 베이스 좌표 (mm) - 기구학 계산값"""
    import view_planner as V
    return tuple(float(v) for v in V.chain(K.servo_to_q(arm.LOOK))["cam"])


def to_base(H, u, v, h, cam):
    x, y = pix2base(H, u, v, h, cam)
    return float(x), float(y)


def confirm(msg, a):
    if a.yes or a.dry:
        print(msg)
        return True
    try:
        return input(msg + " [y/N] ").strip().lower() in ("y", "yes")
    except EOFError:                          # 입력이 없는 환경 (백그라운드 실행)
        print("입력이 없어 이동하지 않음 (--yes 를 쓰면 확인 생략)")
        return False


def find_pitch(arm, x, y, z):
    """dofbot_arm.move_xyz 와 같은 순서로 IK 를 찾았을 때의 그리퍼 각 (180 = 수직 아래). 없으면 None"""
    for p in range(180, 89, -5):
        for elbow in (+1, -1):
            q = K.ik(x, y, z, p, elbow)
            if q is not None and K.in_limits(q, arm.MARGIN):
                return p
    return None


def grasp_tip(arm, x, y, zc, depth, reach=0.0):
    """쥐는 지점(끝에서 축을 따라 depth 안쪽)이 물체 중심 (x, y, zc) 에 오도록 하는 손가락 끝 위치.
    reach: 반지름 방향(로봇에서 멀어지는 쪽) 추가 보정 (mm).
    반환 (tx, ty, tz, pitch, 실제 쥐는 높이) 또는 None"""
    r = math.hypot(x, y)
    ux, uy = (x / r, y / r) if r > 1e-6 else (1.0, 0.0)
    r += reach
    tr, tz, p = r, zc, None
    for _ in range(6):                       # pitch 는 목표에 따라 바뀌므로 몇 번 반복해 맞춘다
        p = find_pitch(arm, ux * tr, uy * tr, tz)
        if p is None:
            return None
        s, c = math.sin(math.radians(p)), math.cos(math.radians(p))
        tr, tz = r + depth * s, max(TIP_Z_MIN, zc + depth * c)
    p = find_pitch(arm, ux * tr, uy * tr, tz)
    if p is None:
        return None
    zg = tz - depth * math.cos(math.radians(p))
    return ux * tr, uy * tr, tz, p, zg


def plan_pick(arm, x, y, p):
    """파라미터 p 로 집기 계획.  반환 (손가락 끝 tx, ty, tz, 설명) 또는 None"""
    zc = p["h"] / 2.0 if p["grasp_z"] is None else p["grasp_z"]
    g = grasp_tip(arm, x, y, zc, p["grasp_depth"], p["reach"])
    if g is None:
        print("  [거부] 집는 자세를 찾지 못함: (%.0f, %.0f, %.0f)" % (x, y, zc))
        return None
    tx, ty, tz, pitch, zg = g
    text = ("집기: 손가락 끝 (%.0f, %.0f, %.0f), 그리퍼 기울기 %d 도 -> 쥐는 지점 높이 %.0f mm (목표 %.0f)"
            % (tx, ty, tz, 180 - pitch, zg, zc))
    return tx, ty, tz, text


def tip_servo(arm, x, y, z, pref=180, pmin=90):
    """손가락 끝 (x, y, z) 로 가는 서보 5 개. 그리퍼 기울기는 pref 에 가까운 것부터 (pmin~180).  없으면 None"""
    for k, v in zip("xyz", (x, y, z)):
        lo, hi = arm.WORKSPACE[k]
        if not lo <= v <= hi:
            return None
    for pt in sorted(range(180, int(pmin) - 1, -5), key=lambda q: (abs(q - pref), -q)):
        for elbow in (+1, -1):
            q = K.ik(x, y, z, pt, elbow)
            if q is not None and K.in_limits(q, arm.MARGIN):
                return K.q_to_servo(list(q) + [0.0])
    return None


def move_tip(arm, x, y, z, pref=180, pmin=90):
    s = tip_servo(arm, x, y, z, pref, pmin)
    if s is None:
        print("  [거부] 갈 수 없음: (%.0f, %.0f, %.0f)" % (x, y, z))
        return False
    arm.move_pose(s[:5])
    return True


def travel_z(arm, pts, want, low, pref):
    """pts 모두에서 갈 수 있는 가장 높은 끝 높이 (want 부터 5 mm 씩 낮춰 low 까지). 없으면 low"""
    z = want
    while z > low:
        if all(tip_servo(arm, x, y, z, pref, TRAVEL_PITCH_MIN) is not None for x, y in pts):
            return z
        z -= 5.0
    return low


def arc_points(x0, y0, x1, y1, step_deg=TRAVEL_STEP_DEG):
    """(x0, y0) -> (x1, y1) 를 베이스 둘레로 나눈 중간점들 (끝점 포함, 시작점 제외). 반지름은 선형으로"""
    a0, a1 = math.atan2(y0, x0), math.atan2(y1, x1)
    r0, r1 = math.hypot(x0, y0), math.hypot(x1, y1)
    n = max(1, int(math.ceil(abs(math.degrees(a1 - a0)) / step_deg)))
    return [((r0 + (r1 - r0) * i / n) * math.cos(a0 + (a1 - a0) * i / n),
             (r0 + (r1 - r0) * i / n) * math.sin(a0 + (a1 - a0) * i / n)) for i in range(1, n + 1)]


def plan_travel(arm, tx, ty, tz, p, place, clear_h):
    """이동 높이 (손가락 끝, mm) 와 설명"""
    clear = max(float(clear_h or 0.0), TRAVEL_CLEAR_MIN) + TRAVEL_MARGIN
    want = tz + max(p["lift"], clear)
    pts = [(tx, ty)] + ([tuple(place[:2])] if place else [])
    pref = find_pitch(arm, tx, ty, tz) or 180
    zt = travel_z(arm, pts, want, tz + p["lift"], pref)
    note = "" if zt >= want else "  (팔 한계로 %.0f 대신)" % want
    return zt, "이동 높이 %.0f mm (다른 물체 최고 %.0f mm 위로)%s" % (zt, clear - TRAVEL_MARGIN, note)


def do_pick_place(arm, tx, ty, tz, p, place, clear_h=0.0):
    """그리퍼 열기 -> 이동 높이로 목표 위 -> 내려가 쥐기 -> 이동 높이로 들기 -> 그 높이로 상자 위 -> 내려 놓기 -> 다시 올라가 LOOK.
    clear_h: 경로 옆 다른 물체 중 가장 큰 높이 (mm). 쥔 물체 바닥이 그 위로 지나가게 이동 높이를 정한다"""
    pref = find_pitch(arm, tx, ty, tz) or 180  # 쥐는 자세의 그리퍼 기울기. 이동 중에도 이 근처로 유지
    zt, _ = plan_travel(arm, tx, ty, tz, p, place, clear_h)
    zl = tz + p["lift"]
    ok = False
    try:
        arm.gripper(int(p["grip_open"]))
        if not (move_tip(arm, tx, ty, zt, pref, TRAVEL_PITCH_MIN) and move_tip(arm, tx, ty, zl, pref)
                and move_tip(arm, tx, ty, tz, pref)):
            return False
        arm.gripper(int(p["grip_close"]))
        if not (move_tip(arm, tx, ty, zl, pref) and move_tip(arm, tx, ty, zt, pref, TRAVEL_PITCH_MIN)):
            return False
        if not place:
            ok = True
            return ok
        bx, by = place[0], place[1]
        for wx, wy in arc_points(tx, ty, bx, by):             # 높이를 지킨 채 상자 위로
            if not move_tip(arm, wx, wy, zt, pref, TRAVEL_PITCH_MIN):
                return False
        if not move_tip(arm, bx, by, min(zt, max(p["place_z"], TIP_Z_MIN)), pref, TRAVEL_PITCH_MIN):
            return False
        arm.gripper(int(p["grip_open"]))
        move_tip(arm, bx, by, zt, pref, TRAVEL_PITCH_MIN)
        ok = True
        return ok
    finally:
        arm.move_pose(arm.LOOK)


def act(arm, x, y, zc, a, p, place=None, place_name="", clear_h=0.0):
    """(x, y) 로 이동 또는 집기 -> 놓기. 성공하면 True.
    zc: 위치 계산에 쓴 점의 높이 (--pix 에선 그 점에서 집는다)  p: 파라미터  place: 놓을 곳 (x, y). 없으면 --place
    clear_h: 다른 물체 중 가장 큰 높이 (mm). 옮길 때 이보다 높이 든다"""
    place = place or a.place
    if a.pick:
        pl = plan_pick(arm, x, y, p)
        if pl is None:
            return False
        tx, ty, tz, plan = pl
        plan += "  (그리퍼 %g -> %g)" % (p["grip_open"], p["grip_close"])
        plan += "\n     -> %s" % plan_travel(arm, tx, ty, tz, p, place, clear_h)[1]
        if place:
            plan += "\n     -> 놓기: %s (%.0f, %.0f, z=%.0f)" % (place_name or "상자", place[0], place[1], p["place_z"])
    else:
        plan = "위 %.0f mm 로 이동" % HOVER_Z
    if not confirm("  -> (%.0f, %.0f) mm %s ?" % (x, y, plan), a):
        return False
    if a.dry:
        print("  [dry] 이동 안 함")
        return True
    if a.pick:
        return do_pick_place(arm, tx, ty, tz, p, place, clear_h)
    ok = arm.move_xyz(x, y, HOVER_Z)
    if ok and not a.yes:
        try:
            input("  위치 확인 후 Enter -> LOOK 복귀")
        except EOFError:
            pass
    arm.move_pose(arm.LOOK)                   # 다음 영상도 같은 H 로 쓰려면 LOOK 복귀 필수
    return ok


# ================================================================ 검출 공통
def make_det(a):
    import vision as Vi
    det = Vi.make_detector(a.det, a.conf, engine=a.engine, yaml_path=a.yaml)
    print("검출기:", det.kind)
    classes = None
    if a.cls:                                # 'table_tennis_ball' 도 'table tennis ball' 로 찾는다
        names = getattr(det, "names", [])
        classes = [n for n in names if _key(n) in {_key(c) for c in a.cls}]
        if not classes:
            sys.exit("--cls %s 가 모델 클래스에 없음. 모델 클래스: %s" % (a.cls, names))
        print("찾을 클래스:", classes)
    unknown_h = [n for n in getattr(det, "names", [])
                 if _key(n) not in OBJ_H_KEY and "h" not in a.store.get(_key(n), {})]
    if unknown_h and a.cli_h is None:
        print("주의: 높이 미등록 클래스 %s -> h 를 주지 않으면 0 mm 로 계산" % unknown_h)
    return det, classes


def _touches_edge(d, img, m=3):
    """bbox 가 닿은 화면 변의 수 (0 = 온전히 보임). 키 큰 물체는 위 변에 닿기 쉬우므로 수가 적은 쪽이 낫다"""
    x1, y1, x2, y2 = d.box[:4]
    return int(x1 <= m) + int(y1 <= m) + int(x2 >= img.shape[1] - 1 - m) + int(y2 >= img.shape[0] - 1 - m)


def detect_view(img, det, classes, H, cam, a, rot=0.0, tag=""):
    """영상 한 장 검출 -> (rows, 그림).  rot: 이 영상을 찍을 때 베이스가 LOOK 보다 돈 실제 각도 (deg).
    H 와 cam 은 LOOK(서보 1 = LOOK[0]) 기준이라, 그 기준으로 좌표를 구한 뒤 베이스 회전축(원점) 둘레로 rot 만큼 돌린다"""
    import cv2
    import vision as Vi
    dets = Vi.filter_dets(det.detect(img), classes)
    c, s = np.cos(np.radians(rot)), np.sin(np.radians(rot))
    rows = []
    for d in dets:
        info = {}
        label = label_of(d, img, H, info)
        p = params_for(label, a)
        u, v = d.center
        x0, y0 = to_base(H, u, v, p["h"] / 2.0, cam)        # bbox 중심 = 물체 높이의 절반
        x, y = c * x0 - s * y0, s * x0 + c * y0
        info["edge"] = _touches_edge(d, img)
        rows.append((d, label, p, x, y, info))
        extra = ("   [폭 %.0f mm, 갈색 %.0f %%, 어두움 %.0f %%, 선명색 %.0f %%, 원형도 %s]"
                 % (info["width"], 100 * info["brown"], 100 * info["dark"], 100 * info["vivid"],
                    "%.2f" % info["round"] if "round" in info else "-(잘림)")) if "width" in info else ""
        print("  %s%-22s conf %.2f  pixel (%3.0f, %3.0f) -> base (%6.1f, %6.1f) mm  h=%g%s%s"
              % (tag, label, d.conf, u, v, x, y, p["h"], extra, "  (화면 가장자리에 걸림)" if info["edge"] else ""))
    out = Vi.draw(img, dets) if dets else img.copy()
    for d, label, p, x, y, info in rows:
        x1, y1 = int(d.box[0]), int(d.box[3])
        txt = "(%.0f,%.0f)mm" % (x, y) + (" " + info["sub"] if info.get("sub") else "")
        cv2.putText(out, txt, (x1, min(y1 + 16, out.shape[0] - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (40, 90, 240), 2)
    return rows, out


def merge_rows(rows, dist=SCAN_MERGE_MM):
    """여러 각도에서 본 같은 물체 (dist mm 안) 는 하나만 남긴다: 화면 가장자리에 안 걸린 것, 그다음 conf 높은 것"""
    best = sorted(rows, key=lambda r: (r[5].get("edge", 0), -r[0].conf))
    out = []
    for r in best:
        if all(np.hypot(r[3] - o[3], r[4] - o[4]) >= dist for o in out):
            out.append(r)
    return out


def observe(arm, cap, det, classes, H, cam, a):
    """LOOK 에서 한 장 찍어 검출 -> [(검출, 이름, 파라미터, x, y, 측정값)] (conf 높은 순).  영상 저장
    이름: 불량품이면 "defective item:ball" 처럼 하위 종류가 붙는다
    --scan 이면 서보 1 만 여러 각도로 돌려 찍고 합친다 (H 는 LOOK 하나로, 좌표를 회전)"""
    import cv2
    import vision as Vi
    if a.scan and a.dry:
        print("  (--dry 라 팔이 돌지 않으므로 --scan 대신 지금 자세 한 장만 본다)")
    if a.scan and not a.dry:
        rows, pics = [], []
        for s1 in a.scan:
            pose = [s1] + list(arm.LOOK[1:])
            arm.move_pose(pose)
            time.sleep(SCAN_SETTLE)
            img = Vi.fresh_frame(cap, 5)
            if img is None:
                print("카메라 프레임 없음 (서보 1 = %d)" % s1)
                continue
            rot = a.base_gain * (s1 - arm.LOOK[0])
            r, out = detect_view(img, det, classes, H, cam, a, rot, "[%3d] " % s1)
            cv2.putText(out, "s1=%d" % s1, (8, out.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 255), 2)
            rows += r
            pics.append(cv2.resize(out, (320, 240)))
        if pics:
            cv2.imwrite(OUT_IMG, np.hstack(pics))
        rows = merge_rows(rows)
        if len(rows):
            print("  합친 결과 %d 개: %s" % (len(rows), ", ".join("%s (%.0f, %.0f)" % (r[1], r[3], r[4]) for r in rows)))
    else:
        if not a.dry:
            arm.move_pose(arm.LOOK)
        img = Vi.fresh_frame(cap, 5)
        if img is None:
            print("카메라 프레임 없음")
            return None
        rows, out = detect_view(img, det, classes, H, cam, a)
        cv2.imwrite(OUT_IMG, out)
    if not rows:
        print("물체가 보이지 않음 (%s)" % OUT_IMG)
    return sorted(rows, key=lambda r: -r[0].conf)


# ================================================================ 모드
def run_check(arm, a):
    """시트의 기준점(WORLD) 위로 그리퍼 끝을 보낸다 -> 마커 중심을 가리키는지 눈으로 확인.
    어긋나면: 시트 위치(WORLD) 또는 기구학 링크 길이 / 서보 영점을 의심"""
    print("기준점 %d 곳 위 %.0f mm 로 차례로 이동합니다 (시트를 캘리브레이션 때 자리 그대로 둘 것)" % (len(WORLD), CHECK_Z))
    if not confirm("시작?", a):
        return
    for i in sorted(WORLD):
        x, y = WORLD[i]
        print("id %d -> (%.1f, %.1f, %.0f) mm" % (i, x, y, CHECK_Z))
        if not a.dry and arm.move_xyz(x, y, CHECK_Z) and not a.yes:
            try:
                input("  마커 중심과의 차이를 확인 후 Enter")
            except EOFError:
                pass
    if not a.dry:
        arm.move_pose(arm.LOOK)


def run_pix(arm, H, cam, a):
    u, v = a.pix
    p = params_for(None, a)
    h = a.cli_h or 0.0                        # --pix 의 --h 는 '그 점의 높이'
    x, y = to_base(H, u, v, h, cam)
    print("pixel (%.0f, %.0f), h=%.0f mm -> base (%.1f, %.1f) mm   (r = %.0f mm)"
          % (u, v, h, x, y, np.hypot(x, y)))
    if a.pick and p["grasp_z"] is None:
        p["h"] = 2.0 * h                      # 그 점 높이에서 쥔다
    act(arm, x, y, h, a, p)


def run_detect(arm, H, cam, a):
    import vision as Vi
    det, classes = make_det(a)
    if a.sort:
        print("분류 규칙: %s -> 왼쪽 상자 (%.0f, %.0f),  나머지 -> 오른쪽 상자 (%.0f, %.0f)"
              % (", ".join(DEFECT_CLASSES), a.box_left[0], a.box_left[1], a.box_right[0], a.box_right[1]))
    count, last, repeat = {}, None, 0
    cap = Vi.open_camera(a.camera)
    try:
        while True:
            rows = observe(arm, cap, det, classes, H, cam, a)
            if not rows:
                break
            print("  영상: %s" % OUT_IMG)
            d, label, p, x, y, _ = rows[0]
            print("목표: %s   [%s]" % (label, fmt_params(p)))
            if a.loop and last is not None and np.hypot(x - last[0], y - last[1]) < 15.0:
                repeat += 1                  # 방금 집은 자리에 또 있다 = 집기 실패
                if repeat >= MAX_REPEAT:
                    print("같은 자리 물체를 %d 번 연속 못 옮김 -> 중단 (--tune 으로 이 클래스 파라미터 확인)" % repeat)
                    break
            else:
                repeat = 0
            last = (x, y)
            place_name, place = sort_box(label, a) if a.sort else ("", None)
            clear_h = max([r[2]["h"] for r in rows[1:]] or [0.0])   # 남은 물체 중 가장 큰 높이 -> 그 위로 옮긴다
            if not act(arm, x, y, p["h"] / 2.0, a, p, place, place_name, clear_h):
                break
            count[label] = count.get(label, 0) + 1
            if not a.loop or a.dry:          # dry 는 물체가 그대로라 한 번만
                break
    finally:
        cap.release()
        det.close()
        if count and a.pick and not a.dry:
            print("집기 시도 (클래스별 횟수):", ", ".join("%s %d" % kv for kv in sorted(count.items())))


TUNE_HELP = """명령
  Enter            지금 값으로 집기 -> 놓기 실행 (끝나면 LOOK 으로 돌아와 다시 검출)
  키=값 ...        이 클래스 값 바꾸기 (예: reach=6 grip_close=140 grasp_z=none). 바로 계획을 다시 계산
                   불량품은 하위 종류(defective item:ball / :vita / :cup)마다 따로 저장된다
  as ball|vita|cup|cube|auto   불량품 하위 종류를 이 물체에 대해 직접 지정 (판정이 틀렸을 때. auto = 자동 판정)
  rule 키=값 ...   불량품 판정 기준 바꾸기 (ball_w_max, brown_frac, brown_v_max, dark_frac, dark_v_max, cube_round_max, cube_vivid_min). save 로 함께 저장
  r                다시 검출 (물체를 옮겨 놓은 뒤)
  n                다음 물체 (같은 화면의 다른 검출)
  reset            이 클래스의 이번 세션 수정 취소 (파일 값으로)
  save             지금 값들을 grasp_params.json 에 저장
  all              모든 클래스의 현재 값 보기
  q                종료 (저장 안 한 수정이 있으면 물어 봄)"""


def all_labels(names):
    """모델 클래스 + 불량 하위 종류 이름 목록"""
    out = []
    for n in names:
        out.append(n)
        if is_defect(n):
            out += ["%s:%s" % (n, s) for s in DEFECT_PARENT]
    return out


def print_param_table(a, labels, dirty=()):
    print("  %-22s %s" % ("(기본)", fmt_params(params_for(None, a))))
    for n in labels:
        mark = " *" if _key(n) in dirty else ("  (파일)" if _key(n) in a.store else "")
        note = ""
        if ":" in n:
            note = "  <- %s 값을 물려받음" % DEFECT_PARENT[n.split(":", 1)[1]]
        print("  %-22s %s%s%s" % (n, fmt_params(params_for(n, a)), mark, note))
    print("  불량 판정 기준: %s" % "  ".join("%s=%g" % kv for kv in sorted(DEFECT_RULES.items())))


def parse_rules(text):
    out = {}
    for tok in text.replace(",", " ").split():
        k, _, v = tok.partition("=")
        if k not in DEFECT_RULES or not v:
            raise ValueError("'%s' : rule 키는 %s" % (tok, ", ".join(sorted(DEFECT_RULES))))
        out[k] = float(v)
    return out


def run_tune(arm, H, cam, a):
    """클래스별 집기 · 놓기 시험과 파라미터 조정.  수정은 세션 안에서 바로 적용되고 save 로 파일에 남긴다"""
    import vision as Vi
    det, classes = make_det(a)
    names = dict(a.store_names)
    dirty = set()
    forced = {}                                  # 물체 순번 -> 직접 지정한 불량 하위 종류 (이번 검출 동안만)
    print(TUNE_HELP)
    print("놓는 곳: %s" % ("--place (%.0f, %.0f)" % tuple(a.place) if a.place else
                          "분류 규칙 (불량 -> 왼쪽 %s, 나머지 -> 오른쪽 %s)" % (tuple(a.box_left), tuple(a.box_right))))
    cap = Vi.open_camera(a.camera)

    def ask(prompt):
        try:
            return input(prompt).strip()
        except EOFError:
            return "q"

    def show_all():
        print_param_table(a, all_labels(getattr(det, "names", [])), dirty)

    def save():
        save_params(a.params_file, a.store, names)
        dirty.clear()

    def new_obs():
        forced.clear()
        return observe(arm, cap, det, classes, H, cam, a), 0

    try:
        rows, idx = new_obs()
        while True:
            if not rows:
                cmd = ask("물체를 놓고 Enter (save / all / q) > ")
                if cmd == "q":
                    break
                if cmd == "save":
                    save()
                elif cmd == "all":
                    show_all()
                else:
                    rows, idx = new_obs()
                continue
            i = idx % len(rows)
            d, label, _, _, _, info = rows[i]
            if "width" in info:                          # 불량품: 기준을 바꿨거나 직접 지정했으면 다시 판정
                sub = forced.get(i) or defect_subtype(info["width"], info["brown"], info["dark"], info["vivid"], info.get("round"))
                label = "%s:%s" % (d.name, sub)
            p = params_for(label, a)                     # 수정이 바로 반영되도록 매번 다시 계산
            x, y = to_base(H, d.center[0], d.center[1], p["h"] / 2.0, cam)   # h 를 바꾸면 위치도 바뀐다
            place_name, place = (("--place", tuple(a.place)) if a.place else sort_box(label, a))
            print("\n[%s] conf %.2f  위치 (%.1f, %.1f) mm%s" % (label, d.conf, x, y, "  *수정됨" if _key(label) in dirty else ""))
            if "width" in info:
                print("  측정: 폭 %.0f mm (ball 기준 <= %g), 갈색 %.0f %% (vita 기준 >= %.0f %%), 어두움 %.0f %% (vita 기준 >= %.0f %%)  -> %s%s"
                      % (info["width"], DEFECT_RULES["ball_w_max"], 100 * info["brown"], 100 * DEFECT_RULES["brown_frac"],
                         100 * info["dark"], 100 * DEFECT_RULES["dark_frac"], label.split(":")[1], "  (직접 지정)" if i in forced else ""))
                print("        선명색 %.0f %% (cube 기준 >= %.0f %%), 원형도 %s (cube 기준 < %.2f)"
                      % (100 * info["vivid"], 100 * DEFECT_RULES["cube_vivid_min"],
                         "%.2f" % info["round"] if "round" in info else "-(화면에 잘림)", DEFECT_RULES["cube_round_max"]))
            print("  %s" % fmt_params(p))
            pl = plan_pick(arm, x, y, p)
            if pl:
                print("  %s\n  놓기: %s (%.0f, %.0f, z=%.0f)" % (pl[3], place_name, place[0], place[1], p["place_z"]))
            cmd = ask("Enter=실행 | 키=값 | as | rule | r n reset save all q > ")
            if cmd == "":
                if pl is None:
                    print("  계획이 없어 실행할 수 없음 (값을 바꾸거나 물체를 옮길 것)")
                    continue
                if a.dry:
                    print("  [dry] 이동 안 함")
                    continue
                clear_h = max([r[2]["h"] for j, r in enumerate(rows) if j != i] or [0.0])
                ok = do_pick_place(arm, pl[0], pl[1], pl[2], p, place, clear_h)
                print("  실행 %s. 결과를 보고 값을 고치거나, 물체를 다시 놓고 r" % ("완료" if ok else "실패(IK 거부)"))
                rows, idx = new_obs()
            elif cmd == "r":
                rows, idx = new_obs()
            elif cmd == "n":
                idx += 1
            elif cmd.startswith("as "):
                sub = cmd[3:].strip()
                if "width" not in info:
                    print("  불량품이 아니라 하위 종류를 지정할 수 없음")
                elif sub == "auto":
                    forced.pop(i, None)
                elif sub in DEFECT_PARENT:
                    forced[i] = sub
                else:
                    print("  as 뒤에는 %s 또는 auto" % " / ".join(DEFECT_PARENT))
            elif cmd.startswith("rule"):
                try:
                    DEFECT_RULES.update(parse_rules(cmd[4:]))
                    dirty.add("_rules")
                except ValueError as e:
                    print("  %s" % e)
            elif cmd == "reset":
                saved, _ = load_params(a.params_file)
                if _key(label) in saved:
                    a.store[_key(label)] = saved[_key(label)]
                else:
                    a.store.pop(_key(label), None)
                dirty.discard(_key(label))
            elif cmd == "save":
                save()
            elif cmd == "all":
                show_all()
            elif cmd == "q":
                if dirty and ask("저장 안 한 수정: %s. 저장할까요? [y/N] "
                                 % ", ".join(names.get(k, k) for k in sorted(dirty))).lower() == "y":
                    save()
                break
            else:
                try:
                    edits = parse_edits(cmd)
                except ValueError as e:
                    print("  %s" % e)
                    continue
                k = _key(label)
                a.store.setdefault(k, {}).update(edits)
                names[k] = label
                dirty.add(k)
                for key in edits:
                    if getattr(a, "cli_" + key, None) is not None:
                        print("  주의: 명령줄 --%s 가 있어서 '%s' 수정이 가려짐" % (key.replace("_", "-"), key))
    finally:
        cap.release()
        det.close()


def show_params(a):
    print("파일: %s%s" % (a.params_file, "" if os.path.exists(a.params_file) else "  (아직 없음 - 기본값 사용)"))
    model = ["Vita 500", "battery", "cube", "defective item", "eraser", "paper cup", "table tennis ball"]
    print_param_table(a, all_labels(model))


def main():
    ap = argparse.ArgumentParser(description="호모그래피(H.npy) 픽셀 -> 베이스 좌표 -> 로봇팔 이동")
    m = ap.add_mutually_exclusive_group(required=True)
    m.add_argument("--check", action="store_true", help="시트 기준점 위로 이동해 H / 기구학 검증")
    m.add_argument("--pix", type=float, nargs=2, metavar=("U", "V"), help="이 픽셀로 이동")
    m.add_argument("--detect", action="store_true", help="YOLO 로 찾은 물체로 이동")
    m.add_argument("--tune", action="store_true", help="클래스별 집기 · 놓기 시험 + 파라미터 조정 · 저장")
    m.add_argument("--params", action="store_true", help="클래스별 파라미터 보기")
    ap.add_argument("--params-file", default=PARAMS_FILE, help="클래스별 파라미터 파일 (기본 %s)" % PARAMS_FILE)
    ap.add_argument("--homography", default="H.npy")
    ap.add_argument("--cam", type=float, nargs=3, metavar=("X", "Y", "Z"), default=None,
                    help="LOOK 자세 렌즈 위치 실측값 (mm). 없으면 기구학 계산값")
    ap.add_argument("--pick", action="store_true", help="이동 대신 집기")
    g = ap.add_argument_group("파라미터 (주면 파일 값보다 우선, 모든 클래스에 적용)")
    g.add_argument("--h", dest="cli_h", type=float, default=None,
                   help="물체 높이 (mm). --pix 에선 그 점의 높이")
    g.add_argument("--grasp-z", dest="cli_grasp_z", type=float, default=None, help="쥐는 높이 (mm). 기본 h/2")
    g.add_argument("--grasp-depth", dest="cli_grasp_depth", type=float, default=None,
                   help="손가락 끝 -> 쥐는 지점 거리 (mm, 기본 %g)" % PARAM_DEFAULTS["grasp_depth"])
    g.add_argument("--reach", dest="cli_reach", type=float, default=None,
                   help="로봇에서 멀어지는 쪽 보정 (mm, 기본 %g)" % PARAM_DEFAULTS["reach"])
    g.add_argument("--grip-open", dest="cli_grip_open", type=float, default=None)
    g.add_argument("--grip-close", dest="cli_grip_close", type=float, default=None)
    g.add_argument("--lift", dest="cli_lift", type=float, default=None)
    g.add_argument("--place-z", dest="cli_place_z", type=float, default=None)
    ap.add_argument("--place", type=float, nargs=2, metavar=("X", "Y"), default=None, help="집은 뒤 놓을 곳 (mm)")
    ap.add_argument("--sort", action="store_true",
                    help="클래스별 상자에 놓기: 불량품(defective item) -> 왼쪽, 나머지 -> 오른쪽. --pick 자동")
    ap.add_argument("--box-left", type=float, nargs=2, metavar=("X", "Y"), default=BOX_LEFT,
                    help="불량품 상자 (mm, 기본 %g %g)" % BOX_LEFT)
    ap.add_argument("--box-right", type=float, nargs=2, metavar=("X", "Y"), default=BOX_RIGHT,
                    help="정상품 상자 (mm, 기본 %g %g)" % BOX_RIGHT)
    ap.add_argument("--cls", nargs="*", default=None, help="이 클래스만")
    ap.add_argument("--det", default="yolo", help="yolo | ssd | onnx | auto")
    ap.add_argument("--engine", default=None,
                    help="YOLO 엔진 (YOLO 폴더 기준, 기본 vision.YOLO_ENGINE = models/yolo11n_set_v9_fp16.engine)")
    ap.add_argument("--yaml", default=None, help="엔진과 짝인 클래스 목록 (기본 vision.YOLO_YAML = models/data_set_v9.yaml)")
    ap.add_argument("--conf", type=float, default=0.5)
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--loop", action="store_true", help="--detect: 물체가 없을 때까지 반복")
    ap.add_argument("--scan", type=int, nargs="*", default=None, metavar="S1",
                    help="--detect: 서보 1 (베이스) 만 이 각도들로 돌려 찍고 합친다. 값 없이 쓰면 %s" % SCAN_ANGLES)
    ap.add_argument("--base-gain", type=float, default=BASE_GAIN,
                    help="실제 베이스 회전 / 명령 회전 (기본 %g, ArUco 실측)" % BASE_GAIN)
    ap.add_argument("--dry", action="store_true", help="팔은 움직이지 않음")
    ap.add_argument("--yes", action="store_true", help="이동 전 확인 생략")
    a = ap.parse_args()
    if a.sort:
        if not a.detect:
            ap.error("--sort 는 --detect 와 함께 쓸 것 (클래스를 알아야 상자를 고른다)")
        if a.place:
            ap.error("--sort 와 --place 는 함께 쓸 수 없음 (상자는 --box-left / --box-right)")
        a.pick = True
    if a.place and not (a.pick or a.tune):
        ap.error("--place 는 --pick 과 함께 쓸 것")
    if a.scan is not None:
        if not a.detect:
            ap.error("--scan 은 --detect 와 함께 쓸 것")
        a.scan = a.scan or list(SCAN_ANGLES)
        bad = [s for s in a.scan if not 40 <= s <= 140]
        if bad:
            ap.error("--scan 각도는 40~140 만: %s" % bad)
    a.store, a.store_names = load_params(a.params_file)
    if a.params:
        return show_params(a)

    import dofbot_arm as arm
    if a.check:
        return run_check(arm, a)

    H = load_h(a.homography)
    cam = tuple(a.cam) if a.cam else look_cam(arm)
    print("LOOK %s, 렌즈 위치 cam = (%.0f, %.0f, %.0f) mm%s"
          % (arm.LOOK, cam[0], cam[1], cam[2], "" if a.cam else " (기구학 계산값)"))
    print("클래스별 파라미터: %s" % (a.params_file if os.path.exists(a.params_file) else "기본값 (파일 없음)"))
    if not a.dry:
        arm.move_pose(arm.LOOK)
    if a.pix:
        run_pix(arm, H, cam, a)
    elif a.tune:
        run_tune(arm, H, cam, a)
    else:
        run_detect(arm, H, cam, a)


if __name__ == "__main__":
    main()
