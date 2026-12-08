# -*- coding: utf-8 -*-
"""화면 가장자리에서 잘린 물체의 좌표 보정 (원기둥 투영 맞춤) — 연구 · 검증용 계산 모듈 (실행 흐름에 연결 전)

수학
  카메라 모델 (homography_move / calib_homography.pix2base 와 같은 것):
    작업대 면 z=0 위의 점 g 는 픽셀 p 와 H 로 대응: g = H p (동차 좌표)
    높이 z 인 3D 점 P 는 렌즈 C 에서 P 로 가는 직선이 작업대와 만나는 점 g 에 찍힌다:
        g = C + (P - C) * C_z / (C_z - P_z)      ->  p = H^-1 g
    (pix2base 의 '닮은 삼각형 보정' 을 거꾸로 푼 식. 같은 H · 같은 C 를 쓰므로 기존 좌표와 일관)
  물체: 중심 (X, Y) 의 회전체 (단면 [(z, r)]: 비타500 병 · 종이컵 · 탁구공. 위에서 보면 둥근 물체만)
    -> 각 높이 원 둘레 점을 투영한 픽셀들의 최소 · 최대 = 예측 bbox (u1, v1, u2, v2)
  회전 관측 (서보 1 = s1): 기존과 같이 LOOK 의 H 로 구한 좌표를 베이스 축 둘레로 rot(s1) 만큼 돌린 것이 베이스 좌표
    -> 후보 중심을 -rot 만큼 돌려 LOOK 좌표계에서 투영
  여러 관측 자세의 bbox 를 함께 맞추면 한 장에서 마주 보는 변이 모두 잘려도 다른 장으로 위치가 정해진다
  맞춤: 잘리지 않은 변 (화면 경계에 닿지 않은 변) 의 관측값과 예측값 차이 제곱합을 최소로 하는 (X, Y)
        잘린 변은 '예측 변이 화면 밖까지 나가야 함' (부등식) 으로만 사용
  식별 가능 조건: 가로 (left / right 중 하나 이상) 와 세로 (top / bottom 중 하나 이상) 변이 각각 보여야 위치가 정해진다
  불확실도: 남은 차이 (픽셀) x 그 위치의 mm/픽셀 + 검증 데이터로 정한 물체별 기준

이 모듈은 좌표를 '계산' 만 한다. 파지 허용 여부는 실측 비교 (tools/edge_coord_study.py) 로 정한 기준으로 따로 판단.
"""
from __future__ import print_function

import io
import json
import math
import os

import numpy as np

IMG_W, IMG_H = 640, 480
EDGE_PX = 3
N_ANG = 36
# 물체 단면 모양: [(높이 z mm, 반지름 mm), ...] 아래에서 위로. 실측값은 edge_shape.json 으로 덮어씀 (없으면 아래 가정값)
# 가정값 (실측 전): 비타500 = 몸통 지름 52 (multi_view.SIZE_MM) · 높이 128 (grasp_params) 원기둥,
#                  종이컵 = 지름 55 · 높이 70 원기둥, 탁구공 = 지름 40 구 (원 몇 개)
SHAPE = {"Vita 500": [(0.0, 26.0), (128.0, 26.0)], "paper cup": [(0.0, 27.5), (70.0, 27.5)],
         "table tennis ball": [(0.0, 8.0), (6.0, 14.0), (20.0, 20.0), (34.0, 14.0), (40.0, 8.0)]}
SHAPE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "edge_shape.json")
try:
    with io.open(SHAPE_FILE, encoding="utf-8") as _f:
        SHAPE.update({k: [tuple(map(float, r)) for r in v] for k, v in json.load(_f).items() if not k.startswith("_")})
except (IOError, OSError, ValueError):
    pass


def shape_of(name):
    """반환 단면 [(z, r)] 또는 None. 불량품은 짝 정상품 모양 (defective item:vita -> Vita 500)"""
    if name in SHAPE:
        return SHAPE[name]
    sub = {"vita": "Vita 500", "cup": "paper cup", "ball": "table tennis ball"}
    if ":" in name:
        return SHAPE.get(sub.get(name.split(":", 1)[1], ""))
    return None


def rot_xy(x, y, deg):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return c * x - s * y, s * x + c * y


def project(Hinv, cam, P):
    """3D 점들 P (N, 3) (LOOK 좌표계) -> 픽셀 (N, 2)"""
    C = np.asarray(cam, float)
    k = C[2] / (C[2] - P[:, 2])
    g = C[:2] + (P[:, :2] - C[:2]) * k[:, None]
    q = np.c_[g, np.ones(len(g))] @ Hinv.T
    return q[:, :2] / q[:, 2:3]


def body_points(cx, cy, prof):
    """중심 (cx, cy) 배열 (M,) -> (M, len(prof) * N_ANG, 3): 단면의 각 높이 원 둘레"""
    t = np.linspace(0, 2 * np.pi, N_ANG, endpoint=False)
    out = []
    for z, r in prof:
        out.append(np.stack([cx[:, None] + r * np.cos(t)[None, :], cy[:, None] + r * np.sin(t)[None, :],
                             np.full((len(cx), N_ANG), z)], -1))
    return np.concatenate(out, 1)


def predict_boxes(H, cam, cx_base, cy_base, rot_deg, prof):
    """베이스 좌표 후보 중심들 -> 그 관측 자세 (rot) 에서의 예측 bbox (M, 4)"""
    lx, ly = rot_xy(np.asarray(cx_base, float), np.asarray(cy_base, float), -rot_deg)
    P = body_points(np.atleast_1d(lx), np.atleast_1d(ly), prof)
    M = P.shape[0]
    px = project(np.linalg.inv(H), cam, P.reshape(-1, 3)).reshape(M, -1, 2)
    return np.c_[px[:, :, 0].min(1), px[:, :, 1].min(1), px[:, :, 0].max(1), px[:, :, 1].max(1)]


def cut_sides(box):
    x1, y1, x2, y2 = [float(v) for v in box[:4]]
    return [n for n, f in (("left", x1 <= EDGE_PX), ("right", x2 >= IMG_W - 1 - EDGE_PX), ("top", y1 <= EDGE_PX),
                           ("bottom", y2 >= IMG_H - 1 - EDGE_PX)) if f]


def _cost(pred, box, cut):
    obs = np.asarray(box[:4], float)
    c = np.zeros(len(pred))
    lim = {"left": 0.0, "top": 0.0, "right": IMG_W - 1.0, "bottom": IMG_H - 1.0}
    for i, n in enumerate(("left", "top", "right", "bottom")):
        if n in cut:                                     # 잘린 변: 예측이 화면 밖까지 나가야 함 (안 나가면 벌점)
            d = (pred[:, i] - lim[n]) if n in ("left", "top") else (lim[n] - pred[:, i])
            c += np.where(d > 0, d, 0.0) ** 2
        else:
            c += (pred[:, i] - obs[i]) ** 2
    return c


def fit(views, name, H, cam, base_gain, guess, span=80.0):
    """views = [(box, s1), ...] 같은 물체의 한 장 이상 (여러 관측 자세를 함께 맞춤).
    반환 dict(ok, x, y, rms_px, n_vis_sides, why). guess = 기존 방식 좌표 (탐색 시작점, 베이스 좌표)"""
    prof = shape_of(name)
    if prof is None:
        return dict(ok=False, why=u"모양 모델 없음 (%s)" % name)
    cuts = [cut_sides(b) for b, _s in views]
    horiz = any(not ("left" in c and "right" in c) for c in cuts)
    vert = any(not ("top" in c and "bottom" in c) for c in cuts)
    if not (horiz and vert):
        return dict(ok=False, why=u"모든 장에서 마주 보는 두 변이 잘림 -> 위치 결정 불가", cuts=cuts)
    best = None
    for step, rng in ((2.0, span), (0.5, 4.0), (0.1, 1.0)):
        c0 = (guess if best is None else (best[0], best[1]))
        g = np.arange(-rng, rng + 1e-9, step)
        X, Y = np.meshgrid(c0[0] + g, c0[1] + g)
        X, Y = X.ravel(), Y.ravel()
        cost = np.zeros(len(X))
        for (box, s1), cut in zip(views, cuts):
            cost += _cost(predict_boxes(H, cam, X, Y, base_gain * (float(s1) - 90.0), prof), box, cut)
        i = int(np.argmin(cost))
        best = (float(X[i]), float(Y[i]), float(cost[i]))
    n_vis = sum(4 - len(c) for c in cuts)
    return dict(ok=True, x=round(best[0], 1), y=round(best[1], 1), rms_px=round(math.sqrt(best[2] / max(1, n_vis)), 2),
                n_vis_sides=n_vis, cuts=cuts, why=u"")
