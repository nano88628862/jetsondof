# -*- coding: utf-8 -*-
"""비타500 (정상 · 불량) 위쪽 잘림 좌표 보정 - 2026-12-08 카메라 실측 (tools/vita_measure.py, 마커판 7 곳) 근거

문제: LOOK 에서 병 위쪽이 화면 밖으로 잘리면 bbox 중심 (높이 64 mm 평면 투영) 이 거의 안 움직여
      x 가 멀수록 짧게 나옴 (실측 -10 ~ -56 mm). 먼 비타500 빈손 · 밀어냄의 원인
보정 (파지 직전 LOOK 재검출, 위쪽 잘림 + 아래쪽 안 잘림 + bbox 아래 변 v_lo~v_hi px 일 때만):
  x = bbox 아래 변 가운데 픽셀 -> 바닥 (z=0) -> 카메라 반대쪽으로 병 반지름 R  (+ 아래 변 < 300 px 이면 실측 표 보간 'table',
      표가 없으면 slope x (300 - 아래 변)). 2 차 실측 (x 261 · 278) 에서 오차가 비례하지 않아 표 방식 (72~382 px)
      실측: 아래 변 >= 300 px 오차 +-2.5 mm, 직선 보정 후 남는 오차 <= 3.3 mm (같은 7 곳 맞춤 - 검증은 다른 위치로 따로)
  y = 기존 값 (옆 안 잘림 실측 +-3.5 mm). 왼쪽 · 오른쪽 잘림이면 'side_cut_bottom_y' 가 true 일 때만 하단 기반 y (실측 1 곳뿐 -> 기본 false)
범위 밖 · 조건 불만족 = 기존 좌표 그대로 (외삽 안 함)
설정 vita_fix.json (부를 때마다 읽음 -> 재시작 없이 끔). 환경 변수 VLM_VITA_FIX=0 / 1 (우선)
"""
import io
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
CFG_FILE = os.path.join(HERE, "vita_fix.json")
DEFAULT = dict(enabled=False, labels=["Vita 500", "defective item:vita"], R=23.0, v_lo=218, v_hi=382, v_knee=300,
               slope=0.187, edge_px=3, side_cut_bottom_y=False)


def load_cfg(path=None):
    cfg = dict(DEFAULT)
    try:
        with io.open(path or CFG_FILE, encoding="utf-8") as f:
            cfg.update(json.load(f))
    except (IOError, OSError, ValueError):
        pass
    return cfg


def is_target(label, cfg=None):
    cfg = cfg or load_cfg()
    return label in cfg["labels"]


def compute(label, box, H, cam, x_raw, y_raw, frame_wh=(640, 480), cfg=None):
    """반환 dict(applied, x, y, raw, dx, dy, v2, cut, reason)"""
    from calib_homography import pix2base
    cfg = cfg or load_cfg()
    env = os.environ.get("VLM_VITA_FIX")
    on = (env == "1") if env in ("0", "1") else bool(cfg.get("enabled"))
    x1, y1, x2, y2 = [float(v) for v in box[:4]]
    w, h = frame_wh
    e = float(cfg["edge_px"])
    cut = [n for n, c in (("left", x1 <= e), ("top", y1 <= e), ("right", x2 >= w - 1 - e), ("bottom", y2 >= h - 1 - e)) if c]
    res = dict(applied=False, x=float(x_raw), y=float(y_raw), raw=[round(float(x_raw), 1), round(float(y_raw), 1)],
               dx=0.0, dy=0.0, v2=round(y2), cut=cut, reason=None)
    if not on:
        res["reason"] = u"꺼짐"
    elif label not in cfg["labels"]:
        res["reason"] = u"비타500 아님"
    elif "top" not in cut:
        res["reason"] = u"위쪽 안 잘림 (기존 좌표)"
    elif "bottom" in cut:
        res["reason"] = u"아래 변 잘림"
    elif not cfg["v_lo"] <= y2 <= cfg["v_hi"]:
        res["reason"] = u"아래 변 %d px 실측 범위 (%d~%d) 밖 - 외삽 안 함" % (y2, cfg["v_lo"], cfg["v_hi"])
    if res["reason"]:
        return res
    px, py = pix2base(H, (x1 + x2) / 2.0, y2, 0.0, cam)
    ddx, ddy = px - cam[0], py - cam[1]
    n = math.hypot(ddx, ddy) or 1.0
    bx, by = px + cfg["R"] * ddx / n, py + cfg["R"] * ddy / n
    if y2 >= cfg["v_knee"]:
        corr = 0.0
    elif cfg.get("table"):                                     # 실측점 사이 직선 보간 (표 범위 안만 - 범위는 위 v_lo 검사)
        import numpy as np
        t = sorted(cfg["table"])
        corr = float(np.interp(y2, [q[0] for q in t], [q[1] for q in t]))
    else:
        corr = cfg["slope"] * (cfg["v_knee"] - y2)
    xn = bx + corr
    back = float(cfg.get("back_mm") or 0.0)                  # 파지 목표를 로봇 쪽 (반지름 방향) 으로 당김 (대회 현장 조정)
    if back:
        rr = math.hypot(xn, by) or 1.0
        xn = xn - back * xn / rr
    side = ("left" in cut) or ("right" in cut)
    yn = by if (side and cfg.get("side_cut_bottom_y")) else float(y_raw)
    res.update(applied=True, x=round(float(xn), 1), y=round(float(yn), 1), dx=round(float(xn - x_raw), 1),
               dy=round(float(yn - y_raw), 1), corr=round(float(corr), 1),
               y_src=u"하단 기반 (옆 잘림 설정)" if yn != float(y_raw) else u"기존")
    return res


def text(res):
    if not res.get("applied"):
        return u"비타500 좌표 보정 안 함: %s (기존 (%.0f, %.0f), 잘림 %s)" % (res["reason"], res["raw"][0], res["raw"][1], u"/".join(res["cut"]) or u"없음")
    return u"비타500 좌표 보정: 기존 (%.0f, %.0f) -> 파지 목표 (%.0f, %.0f), x %+.0f mm (아래 변 %d px, 직선 보정 %+.1f), y %s" % (
        res["raw"][0], res["raw"][1], res["x"], res["y"], res["dx"], res["v2"], res["corr"], res["y_src"])
