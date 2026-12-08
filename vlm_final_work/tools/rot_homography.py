#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""회전 관측 시점 (BASE_RIGHT 70 · BASE_LEFT 110) 전용 호모그래피 만들기 — 모터 · 카메라 없음 (기존 ArUco 촬영 기록 사용)

왜: 지금은 회전 시점 좌표를 'LOOK 의 H.npy 로 구한 뒤 베이스를 BASE_GAIN (0.95) x 명령각 만큼 돌린다' 로 근사한다.
    2026-12-06 rot_verify 마커 기록: 실제 회전은 오른쪽 -20.6 도, 왼쪽 +18.1 도 (명령 +-20) -> 회전 시점 마커 오차 평균 6~10 mm
    시점마다 마커 모서리로 H 를 직접 구하면 (교차 검증) 평균 1~2 mm
기준 좌표계: 기존 LOOK H.npy (오늘 실제 파지가 맞은 좌표계) 를 그대로 기준으로 둔다.
    같은 날 LOOK (90) 마커 기록으로 '보정판 좌표 -> H.npy 좌표' 2D 강체 변환 T 를 구해 회전 시점 H 에 곱한다 (H_s = T . H_board)
    -> 모든 시점의 좌표가 LOOK H.npy 와 같은 좌표계. H.npy 자체는 바꾸지 않는다
결과: rot_homography.json  {"70": {"H": 3x3, "angle_deg": 실제 회전각 (H.npy 좌표계 기준), ...}, "110": {...}, 출처 · 검증 수치}

  python3 tools/rot_homography.py                         # 기본: log/rot_verify 의 2026-12-06 두 기록
  python3 tools/rot_homography.py --runs <dir1> <dir2>    # 새로 찍은 기록 (tools/rot_verify.py capture, 보정판 위)
"""
from __future__ import print_function

import argparse
import io
import json
import math
import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
os.chdir(HERE)
import calib_board as B  # noqa: E402
import dofbot_kin as K  # noqa: E402
import homography_move as HM  # noqa: E402
import view_planner as V  # noqa: E402
from calib_homography import pix2base  # noqa: E402

OUT = os.path.join(HERE, "rot_homography.json")
DEFAULT_RUNS = ["~/project/vlm/log/rot_verify/20261206_165618", "~/project/vlm/log/rot_verify/20261206_165919"]
FILES = {90: "00_s1_90.json", 70: "01_s1_70.json", 110: "02_s1_110.json"}


def load(run, s1):
    with io.open(os.path.join(os.path.expanduser(run), FILES[s1]), encoding="utf-8") as f:
        d = json.load(f)
    px, wd, ids = [], [], []
    for mid, c in (d.get("markers") or {}).items():
        mid = int(mid)
        if mid in B.CORNERS:
            for p, w in zip(c, B.CORNERS[mid]):
                px.append(p)
                wd.append(w)
                ids.append(mid)
    return np.float32(px), np.float32(wd), np.array(ids), d.get("servo_read")


def fitH(px, wd):
    H, _m = cv2.findHomography(px, wd, cv2.RANSAC, 3.0)
    return H


def apply(H, px):
    return cv2.perspectiveTransform(np.float32(px).reshape(-1, 1, 2), H).reshape(-1, 2)


def rigid(src, dst):
    """2D 강체 (회전 + 이동) 최소제곱: dst ~ R src + t. 반환 3x3"""
    ms, md = src.mean(0), dst.mean(0)
    a, b = src - ms, dst - md
    ang = math.atan2((a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum(), (a * b).sum())
    c, s = math.cos(ang), math.sin(ang)
    R = np.array([[c, -s], [s, c]])
    t = md - R @ ms
    return np.array([[c, -s, t[0]], [s, c, t[1]], [0, 0, 1.0]]), math.degrees(ang)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=DEFAULT_RUNS)
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    H0 = np.load("H.npy")
    cam = [float(v) for v in V.chain(K.servo_to_q([90.0, 120.0, 0.0, 0.0, 90.0]))["cam"]]
    # 1. 보정판 좌표 -> H.npy 좌표계: 기록마다 따로 (보정판을 깔 때마다 위치가 조금씩 다름, LOOK 마커로)
    Ts = {}
    for r in a.runs:
        px90, wd90, _i, _s = load(r, 90)
        h0_90 = np.array([pix2base(H0, u, v) for u, v in px90])
        T, t_ang = rigid(wd90, h0_90)
        res_T = np.linalg.norm(apply(T, wd90) - h0_90, axis=1)
        Ts[r] = T
        print(u"%s 보정판 -> H.npy 좌표계: 회전 %.2f 도, 이동 (%.1f, %.1f) mm, 잔차 평균 %.1f 최대 %.1f mm (LOOK 점 %d)" % (
            os.path.basename(os.path.normpath(r)), t_ang, T[0, 2], T[1, 2], res_T.mean(), res_T.max(), len(px90)))
    out = dict(_note=u"회전 관측 시점 전용 호모그래피 (픽셀 -> 베이스 mm, z=0). H.npy (LOOK) 좌표계에 맞춤. tools/rot_homography.py 로 생성",
               created=time.strftime("%Y-%m-%d %H:%M:%S"), runs=a.runs, frame=u"H.npy (LOOK) 좌표계",
               board_to_h0=dict((os.path.basename(os.path.normpath(r)), dict(
                   angle_deg=round(math.degrees(math.atan2(T[1, 0], T[0, 0])), 3), tx=round(float(T[0, 2]), 2),
                   ty=round(float(T[1, 2]), 2))) for r, T in Ts.items()), views={})
    for s1 in (70, 110):
        data = [load(r, s1) for r in a.runs]
        px = np.vstack([d[0] for d in data])
        tgt = np.vstack([apply(Ts[r], d[1]) for r, d in zip(a.runs, data)])     # 정답 (기록마다 H.npy 좌표계로)
        ids = np.concatenate([d[2] + 1000 * i for i, d in enumerate(data)])
        Hs = fitH(px, tgt)                                  # 픽셀 -> H.npy 좌표계 직접
        Hs = Hs / Hs[2, 2]
        T = np.eye(3)
        e_fit = np.linalg.norm(apply(Hs, px) - tgt, axis=1)
        loo = []
        for mid in sorted(set(ids)):
            k = ids != mid
            Hl = fitH(px[k], tgt[k])
            loo += list(np.linalg.norm(apply(Hl, px[~k]) - tgt[~k], axis=1))
        rot = math.radians(HM.BASE_GAIN * (s1 - 90))
        c, s = math.cos(rot), math.sin(rot)
        old = np.array([(c * x - s * y, s * x + c * y) for x, y in (pix2base(H0, u, v) for u, v in px)])
        e_old = np.linalg.norm(old - tgt, axis=1)
        # 실제 회전각 (H.npy 좌표계): LOOK H 로 구한 좌표 -> 이 시점 정답 의 원점 둘레 회전
        p0 = np.array([pix2base(H0, u, v) for u, v in px])
        ang = math.degrees(math.atan2((p0[:, 0] * tgt[:, 1] - p0[:, 1] * tgt[:, 0]).sum(), (p0 * tgt).sum()))
        out["views"][str(s1)] = dict(H=[[float(v) for v in r] for r in Hs], angle_deg=round(ang, 3), n_points=int(len(px)),
                                     servo_read=[d[3] for d in data], fit_mean_mm=round(float(e_fit.mean()), 2),
                                     loo_mean_mm=round(float(np.mean(loo)), 2), loo_max_mm=round(float(np.max(loo)), 2),
                                     old_mean_mm=round(float(e_old.mean()), 2), old_max_mm=round(float(e_old.max()), 2))
        print(u"s1=%3d: 점 %d | 새 H 맞춤 평균 %.1f mm | 마커 하나씩 빼고 평균 %.1f 최대 %.1f mm | 기존 방식 평균 %.1f 최대 %.1f mm | 실제 회전 %.1f 도 (가정 %.1f)" % (
            s1, len(px), e_fit.mean(), np.mean(loo), np.max(loo), e_old.mean(), e_old.max(), ang, HM.BASE_GAIN * (s1 - 90)))
    with io.open(a.out, "w", encoding="utf-8") as f:
        f.write(json.dumps(out, ensure_ascii=False, indent=1) + u"\n")
    print(u"저장: %s" % a.out)


if __name__ == "__main__":
    main()
