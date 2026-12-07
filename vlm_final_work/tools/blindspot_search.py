#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""재관측 회전 사각지대 대안 오프라인 탐색 (모터 · 카메라 없음, FK/IK 계산만)

문제: LOOK 팔 모양으로 베이스를 돌리면 그리퍼 끝 (높이 ~55 mm) 이 베이스 앞 반경 73~126 mm 를 쓸고 지나가는데
      이 영역은 어떤 LOOK 모양 관측 화면에도 들어오지 않는다 (sweep_check 가 '확인 못 한 곳' 으로 거부).

비교하는 전략 (모두 '후보' - 이 스크립트는 구동 경로를 활성화하지 않는다)
  A 기준: LOOK 모양 그대로 회전
  B 상승 -> 회전 -> 하강: 회전 중 팔 전체가 SAFE_Z 이상인 '이동 자세' T 를 찾고, LOOK->T (s1 고정) 상승, T 회전,
    T->회전 LOOK 하강. 하강 구간이 확인 못 한 곳을 지나는지 따로 표시
  C 상승 -> 회전 -> 높은 자세에서 관측: T 회전 자세 자체로 관측 (하강 없음). 카메라 화면이 작업대를 보는지
    실측 내부값 (아래 CAM_FIT) 으로 계산. 이 자세는 H 보정이 없으므로 '클래스 재확인 전용' (좌표 사용 불가)
측정: 각 구간을 관절 보간 (collision_guard.seg_steps) 하며 팔 점 (view_planner._arm_points) 최저 높이,
      SAFE_Z 아래로 내려가는 점이 확인 못 한 영역 (LOOK 화면 밖) 에 있는지, 관절 이동량 (비용)

  python3 tools/blindspot_search.py            -> log/blindspot_search.json + 표
"""
from __future__ import print_function

import io
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
os.chdir(HERE)
import collision_guard as CG  # noqa: E402
import dofbot_kin as K  # noqa: E402
import homography_move as HM  # noqa: E402
import multi_view as MV  # noqa: E402
import observe_poses as OP  # noqa: E402
import view_planner as V  # noqa: E402

LOOK = OP.read_first_look()
SAFE_Z = MV.SWEEP_Z                    # 150 mm: 이 높이 위로만 지나면 물체 (비타500 128 mm + 여유) 와 닿지 않는다 (기존 기준)
ANGLES = (70.0, 110.0)                 # 회전 재관측 각 (회전 좌표 실측 범위)
# 2026-12-07 LOOK 자세 ArUco 48 점으로 맞춘 카메라 내부값 (픽셀 잔차 rms 7.7). FK 광축 방향은 실측과 일치 확인됨
CAM_FIT = dict(fx=980.0, fy=1044.0, cx=293.0, cy=263.0)


def ground_hits(pose):
    """화면 네 귀퉁이 · 가운데 광선이 작업대 (z=0) 와 만나는 점 (실측 내부값)"""
    out = []
    for u, v in ((0, 0), (639, 0), (639, 479), (0, 479), (320, 240)):
        ray = pose["d"] + pose["right"] * (u - CAM_FIT["cx"]) / CAM_FIT["fx"] + pose["down"] * (v - CAM_FIT["cy"]) / CAM_FIT["fy"]
        if ray[2] >= -1e-6:
            out.append(None)
            continue
        t = -pose["cam"][2] / ray[2]
        out.append(pose["cam"] + t * ray)
    return out


H = np.load("H.npy")
cam = tuple(float(v) for v in V.chain(K.servo_to_q(LOOK))["cam"])
LOOK_POLY = MV.footprint(H, cam, 90.0)
OBSERVED = [MV.footprint(H, cam, s) for s in (90.0, 110.0, 70.0)]
ENVELOPE_MM = 25.0                     # LOOK 자세에서 팔이 이미 차지한 공간 (물체가 있을 수 없음) 은 '새로 쓸고 지나간 곳' 에서 뺀다
LOOK_PTS = V._arm_points(K.servo_to_q(LOOK)[:4])


def in_envelope(x, y, z):
    return float(np.min(np.linalg.norm(LOOK_PTS - np.array([x, y, z]), axis=1))) <= ENVELOPE_MM


def cam_view(T):
    """회전 자세 T 의 카메라 화면 중심이 작업대 작업 영역 (x 150~280, |y| < 150) 에 닿으면 그 점, 아니면 None"""
    c = ground_hits(V.chain(K.servo_to_q(T)))[-1]
    if c is None or not (150.0 <= c[0] <= 280.0 and abs(c[1]) <= 150.0):
        return None
    return c


def seg_stats(s0, s1):
    """구간 보간: 팔 점 최저 높이, SAFE_Z 아래 점 중 확인 못 한 곳에 있는 점 수, 관절 범위 위반"""
    a, b = np.asarray(s0, float), np.asarray(s1, float)
    zmin, unobs, bad = 1e9, 0, None
    for t in np.linspace(0.0, 1.0, CG.seg_steps(a, b)):
        s = list(a + t * (b - a))
        q = K.servo_to_q(s)
        ok, why = V.check_pose(q[:4], limits=True)
        if not ok and bad is None:
            bad = why
        P = V._arm_points(q[:4])
        far = P[np.hypot(P[:, 0], P[:, 1]) > V.BASE_R + 10.0]   # 베이스 축 근처 (제자리 회전) 는 물체와 닿지 않음
        if len(far):
            zmin = min(zmin, float(far[:, 2].min()))
        for x, y, z in P:
            if z < SAFE_Z and math.hypot(x, y) > V.BASE_R and not any(MV.in_poly(p, x, y) for p in OBSERVED) \
                    and not in_envelope(x, y, z):
                unobs += 1
    return zmin, unobs, bad


def joint_cost(path):
    return sum(max(abs(u - v) for u, v in zip(p, q)) for p, q in zip(path, path[1:]))


def main():
    t0 = time.time()
    res = dict(look=LOOK, safe_z=SAFE_Z, strategies=[], note=u"모든 후보는 실측 전 '후보' - 구동 경로로 활성화하지 않음")
    # ---- A 기준
    for s1 in ANGLES:
        tgt = [s1] + LOOK[1:]
        zmin, unobs, bad = seg_stats(LOOK, tgt)
        res["strategies"].append(dict(kind="A", s1=s1, path=[LOOK, tgt], zmin=round(zmin), unobserved_low_pts=unobs,
                                      limit=bad, cost=round(joint_cost([LOOK, tgt]), 1)))
    # ---- B / C: 이동 자세 T (s1 고정, 서보 2 · 3 · 4 탐색)
    cands = []
    for s2 in np.arange(60.0, 151.0, 5.0):
        for s3 in np.arange(0.0, 121.0, 10.0):
            for s4 in np.arange(0.0, 121.0, 10.0):
                T = [90.0, float(s2), float(s3), float(s4), LOOK[4]]
                q = K.servo_to_q(T)
                ok, _ = V.check_pose(q[:4])
                if not ok:
                    continue
                P = V._arm_points(q[:4])
                far = P[np.hypot(P[:, 0], P[:, 1]) > V.BASE_R + 10.0]
                if len(far) and float(far[:, 2].min()) < SAFE_Z:   # 베이스 축 밖의 팔 점이 모두 SAFE_Z 이상
                    continue
                if all(cam_view([s1] + T[1:]) is not None for s1 in ANGLES):   # C: 높은 자세에서 작업대를 보는 것만
                    cands.append(T)
    cands.sort(key=lambda T: joint_cost([LOOK, T]))
    print(u"베이스 축 밖 팔이 %.0f mm 이상 + 회전 자세 카메라가 작업대를 보는 후보 %d 개 (이동량 적은 40 개만 정밀 계산)"
          % (SAFE_Z, len(cands)))
    cands = cands[:40]
    best = []
    for T in cands:
        zl, ul, bl = seg_stats(LOOK, T)                 # 상승 (s1 = 90 고정)
        rows = []
        for s1 in ANGLES:
            Tr = [s1] + T[1:]
            zr, ur, br = seg_stats(T, Tr)               # 회전 (높이 유지)
            Lr = [s1] + LOOK[1:]
            zd, ud, bd = seg_stats(Tr, Lr)              # 하강 (B)
            pose = V.chain(K.servo_to_q(Tr))
            hits = ground_hits(pose)
            center = hits[-1]
            rows.append(dict(s1=s1, rotate=dict(zmin=round(zr), unobs=ur, limit=br),
                             descend_B=dict(zmin=round(zd), unobs=ud, limit=bd),
                             observe_C=dict(cam=[round(v) for v in pose["cam"]],
                                            center=None if center is None else [round(float(center[0])), round(float(center[1]))],
                                            corners_on_table=sum(1 for h in hits[:4] if h is not None))))
        score = (ul + sum(r["rotate"]["unobs"] for r in rows), joint_cost([LOOK, T]) * 2)
        best.append((score, T, dict(zmin=round(zl), unobs=ul, limit=bl), rows))
    best.sort(key=lambda b: b[0])
    for score, T, lift, rows in best[:8]:
        res["strategies"].append(dict(kind="B/C", T=T, lift=lift, per_angle=rows,
                                      cost_lift_rotate=round(joint_cost([LOOK, T]) * 2 + 40.0, 1)))
    res["elapsed_s"] = round(time.time() - t0, 1)
    out = os.path.join(HERE, "log", "blindspot_search.json")
    with io.open(out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print(u"\n[A] LOOK 모양 그대로 회전")
    for s in res["strategies"]:
        if s["kind"] == "A":
            print(u"  s1 %3.0f: 팔 최저 %4d mm, SAFE_Z 아래 · 확인 못 한 곳 점 %d, 비용 %.0f" % (
                s["s1"], s["zmin"], s["unobserved_low_pts"], s["cost"]))
    print(u"\n[B/C] 상승 -> 회전 (상위 후보)")
    for s in res["strategies"]:
        if s["kind"] != "B/C":
            continue
        print(u"  T %s  상승: 최저 %d mm, 확인 못 한 곳 저고도 점 %d%s" % (
            [round(v) for v in s["T"]], s["lift"]["zmin"], s["lift"]["unobs"], (u", 범위: " + s["lift"]["limit"]) if s["lift"]["limit"] else ""))
        for r in s["per_angle"]:
            print(u"     s1 %3.0f  회전 최저 %d (확인 못 한 곳 %d) | B 하강 최저 %d (확인 못 한 곳 %d) | C 관측 카메라 %s 화면중심 %s, 작업대에 닿는 귀퉁이 %d/4" % (
                r["s1"], r["rotate"]["zmin"], r["rotate"]["unobs"], r["descend_B"]["zmin"], r["descend_B"]["unobs"],
                r["observe_C"]["cam"], r["observe_C"]["center"], r["observe_C"]["corners_on_table"]))
    print(u"\n저장: %s (%.1f s)" % (out, res["elapsed_s"]))


if __name__ == "__main__":
    main()
