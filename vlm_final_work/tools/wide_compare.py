#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""LOOK_WIDE 후보 오프라인 비교 (모터 · 카메라 사용 안 함)

  cd ~/project/vlm && python3 tools/wide_compare.py                       # 기본 후보 3개
  python3 tools/wide_compare.py --cand 90,120,5,5,90 --cand 90,130,5,5,90

[추정] 값은 H.npy 로 맞춘 보정 카메라 모델 (tools/fov_analysis.py) 기준. 실제 영상으로 다시 확인해야 함.
항목
  안전   : 서보 범위(여유 3도) · 작업대 · 베이스 (view_planner.check_pose), 그리퍼가 화면에 보이는지,
           LOOK -> 후보 -> LOOK 직선 경로 (물체 없음 / 비타500 원기둥이 놓여 있을 때)
  시야   : 작업 영역 (x 140~280, y -80~80 mm) 바닥 / 높이 64 mm(비타500 중간) 가 화면에 드는 비율,
           비타500 이 통째로 보이는 위치 수 · 동시에 보이는 최대 개수, 1 px 당 mm
  파지   : '보이는 바닥' 중 팔이 집을 수 있는(IK) 넓이 (cm2)
  판별   : LOOK 과 서보별 최대 차이. 2 x 허용오차 이하이면 두 자세의 허용 범위가 겹침 (모호)
"""
import argparse
import contextlib
import io
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "tools"))
import dofbot_kin as K  # noqa: E402
import view_planner as V  # noqa: E402
import fov_analysis as F  # noqa: E402

LOOK = [90, 120, 0, 0, 90]
DEF = ["90,120,5,5,90", "90,125,5,5,90", "90,130,5,5,90"]
RECT = np.array([(x, y) for x in np.arange(140, 281, 10.0) for y in np.arange(-80, 81, 10.0)])
VITA = (24.0, 128.0)
VITA_SPOTS = [(172.0, 2.0), (200.0, 0.0), (230.0, 40.0), (230.0, -40.0)]     # 경로 검사용 비타500 위치 예


def setup():
    Hm = np.load(os.path.join(HERE, "H.npy"))
    q0 = K.servo_to_q(LOOK)
    c0 = V.chain(q0[:4])
    with contextlib.redirect_stdout(io.StringIO()):
        fits = F.fit_camera(Hm, c0["cam"], c0["pitch"])
    fit = F.fit_to_dict(fits["free"][0])
    V.HFOV, V.VFOV = 2 * math.degrees(math.atan(320.0 / fit["f"])), 2 * math.degrees(math.atan(240.0 / fit["f"]))
    PF, _, _, _ = F.make_fitted_pose(fit)
    return PF


def cover(pose, z):
    n = 0
    for x, y in RECT:
        uv = V.project((x, y, z), pose)
        n += uv is not None and 5 <= uv[0] <= 634 and 5 <= uv[1] <= 474
    return n / float(len(RECT))


def metrics(s, PF, reach, tol):
    q = K.servo_to_q(s)
    ok, why = V.check_pose(q[:4])
    pose = PF(q[:4])
    c = V.chain(q[:4])
    grip = F.gripper_in_view(pose, q[:4])
    p_go = V.path_safe(LOOK, s)
    p_back = V.path_safe(s, LOOK)
    vita_paths = [(spot, V.path_safe(LOOK, s, (spot[0], spot[1], 0.0), VITA)[0]) for spot in VITA_SPOTS]
    clear = [round(V.obj_clearance(q[:4], (sx, sy, 0.0), VITA), 0) for sx, sy in VITA_SPOTS]
    vis = F.vis_model(pose, *VITA) & reach
    pts, chosen = F.GRID[vis], []
    for p in pts[np.lexsort((pts[:, 1], pts[:, 0]))]:
        if all(np.linalg.norm(p - c2) >= 70 for c2 in chosen):
            chosen.append(p)
    floor = np.zeros(len(F.GRID), bool)
    for i, (x, y) in enumerate(F.GRID):
        uv = V.project((x, y, 0.0), pose)
        floor[i] = uv is not None and 5 <= uv[0] <= 634 and 5 <= uv[1] <= 474
    diff = max(abs(a - b) for a, b in zip(s, LOOK))
    return dict(s=s, ok=ok, why=why, grip=grip, go=p_go, back=p_back, vita_paths=vita_paths, clear=clear,
                cam=pose["cam"], pitch=pose["pitch"], tcp=c["tcp"], floor=cover(pose, 0.0), mid=cover(pose, 64.0),
                vita_n=int(vis.sum()), vita_max=len(chosen), gsd=F.gsd(pose) or 0.0,
                pick_cm2=float((floor & reach).sum()) * 0.25, diff=diff, overlap=diff <= 2 * tol)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cand", action="append", default=None)
    ap.add_argument("--tol", type=float, default=3.0)
    a = ap.parse_args()
    PF = setup()
    reach = F.reachable_mask()
    rows = [metrics(LOOK, PF, reach, a.tol)] + [metrics([float(v) for v in c.split(",")], PF, reach, a.tol)
                                                for c in (a.cand or DEF)]
    print("[추정] 보정 카메라 모델 기준 (H.npy 로 맞춤, LOOK 에서만 실측과 비교됨). 실제 영상으로 다시 확인할 것\n")
    hdr = "%-20s %-6s %-8s %-10s %-10s %-22s %-9s %-9s %-8s %-8s %-7s %-8s %-6s" % (
        "자세", "자세OK", "그리퍼", "LOOK->후보", "후보->LOOK", "경로(비타500 있을 때)", "바닥보임", "높이64", "비타위치", "비타최대", "mm/px", "파지cm2", "LOOK차")
    print(hdr)
    for i, r in enumerate(rows):
        vp = "".join("O" if ok else "X" for _, ok in r["vita_paths"])
        print("%-20s %-6s %-8s %-10s %-10s %-22s %8.0f%% %7.0f%% %8d %8d %7.2f %8.0f %5.0f%s" % (
            ("LOOK " if i == 0 else "후보%d " % i) + str([int(v) for v in r["s"]]).replace(" ", ""),
            "O" if r["ok"] else "X " + r["why"], "보임!" if r["grip"] else "안 보임",
            "O" if r["go"][0] else "X " + r["go"][1], "O" if r["back"][0] else "X " + r["back"][1],
            vp + " (여유 %s mm)" % "/".join("%d" % c for c in r["clear"]),
            100 * r["floor"], 100 * r["mid"], r["vita_n"], r["vita_max"], r["gsd"], r["pick_cm2"], r["diff"],
            "" if i == 0 else (" 겹침!" if r["overlap"] else " 구분됨")))
    print("\n렌즈 위치 · 광축 · 그리퍼 끝 [추정]")
    for i, r in enumerate(rows):
        print("  %-7s 렌즈 (%.0f, %.0f, %.0f) mm, 광축 수직에서 %.0f도, 그리퍼 끝 (%.0f, %.0f, %.0f) mm" % (
            "LOOK" if i == 0 else "후보%d" % i, r["cam"][0], r["cam"][1], r["cam"][2], 180 - r["pitch"],
            r["tcp"][0], r["tcp"][1], r["tcp"][2]))
    print("\n경로(비타500 있을 때): 비타500 원기둥(반지름 24, 높이 128 mm) 이 %s 에 있을 때 LOOK->후보 직선 경로 (O 안전 / X 위험)"
          % ", ".join("(%.0f,%.0f)" % p for p in VITA_SPOTS))
    print("판별: 서보별 최대 차이가 2 x 허용오차(%.0f도) 이하면 두 자세의 허용 범위가 겹침 -> observe_poses 가 '모호' 로 저장 거부" % (2 * a.tol))


if __name__ == "__main__":
    main()
