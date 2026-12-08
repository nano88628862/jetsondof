# -*- coding: utf-8 -*-
"""회전 시점 전용 호모그래피 (rot_homography.json) 시험 — 모터 · 카메라 없음, 2026-12-06 ArUco 기록 사용
  cd ~/project/vlm_final_work && python3 tests/test_rot_h.py"""
import io
import json
import math
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
os.chdir(HERE)
import numpy as np  # noqa: E402
import calib_board as B  # noqa: E402
import dofbot_kin as K  # noqa: E402
import homography_move as HM  # noqa: E402
import multi_view as MV  # noqa: E402
import view_planner as V  # noqa: E402
from calib_homography import pix2base  # noqa: E402

FAILS = []


def check(name, cond, info=""):
    print(("PASS " if cond else "FAIL ") + name + ("" if cond else "  " + str(info)[:300]))
    if not cond:
        FAILS.append(name)


cfg = json.load(io.open("rot_homography.json", encoding="utf-8"))


def to_h0(w, run):                                          # 보정판 좌표 -> H.npy 좌표계 (정답, 기록마다 보정판 위치가 다름)
    bt = cfg["board_to_h0"][os.path.basename(os.path.normpath(run))]
    a = math.radians(bt["angle_deg"])
    return (math.cos(a) * w[0] - math.sin(a) * w[1] + bt["tx"], math.sin(a) * w[0] + math.cos(a) * w[1] + bt["ty"])


c = dict(H=np.load("H.npy"), cam=tuple(float(v) for v in V.chain(K.servo_to_q([90.0, 120.0, 0.0, 0.0, 90.0]))["cam"]))
check("1 전용 H 는 70 · 110 만", sorted(MV.ROT_H) == [70.0, 110.0], sorted(MV.ROT_H))
check("2 다른 각도 (79) 는 기존 방식", MV.view_geom(c, 79)[2] == MV.rot_of(79))
files = {70: "01_s1_70.json", 110: "02_s1_110.json"}
for s1 in (70, 110):
    new, old = [], []
    for run in cfg["runs"]:
        m = json.load(io.open(os.path.join(os.path.expanduser(run), files[s1]), encoding="utf-8"))["markers"]
        for mid, cs in m.items():
            for p, w in zip(cs, B.CORNERS[int(mid)]):
                t = to_h0(w, run)
                Hv, camv, rotv = MV.view_geom(c, s1)
                x, y = pix2base(Hv, p[0], p[1], 0.0, camv)
                xr, yr = x * math.cos(math.radians(rotv)) - y * math.sin(math.radians(rotv)), x * math.sin(math.radians(rotv)) + y * math.cos(math.radians(rotv))
                new.append(math.hypot(xr - t[0], yr - t[1]))
                x0, y0 = pix2base(c["H"], p[0], p[1])
                r0 = math.radians(MV.rot_of(s1))
                old.append(math.hypot(x0 * math.cos(r0) - y0 * math.sin(r0) - t[0], x0 * math.sin(r0) + y0 * math.cos(r0) - t[1]))
    check("3 s1=%d 마커 좌표: 새 방식 평균 %.1f mm (기존 %.1f mm) - 좋아짐 · 평균 2 mm 이하" % (s1, np.mean(new), np.mean(old)),
          np.mean(new) < np.mean(old) and np.mean(new) <= 2.0, (np.mean(new), np.mean(old)))
# 높이 보정: 같은 픽셀 · 높이 64 mm 점이 기존 방식과 크게 어긋나지 않음 (렌즈 회전이 맞는지)
for s1 in (70, 110):
    Hv, camv, rotv = MV.view_geom(c, s1)
    d = []
    for u, v in ((320, 240), (150, 300), (500, 150)):
        xn, yn = pix2base(Hv, u, v, 64.0, camv)
        x0, y0 = pix2base(c["H"], u, v, 64.0, c["cam"])
        r0 = math.radians(MV.rot_of(s1))
        d.append(math.hypot(xn - (x0 * math.cos(r0) - y0 * math.sin(r0)), yn - (x0 * math.sin(r0) + y0 * math.cos(r0))))
    check("4 s1=%d 높이 64 mm 점: 새 · 기존 차이 최대 %.1f mm (렌즈 위치 회전 일관, 15 mm 이하)" % (s1, max(d)), max(d) <= 15.0, d)
r = subprocess.run([sys.executable, "-c", "import multi_view as MV; print(len(MV.ROT_H))"], cwd=HERE,
                   env=dict(os.environ, VLM_ROT_H="0"), stdout=subprocess.PIPE, stderr=subprocess.PIPE)
check("5 VLM_ROT_H=0 이면 기존 방식 (끄기)", r.stdout.decode().strip().endswith("0"), r.stdout + r.stderr)
src = io.open("multi_view.py", encoding="utf-8").read()
check("6 회전 시점 촬영 좌표 계산이 view_geom 사용", "Hv, camv, rotv = view_geom(c, s1)" in src)

print("\n%s (실패 %d)" % ("통과" if not FAILS else "실패", len(FAILS)))
sys.exit(1 if FAILS else 0)
