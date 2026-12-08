#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""대표 좌표 사전 점검 (모터 없음): 운영 실행기와 같은 RE.legacy_precheck (기존 -> 거부 시 확장), 정수 서보 명령 점검 · 장애물 없는 충돌 검사
  python3 tools/reach_points.py                       # 기본 대표 좌표
  python3 tools/reach_points.py cube 300 0            # 한 위치"""
from __future__ import print_function
import contextlib, io, os, sys
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE); os.chdir(HERE)
os.environ["VLM_TCP_CORR"] = "0"
import collision_guard as CG, dofbot_arm as A, homography_move as HM, reach_ext as RXT, robot_executor as RE, run_command as RC

EXT = dict((k, tuple(v)) for k, v in RXT.load_cfg()["workspace"].items())
LOOK = list(A.LOOK)
BOXES = {"left": tuple(HM.BOX_LEFT), "right": tuple(HM.BOX_RIGHT)}
POINTS = [("기존", 200, 0), ("기존", 250, 82.5), ("기존", 240, -60), ("기존", 275, 0), ("기존", 160, 100),
          ("확장", 290, 0), ("확장", 300, 0), ("확장", 290, 60), ("확장", 285, -70), ("확장", 140, 255), ("확장", 140, -255)]


def one(label, x, y, box):
    p = HM.params_for(label, RC.hm_args(False, False, .5))
    row = (None, label, p, float(x), float(y), {})
    place = BOXES[box]
    with contextlib.redirect_stdout(io.StringIO()):
        k, err = RE.plan_motion(A, row, [row], place, tcp=False)
        if k is None:
            return u"불가 (집는 자세 IK 없음)"
        pr, why = RE.legacy_precheck(A, k, LOOK, place)
        mode = u"기존"
        if pr is None:
            k1, _ = RE.plan_motion(RE.ArmProxy(A, False, start=LOOK, workspace=EXT), row, [row], place, tcp=False)
            pr, why1 = RE.legacy_precheck(A, k1, LOOK, place, ws=EXT, int_check=True) if k1 else (None, "")
            if pr is None:
                return u"불가 (기존: %s / 확장: %s)" % (why[:40], why1[:40])
            k, mode = k1, u"확장"
    ints = [(kd, [int(round(t)) for t in v] if kd == "move" else v) for kd, v in pr]
    ok_i, wi = RE.check_prims(LOOK, ints)
    ok_c, wc, _ = CG.check_collision(LOOK, ints, [])
    want = k["tz"] + max(p["lift"], HM.TRAVEL_CLEAR_MIN + HM.TRAVEL_MARGIN)
    g = ints[3][1] if len(ints) > 3 else None
    return u"%s 경로 | TCP (%.0f, %.0f, %.0f) 기울기 %d° | 이동 높이 %.0f%s | 정수 명령 %s | 충돌 검사 %s | 쥐기 서보 %s" % (
        mode, k["tx"], k["ty"], k["tz"], 180 - k["pref"], k["zt"], u"" if k["zt"] >= want else u" (목표 %.0f, 팔 한계)" % want,
        u"통과" if ok_i else u"경고: " + wi, u"통과" if ok_c else u"거부: " + wc, g)


if len(sys.argv) == 4:
    L, x, y = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
    for b in ("left", "right"):
        print(u"%s (%.0f, %.0f) -> %s: %s" % (L, x, y, b, one(L, x, y, b)))
    sys.exit(0)
print(u"확장 상자 (손가락 끝): %s   기존 WORKSPACE: %s" % (EXT, A.WORKSPACE))
for L in ("cube", "Vita 500", "paper cup", "table tennis ball"):
    for kind, x, y in POINTS:
        box = RE.l2_box(L) or "left"
        print(u"%-17s %s (%3.0f, %6.1f) -> %-5s %s" % (L, kind, x, y, box, one(L, x, y, box)))
