#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""물체별 파지 · 분류 가능 영역 지도 (모터 · 카메라 없음). 운영 실행기 (legacy) 와 같은 판정:
  plan_motion -> simulate (seq_pick + seq_place, 들고 멈춤이면 go_look) -> check_prims (집기 하강 · 상승 구간만 TIP_Z_MIN - 여유,
  나머지 V.Z_MIN) . path_ok 는 쓰지 않음 (legacy 실행기도 안 씀). 정수 서보 명령으로도 같은 check_prims.
TCP 보정은 끔 (VLM_TCP_CORR=0) = 기존 기준. --ext: 기존 경로 거부 위치만 확장 대체 경로 (실행기와 같은 RE.legacy_precheck + 정수 명령 점검).
OK_INTWARN = 기존 점검 (소수 명령) 통과, 실제 정수 명령으로는 check_prims 경고 (기존 동작, 차단 안 함). 상자는 왼쪽 · 오른쪽 · L2 규칙 상자를 각각 계산 (물체 위치로 정하지 않음).
실패는 처음 거부된 자세와 이유로 분류:
  GRASP_IK / GRASP_WS   집는 자세: IK 해 없음 / IK 는 있으나 WORKSPACE 밖
  APPROACH / LIFT / CARRY / PLACE / RETURN  (_IK 또는 _WS)  접근 (이동 높이) · 들기 높이 · 상자로 가는 경유점 · 상자 위 내려놓기 · 복귀
  CHECK                 모든 자세 IK 통과, check_prims (서보 범위 여유 · 구간 작업대 높이) 거부
  python3 tools/reach_map.py [--ws-x 330] [--labels cube "Vita 500"] [--out log/reach_map]
"""
from __future__ import print_function

import argparse
import contextlib
import io
import json
import math
import multiprocessing
import os
import sys
from types import SimpleNamespace

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
os.chdir(HERE)
os.environ["VLM_TCP_CORR"] = "0"                                 # 기존 기준 (보정 없음)
import dofbot_kin as K  # noqa: E402
import homography_move as HM  # noqa: E402
import robot_executor as RE  # noqa: E402
import run_command as RC  # noqa: E402

LABELS = ("cube", "Vita 500", "paper cup", "table tennis ball", "battery", "eraser")
STEP = 10
XS = list(range(60, 341, STEP))
YS = list(range(-260, 261, STEP))
ARM = None
CALLS = []
_ORIG_TIP = HM.tip_servo


def arm_model(ws):
    import dofbot_arm as A                                         # 상수만 (명령 안 보냄)
    return SimpleNamespace(LOOK=list(A.LOOK), MARGIN=A.MARGIN, GRIP_OPEN=A.GRIP_OPEN, GRIP_CLOSE=A.GRIP_CLOSE,
                           WORKSPACE=ws)


def why_tip(arm, x, y, z, pref, pmin):
    """tip_servo 실패 이유: WS (작업 영역 밖, IK 는 있음) / IK"""
    inside = all(arm.WORKSPACE[k][0] <= v <= arm.WORKSPACE[k][1] for k, v in zip("xyz", (x, y, z)))
    if inside:
        return "IK"
    for pt in range(180, int(pmin) - 1, -5):
        for e in (+1, -1):
            q = K.ik(x, y, z, pt, e)
            if q is not None and K.in_limits(q, arm.MARGIN):
                return "WS"
    return "IK"


def traced_tip(arm, x, y, z, pref=180, pmin=90):
    s = _ORIG_TIP(arm, x, y, z, pref, pmin)
    CALLS.append((x, y, z, pref, pmin, s is not None))
    return s


def stage_of(k, call, n_pick_ok):
    """실패한 tip_servo 호출이 어느 단계인지 (seq_pick: zt, zl, tz, zl, zt / seq_place: 경유점 zt..., 내려놓기, zt)"""
    x, y, z = call[:3]
    if n_pick_ok < 5:
        return ("APPROACH", "LIFT", "GRASP", "LIFT", "CARRY")[n_pick_ok]
    if abs(z - k["zt"]) < 1e-6:
        return "CARRY"
    return "PLACE"


def classify(label, x, y, box):
    """box: 상자 이름 (left / right) 또는 None (들고 멈춤). 반환 (분류, 상세). 판정은 운영 실행기와 같은 RE.legacy_precheck"""
    arm = ARM
    p = HM.params_for(label, RC.hm_args(False, False, .5))
    row = (None, label, p, float(x), float(y), {})
    place = tuple(arm.boxes[box]) if box else None
    with contextlib.redirect_stdout(io.StringIO()):
        k, err = RE.plan_motion(arm, row, [row], place)
    if k is None:                                                  # 집는 자세 (grasp_tip) 자체가 없음: find_pitch 는 WORKSPACE 를 안 봄 -> IK
        return "GRASP_IK", None
    del CALLS[:]
    with contextlib.redirect_stdout(io.StringIO()):
        prims, why = RE.legacy_precheck(arm, k, list(arm.LOOK), place)
    if prims is None:
        bad = [c for c in CALLS if not c[5]]
        if bad:                                                    # 처음 거부된 자세: 단계 + 이유 (WORKSPACE / IK)
            c = bad[0]
            n_ok = sum(1 for cc in CALLS[:CALLS.index(c)] if cc[5])
            st = stage_of(k, c, n_ok)
            res = ("%s_%s" % (st, why_tip(arm, *c[:5])), [round(c[0]), round(c[1]), round(c[2])])
        else:
            res = ("CHECK", why)
        if EXT is not None:                                        # 운영 실행기와 같은 확장 대체 경로
            with contextlib.redirect_stdout(io.StringIO()):
                k1, _ = RE.plan_motion(RE.ArmProxy(arm, False, start=list(arm.LOOK), workspace=EXT), row, [row], place, tcp=False)
                p1, w1 = RE.legacy_precheck(arm, k1, list(arm.LOOK), place, ws=EXT, int_check=True) if k1 is not None else (None, "")
            if p1 is not None:
                return "EXT_OK", res[0]
        return res
    ints = [(kd, [int(round(t)) for t in v] if kd == "move" else v) for kd, v in prims]
    good, w2 = RE.check_prims(arm.LOOK, ints)
    return ("OK" if good else "OK_INTWARN"), (None if good else w2)


EXT = None


def init(ws, ext=None):
    global ARM, EXT
    ARM = arm_model(ws)
    EXT = ext
    ARM.boxes = {"left": tuple(HM.BOX_LEFT), "right": tuple(HM.BOX_RIGHT)}
    HM.tip_servo = traced_tip


def work(args):
    label, x, y = args
    out = {}
    for box in ("left", "right", None):
        out[box or "hold"] = classify(label, x, y, box)
    return label, x, y, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ws-x", type=float, nargs=2, default=None)
    ap.add_argument("--labels", nargs="+", default=list(LABELS))
    ap.add_argument("--ext", action="store_true", help="reach_ext.json 확장 대체 경로 포함 (설정 enabled 와 무관하게 계산)")
    ap.add_argument("--out", default="log/reach_map")
    a = ap.parse_args()
    import dofbot_arm as A
    ws = dict(A.WORKSPACE)
    if a.ws_x:
        ws["x"] = tuple(a.ws_x)
    jobs = [(L, x, y) for L in a.labels for x in XS for y in YS if math.hypot(x, y) >= 60]
    ext = None
    if a.ext:
        import reach_ext
        w = reach_ext.load_cfg().get("workspace")
        ext = dict((kk, tuple(w[kk])) for kk in ("x", "y", "z"))
    pool = multiprocessing.Pool(4, initializer=init, initargs=(ws, ext))
    res = pool.map(work, jobs, chunksize=40)
    pool.close()
    cell = STEP * STEP / 100.0
    grid = {}
    for L, x, y, o in res:
        grid.setdefault(L, {})["%d,%d" % (x, y)] = o
    summary = {}
    for L in a.labels:
        g = grid[L]
        s = {}
        for mode in ("left", "right", "hold", "L2"):
            c = {}
            for key, o in g.items():
                if mode == "L2":
                    b = RE.l2_box(L)
                    v = o[b][0] if b else "-"
                else:
                    v = o[mode][0]
                c[v] = c.get(v, 0) + 1
            s[mode] = dict((k, round(n * cell, 1)) for k, n in sorted(c.items()))
        summary[L] = s
        ok = lambda m: s[m].get("OK", 0) + s[m].get("OK_INTWARN", 0)
        print(u"%-18s 기존 OK: 들고 멈춤 %4.0f cm² | 왼쪽 상자 %4.0f | 오른쪽 상자 %4.0f | L2 (%s) %4.0f   (정수 명령 경고 포함)" % (
            L, ok("hold"), ok("left"), ok("right"), RE.l2_box(L), ok("L2")))
        if a.ext:
            print(u"     + 확장 경로 추가: 들고 멈춤 %4.0f | 왼쪽 %4.0f | 오른쪽 %4.0f | L2 %4.0f cm²" % (
                s["hold"].get("EXT_OK", 0), s["left"].get("EXT_OK", 0), s["right"].get("EXT_OK", 0), s["L2"].get("EXT_OK", 0)))
        bad = {}
        for mode in ("left", "right"):
            for k2, v in s[mode].items():
                if k2 != "OK":
                    bad[k2] = bad.get(k2, 0) + v / 2.0
        print(u"     거부 원인 (좌·우 평균 cm²): " + u", ".join(u"%s %.0f" % kv for kv in sorted(bad.items(), key=lambda t: -t[1])))
    with io.open(a.out + ".json", "w", encoding="utf-8") as f:
        json.dump(dict(workspace=ws, step=STEP, xs=[XS[0], XS[-1]], ys=[YS[0], YS[-1]], summary=summary, grid=grid), f, ensure_ascii=False)
    print(u"저장: %s.json" % a.out)


if __name__ == "__main__":
    main()
