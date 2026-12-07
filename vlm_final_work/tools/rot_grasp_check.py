#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""회전 관측 좌표의 실제 파지 정확도 검증 (그리퍼 접근 시험) -> 통과해야 웹 '회전 좌표 파지 시험' 이 열린다

  cd ~/project/vlm        (웹 서버를 먼저 끌 것: 카메라 · 모터는 한 프로그램만)
  python3 tools/rot_grasp_check.py approach --s1 70 --truth 218,-82          # 모터: 아래 절차 1 회
  python3 tools/rot_grasp_check.py approach --s1 110 --truth 217,82
  python3 tools/rot_grasp_check.py approach --s1 90                           # (참고) LOOK 기준선
  python3 tools/rot_grasp_check.py summary                                    # 모터 없음: 판정만 출력
  python3 tools/rot_grasp_check.py summary --write                            # 기준을 모두 통과한 자세만 기록
  python3 tools/rot_grasp_check.py revoke                                     # 기록 무효화 (파일 이름만 바꿈)

approach 절차 (물체는 탁구공 1 개, 그 자세에서 잘리지 않게. 다른 물체는 치울 것)
  1. 카메라 · 팔 확인: 다른 프로그램이 카메라를 쓰면 중단, 팔이 LOOK (3 도) 이 아니거나 서보 읽기 실패면 중단
  2. LOOK 촬영 -> (회전 경로 검사 + 사각지대 확인 질문) -> 회전 자세로 -> 두 번 관측 (각 2 프레임)
     robot_executor.locate_rot 과 같은 기준: 못 찾음 · 같은 종류 둘 · 잘림 · 불안정 · 클래스 모호 -> 중단
  3. LOOK 복귀 (회전 경로 검사) -> 그리퍼 끝을 '공 꼭대기 + --z mm' 위로 (IK · 서보 범위 · 작업대 · 베이스 · 물체 경로 사전 점검)
  4. 멈춘 동안 위에서 내려다보고 손가락 끝 가운데가 공 중심에서 얼마나 벗어났는지 자로 재서 입력 (dx,dy mm: +x 앞, +y 왼쪽)
  5. LOOK 복귀. 기록: log/rot_grasp_check/trials.jsonl (좌표 · --truth 실측 좌표 오차 · 그리퍼 어긋남 · LOOK 과 차이)

통과 기준 (자세 · 클래스마다): 시험 3 회 이상, 서로 30 mm 이상 떨어진 위치 2 곳 이상,
  모든 시험에서 그리퍼 어긋남 <= 8 mm, --truth 를 준 시험은 좌표 오차 <= 8 mm, LOOK 에서도 보였으면 두 좌표 차 <= 6 mm
"""
from __future__ import print_function

import argparse
import io
import json
import math
import os
import sys
import threading
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "tools"))
os.chdir(HERE)
import homography_move as HM  # noqa: E402
import multi_view as MV  # noqa: E402
import robot_executor as RX  # noqa: E402
import run_command as RC  # noqa: E402

LOG_DIR = os.path.join(HERE, "log", "rot_grasp_check")
TRIALS = os.path.join(LOG_DIR, "trials.jsonl")
CRIT = dict(min_trials=3, min_positions=2, position_sep_mm=30.0, max_gripper_err_mm=8.0, max_coord_err_mm=8.0,
            max_cross_view_mm=6.0)


def ask(prompt, yes=False):
    if yes:
        return "yes"
    try:
        return input(prompt).strip()
    except EOFError:
        return ""


def cmd_approach(a):
    import rot_verify as RV
    RV.stop_if_camera_busy()
    import dofbot_arm as arm
    import vision as Vi
    s = RV.read_servo(arm)
    if s is None:
        sys.exit("[중지] 서보 자세 읽기 실패 -> 움직이지 않음")
    if max(abs(x - y) for x, y in zip(s, arm.LOOK)) > MV.POSE_TOL:
        sys.exit("[중지] 팔이 LOOK %s 이 아님 (현재 %s). 먼저: python3 tools/pose_move.py look --go" % (arm.LOOK, s))
    if float(a.s1) not in MV.VIEWS:
        sys.exit("--s1 은 110 / 90 / 70 만")
    truth = tuple(float(v) for v in a.truth.split(",")) if a.truth else None
    hm = RC.hm_args(False, True, 0.5)
    RC.setup_roi(True, arm.LOOK)
    det, classes = HM.make_det(hm)
    cap = Vi.open_camera(0)
    ctx = dict(arm=arm, cap=cap, det=det, classes=classes, H=HM.load_h("H.npy"), cam=HM.look_cam(arm), a=hm,
               boxes={"left": tuple(HM.BOX_LEFT), "right": tuple(HM.BOX_RIGHT)})
    s1 = float(a.s1)
    look_poly = MV.footprint(ctx["H"], ctx["cam"], MV.LOOK_S1)
    side_poly = MV.footprint(ctx["H"], ctx["cam"], s1)
    rec = dict(t=time.strftime("%Y-%m-%d %H:%M:%S"), s1=s1, view=MV.view_name(s1), cls=a.cls, truth=truth, z_above=a.z)
    back = True                                   # Ctrl+C 면 False: 그 자리에서 멈춤 (자동 복귀 안 함)
    try:
        if ask("작업대에 '%s' 하나만 있고, 로봇 앞 15 cm 안 · 팔 주변에 손과 키 큰 물체가 없나요? (yes 입력) " % a.cls,
               a.yes).lower() != "yes":
            sys.exit("취소")
        sc = MV.Scanner(ctx, True, threading.Event(), lambda t, **k: None, sweep_ok=True)
        vl = sc.capture(MV.LOOK_S1)                                    # LOOK 장면 (다른 물체 · LOOK 좌표 비교)
        known = [dict(x=d["x"], y=d["y"], h=d["h"], name=d["name"]) for d in vl["dets"]]
        look_t = [d for d in vl["dets"] if d["base"] == a.cls and not d["edge"]]
        if s1 != MV.LOOK_S1:
            sc.goto(s1, known, [look_poly])
        v1 = sc.capture(s1)
        v2 = sc.capture(s1)
        c = [d for d in v1["dets"] if d["base"] == a.cls]
        if not c:
            raise RX.ExecAbort(u"%s 에서 %s 를 못 찾음" % (MV.view_name(s1), a.cls))
        hint = max(c, key=lambda d: d["conf"])
        ex = RX.Executor(ctx, False)
        d = ex.locate_rot(dict(x=hint["x"], y=hint["y"]), a.cls, v1, v2)      # 웹 실행기와 같은 판정
        rec.update(coord=[round(d["x"], 1), round(d["y"], 1)], conf=d["conf"], box=d["box"])
        known += [dict(x=q["x"], y=q["y"], h=q["h"], name=q["name"]) for q in v2["dets"]]
        if look_t and s1 != MV.LOOK_S1:
            lt = min(look_t, key=lambda q: math.hypot(q["x"] - d["x"], q["y"] - d["y"]))
            rec["look_coord"] = [round(lt["x"], 1), round(lt["y"], 1)]
            rec["cross_view_mm"] = round(math.hypot(lt["x"] - d["x"], lt["y"] - d["y"]), 1)
        if truth:
            rec["coord_err_mm"] = round(math.hypot(d["x"] - truth[0], d["y"] - truth[1]), 1)
        print("%s 재검출 좌표 (%.1f, %.1f)%s%s" % (MV.view_name(s1), d["x"], d["y"],
              ("  실측 대비 %.1f mm" % rec["coord_err_mm"]) if truth else "",
              ("  LOOK 좌표와 %.1f mm" % rec["cross_view_mm"]) if "cross_view_mm" in rec else ""))
        if s1 != MV.LOOK_S1:
            sc.goto(MV.LOOK_S1, known, [look_poly, side_poly])
        # 그리퍼 접근: 공 꼭대기 + z 위로 (내려가 쥐지 않음)
        p = HM.params_for(a.cls, hm)
        z_tip = float(p["h"]) + a.z
        cur = RV.read_servo(arm)
        if cur is None:
            raise RX.ExecAbort(u"서보 읽기 실패")
        tgt = HM.tip_servo(arm, d["x"], d["y"], z_tip, 180, HM.TRAVEL_PITCH_MIN)
        if tgt is None:
            raise RX.ExecAbort(u"접근 자세 IK 없음 (%.0f, %.0f, %.0f)" % (d["x"], d["y"], z_tip))
        tgt = [float(v) for v in tgt[:5]]
        ok, why = RX.check_prims(cur, [("move", tgt), ("move", list(arm.LOOK))])
        if not ok:
            raise RX.ExecAbort(u"접근 경로 사전 점검 실패: " + why)
        others = [k for k in known if math.hypot(k["x"] - d["x"], k["y"] - d["y"]) > RX.DONE_MM]
        ok, why, _ = MV.sweep_check(cur, tgt, others, [look_poly, side_poly])
        if not ok:
            raise RX.ExecAbort(u"접근 경로가 다른 물체와 가까움: " + why)
        print("그리퍼 끝 -> (%.1f, %.1f, %.0f) mm (공 꼭대기 %.0f mm 위), 서보 %s" % (d["x"], d["y"], z_tip, a.z,
                                                                          [round(v) for v in tgt]))
        arm.move_pose(tgt)
        time.sleep(1.0)
        rec["hover"] = [round(d["x"], 1), round(d["y"], 1), z_tip]
        m = ask("위에서 보고 손가락 끝 가운데가 공 중심에서 벗어난 거리 'dx,dy' mm (+x 앞, +y 왼쪽), 모르면 Enter: ")
        if m:
            try:
                dx, dy = [float(v) for v in m.replace(" ", "").split(",")]
                rec["gripper_offset"] = [dx, dy]
                rec["gripper_err_mm"] = round(math.hypot(dx, dy), 1)
            except ValueError:
                print("형식이 달라 기록하지 않음 (예: 3,-2)")
    except RX.ExecAbort as e:
        rec["error"] = str(e)
        print("[중단]", e)
    except MV.ScanAbort as e:
        rec["error"] = str(e)
        print("[중단]", e)
    except KeyboardInterrupt:
        back = False
        rec["error"] = "Ctrl+C"
        print(u"[중단] Ctrl+C - 지금 자세에서 멈춤. LOOK 으로: python3 tools/pose_move.py look --go")
    finally:
        cap.release()
        det.close()
        s = RV.read_servo(arm) if back else None
        if s is not None and max(abs(x - y) for x, y in zip(s[1:], arm.LOOK[1:])) <= MV.POSE_TOL and abs(s[0] - arm.LOOK[0]) > 1:
            print("LOOK 복귀 (베이스만 회전)")                       # 회전 자세에 남은 경우: 서보 1 만 되돌림
            arm.move_pose(arm.LOOK)
        elif s is not None and max(abs(x - y) for x, y in zip(s, arm.LOOK)) > 1:
            print("LOOK 복귀 (접근 자세에서)")
            arm.move_pose(arm.LOOK)
    if not os.path.isdir(LOG_DIR):
        os.makedirs(LOG_DIR)
    with io.open(TRIALS, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + u"\n")
    print("기록:", TRIALS)
    print(json.dumps(rec, ensure_ascii=False))


def judge(trials):
    """자세 · 클래스별 판정 -> {(s1, cls): dict}"""
    out = {}
    for r in trials:
        out.setdefault((r["s1"], r["cls"]), []).append(r)
    res = {}
    for key, rs in sorted(out.items()):
        good = [r for r in rs if not r.get("error") and "coord" in r]
        why = []
        if len(good) < CRIT["min_trials"]:
            why.append(u"시험 %d회 (< %d)" % (len(good), CRIT["min_trials"]))
        pos = []
        for r in good:
            if all(math.hypot(r["coord"][0] - q[0], r["coord"][1] - q[1]) >= CRIT["position_sep_mm"] for q in pos):
                pos.append(r["coord"])
        if len(pos) < CRIT["min_positions"]:
            why.append(u"서로 다른 위치 %d곳 (< %d)" % (len(pos), CRIT["min_positions"]))
        g = [r["gripper_err_mm"] for r in good if "gripper_err_mm" in r]
        if len(g) < len(good):
            why.append(u"그리퍼 어긋남 미기록 %d회" % (len(good) - len(g)))
        if g and max(g) > CRIT["max_gripper_err_mm"]:
            why.append(u"그리퍼 어긋남 최대 %.1f mm (> %.0f)" % (max(g), CRIT["max_gripper_err_mm"]))
        ce = [r["coord_err_mm"] for r in good if "coord_err_mm" in r]
        if ce and max(ce) > CRIT["max_coord_err_mm"]:
            why.append(u"좌표 오차 최대 %.1f mm (> %.0f)" % (max(ce), CRIT["max_coord_err_mm"]))
        cv = [r["cross_view_mm"] for r in good if "cross_view_mm" in r]
        if cv and max(cv) > CRIT["max_cross_view_mm"]:
            why.append(u"LOOK 과 좌표 차 최대 %.1f mm (> %.0f)" % (max(cv), CRIT["max_cross_view_mm"]))
        res[key] = dict(passed=not why, reason="; ".join(why), n=len(good), n_err=len(rs) - len(good), positions=len(pos),
                        max_gripper_err=max(g) if g else None, max_coord_err=max(ce) if ce else None,
                        max_cross_view=max(cv) if cv else None)
    return res


def cmd_summary(a):
    trials = []
    if os.path.exists(TRIALS):
        with io.open(TRIALS, encoding="utf-8") as f:
            trials = [json.loads(l) for l in f if l.strip()]
    if not trials:
        sys.exit("시험 기록 없음: %s" % TRIALS)
    res = judge(trials)
    print("기준:", json.dumps(CRIT, ensure_ascii=False))
    for (s1, cls), r in res.items():
        print("  %-10s %-18s %s  시험 %d (중단 %d), 위치 %d곳, 그리퍼 최대 %s, 좌표 최대 %s, LOOK 차 최대 %s  %s" % (
            MV.view_name(s1), cls, "통과" if r["passed"] else "미통과", r["n"], r["n_err"], r["positions"],
            r["max_gripper_err"], r["max_coord_err"], r["max_cross_view"], r["reason"]))
    if not a.write:
        print("(판정만. 기록하려면 --write)")
        return
    views = {}
    for (s1, cls), r in res.items():
        if s1 == MV.LOOK_S1:
            continue
        v = views.setdefault("%d" % int(s1), dict(passed=False, classes=[], reason="", date=time.strftime("%Y-%m-%d %H:%M")))
        if r["passed"]:
            v["passed"] = True
            v["classes"].append(cls)
            v["max_err_mm"] = max([e for e in (r["max_gripper_err"], r["max_coord_err"]) if e is not None] or [None])
        else:
            v["reason"] = (v["reason"] + "; " if v["reason"] else "") + "%s: %s" % (cls, r["reason"])
    path = os.path.join(HERE, MV.VALIDATION_FILE)
    with io.open(path, "w", encoding="utf-8") as f:
        json.dump(dict(views=views, criteria=CRIT, trials_file=os.path.relpath(TRIALS, HERE),
                       written=time.strftime("%Y-%m-%d %H:%M:%S")), f, ensure_ascii=False, indent=1)
    print("기록:", path, json.dumps(views, ensure_ascii=False))


def cmd_revoke(a):
    path = os.path.join(HERE, MV.VALIDATION_FILE)
    if not os.path.exists(path):
        print("기록 없음 (이미 차단 상태)")
        return
    new = path + ".revoked_" + time.strftime("%Y%m%d_%H%M%S")
    os.rename(path, new)
    print("무효화:", new, "-> 회전 좌표 파지 다시 차단")


def main():
    ap = argparse.ArgumentParser(description="회전 관측 좌표 그리퍼 접근 · 좌표 오차 검증")
    sub = ap.add_subparsers(dest="cmd")
    p = sub.add_parser("approach")
    p.add_argument("--s1", type=float, required=True, help="110 / 70 (90 = LOOK 기준선)")
    p.add_argument("--cls", default="table tennis ball")
    p.add_argument("--z", type=float, default=30.0, help="물체 꼭대기 위 그리퍼 끝 높이 (mm, 15 이상)")
    p.add_argument("--truth", default=None, help="자로 잰 물체 중심 x,y (mm, 로봇 좌표)")
    p.add_argument("--yes", action="store_true", help="시작 확인 질문 생략 (측정값 입력은 그대로 물음)")
    p = sub.add_parser("summary")
    p.add_argument("--write", action="store_true")
    sub.add_parser("revoke")
    a = ap.parse_args()
    if a.cmd == "approach" and a.z < 15:
        sys.exit("--z 는 15 mm 이상")
    {"approach": cmd_approach, "summary": cmd_summary, "revoke": cmd_revoke}.get(a.cmd, lambda _a: ap.print_help())(a)


if __name__ == "__main__":
    main()
