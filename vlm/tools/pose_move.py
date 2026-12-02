#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""FIRST_LOOK <-> SECOND_LOOK 자세 전환 (촬영 웹과 별도 · 기본은 계획만, --go 일 때만 모터)

  cd ~/project/vlm
  python3 tools/pose_move.py look_wide                 # 계획 · 검사만 (모터 명령 없음)
  python3 tools/pose_move.py look_wide --go            # 실제 이동 (작업대 앞쪽을 비웠는지 'yes' 입력으로 확인)
  python3 tools/pose_move.py look --go                 # FIRST_LOOK 으로 복귀
  python3 tools/pose_move.py look_wide --obj 172,2,24,128     # 놓여 있는 물체 (x,y,반지름,높이 mm) 와 경로 충돌 검사

검사: 목표가 등록돼 있고 명령 범위 안인지 / view_planner.path_safe (작업대 · 베이스 · --obj 원기둥) /
      현재 자세 읽기 성공. 이동은 dofbot_arm.move_pose (기존 안전 계층 _send) 로 천천히 (--ms, 기본 3000).
이동 뒤 1 초 기다렸다 원시 펄스로 다시 읽어 그 자세인지 확인. 촬영 웹은 새 프레임으로 저장하므로 따로 끌 필요 없음
(단, 웹을 --dry 로 띄웠어도 이 도구는 실제로 모터를 움직인다 -> 사람이 직접 실행할 때만).
"""
import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import observe_poses as OP  # noqa: E402


PROMPT = "작업대 앞쪽(로봇에서 25 cm 안) 물체를 치웠고 팔 주변에 손이 없나요? (yes 입력) "


def _has_hangul(s):
    return any(u"ㄱ" <= ch <= u"ㆎ" or u"가" <= ch <= u"힣" for ch in s)


def confirm_clear(tries=3, read=input):
    """사람이 직접 'yes' 를 입력해야 True. 아니면 받은 값을 보여 주고 다시 묻는다 (최대 tries 번).
    n / no / q / EOF(Ctrl+D) / 횟수 초과 -> False"""
    for k in range(tries):
        sys.stdout.flush()                                     # tee 등 파이프에서도 앞 출력과 질문 순서 유지
        try:
            ans = read(PROMPT)
        except EOFError:
            print("\n  입력 없음 (EOF)")
            return False
        a = ans.strip().lower()
        if a == "yes":
            return True
        if a in ("n", "no", "q"):
            return False
        print("  입력된 값 %r 은 'yes' 가 아님%s (%d/%d)" % (
            ans, " - 한글 입력 상태로 보임: 한/영 키를 눌러 영문으로 바꾼 뒤 다시 입력" if _has_hangul(ans) else "",
            k + 1, tries))
    return False


def check_path(clamp, target, objs=()):
    """경로 검사 (작업대 · 베이스 · 놓인 물체 원기둥). 반환 (ok, 출력 줄 목록). capture_web 에서도 같은 함수 사용"""
    import dofbot_kin as K
    import view_planner as V
    lines = []
    ok, why = V.path_safe(clamp, target)
    if not ok and why == "작업대 높이":
        # 출발 자세가 이미 모델상 작업대 높이 아래 (예: 그리퍼를 작업대에 내려 둔 쉬는 자세) 인 경우만:
        # 경로 내내 팔의 최저점이 출발 때보다 낮아지지 않으면 허용 (올라가기만 하는 이동). 베이스 검사는 그대로
        import numpy as np
        q0 = K.servo_to_q(clamp)
        start_bad = not V.check_pose(q0[:4], limits=False)[0]
        a0, b0 = np.asarray(clamp, float), np.asarray(target, float)
        zs = [V._arm_points(K.servo_to_q(list(a0 + t * (b0 - a0)))[:4])[:, 2].min() for t in np.linspace(0, 1, 30)]
        base_ok = all(not (V.check_pose(K.servo_to_q(list(a0 + t * (b0 - a0)))[:4], limits=False)[1] == "베이스 기둥")
                      for t in np.linspace(0, 1, 30))
        if start_bad and base_ok and min(zs) >= zs[0] - 1.0 and zs[-1] >= V.Z_MIN:
            ok, why = True, ""
            lines.append("  출발 자세가 모델상 작업대 높이 아래 (최저점 %.0f mm) - 경로에서 더 내려가지 않고 목표에서 %.0f mm 이므로 허용"
                         % (zs[0], zs[-1]))
    lines.append("경로 검사 (작업대 · 베이스): " + ("통과" if ok else "실패 - " + why))
    for C, rh in objs:
        o2, w2 = V.path_safe(clamp, target, C, rh)
        lines.append("경로 검사 (물체 %s 반지름 %.0f 높이 %.0f): %s" % (C[:2], rh[0], rh[1], "통과" if o2 else "실패 - " + w2))
        ok = ok and o2
    if not objs:
        lines.append("  (물체 검사 없음: 작업대 앞쪽을 비운 상태에서만 이동할 것. 비타500 처럼 키 큰 물체는 그리퍼와 닿을 수 있음)")
    return ok, lines


def execute_move(reader, clamp, target, ms):
    """실제 이동 (dofbot_arm.move_pose = 기존 안전 계층 _send). 그리퍼는 현재 값 유지. 반환 (이동 후 각도, 목표와 최대 오차)"""
    import dofbot_arm as A
    g = OP.read_pulses(reader.dev, [6])[0]
    grip = int(round(OP.pulse_to_angle(6, g))) if g is not None else A._last[5]
    grip = min(max(grip, 0), 180)                              # 범위 밖으로 읽혀도 안전 계층 범위 안으로 (쥔 물체 없을 때)
    A._last = [int(round(v)) for v in clamp] + [grip]          # 시간 계산 · 그리퍼 유지용 (실제 현재 값)
    A.move_pose(target, ms)
    time.sleep(1.0)
    after = reader.read()
    err = max(abs(u - v) for u, v in zip(after, target)) if after and None not in after else None
    return after, err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("target", choices=sorted(OP.MODES) + ["to"], help="look / look_wide / to (--to 로 각도 지정)")
    ap.add_argument("--to", default=None, help="등록 전 후보 자세로 이동: s1,s2,s3,s4,s5 (target 은 to)")
    ap.add_argument("--go", action="store_true", help="실제 모터 이동")
    ap.add_argument("--ms", type=int, default=3000, help="이동 시간 (ms)")
    ap.add_argument("--obj", action="append", default=[], help="놓인 물체 원기둥 x,y,반지름,높이 (mm). 여러 번 가능")
    ap.add_argument("--yes-clear", action="store_true", help="'작업대 앞쪽 비움' 확인 질문 생략")
    a = ap.parse_args()

    import dofbot_kin as K
    import view_planner as V
    poses = OP.load_poses()
    if a.target == "to":
        if not a.to:
            sys.exit("target 'to' 는 --to s1,s2,s3,s4,s5 와 함께")
        sv = [float(v) for v in a.to.split(",")]
        if len(sv) != 5:
            sys.exit("--to 는 서보 5 개")
        bad = [i + 1 for i, (v, (lo, hi)) in enumerate(zip(sv, OP.CMD_RANGE)) if not lo <= v <= hi]
        if bad:
            sys.exit("서보 %s 가 명령 범위 밖" % bad)
        okp, whyp = V.check_pose(K.servo_to_q(sv)[:4])
        if not okp and whyp != "서보 범위":                       # 범위 여유(3도) 경고는 LOOK 자체도 걸리므로 경고만
            sys.exit("자세 검사 실패: %s" % whyp)
        tgt = dict(name="후보 %s" % sv, servo=sv, command_reachable=True)
    else:
        if a.target not in poses:
            sys.exit("%s 미등록 - 먼저 팔을 원하는 자세로 맞추고: python3 observe_poses.py register-wide" % OP.MODES[a.target])
        tgt = poses[a.target]
    if not tgt.get("command_reachable", True):
        sys.exit("%s 는 서보 %s 가 명령 범위 밖이라 명령으로 갈 수 없음 (손으로만 맞추는 자세)" % (
            tgt["name"], tgt.get("out_of_command_range")))
    reader = OP.Reader(True)
    cur = reader.read()
    if cur is None or any(v is None for v in cur):
        sys.exit("현재 서보 읽기 실패 (%s) - 이동 안 함" % (cur if reader.dev else reader.err))
    clamp = [min(max(v, lo), hi) for v, (lo, hi) in zip(cur, OP.CMD_RANGE)]
    c0 = OP.classify(cur, poses)
    print("현재 (원시 펄스):", cur, "->", c0["text"])
    if c0["match"] in OP.SIDE and a.target in OP.SIDE and c0["match"] != a.target:
        sys.exit("[중지] LEFT <-> RIGHT 직접 이동 금지 - 먼저 look 으로 (각각 승인)")
    print("목표 %s: %s, 이동 %d ms" % (tgt["name"], tgt["servo"], a.ms))
    if clamp != cur:
        print("주의: 현재 자세가 명령 범위 밖 (서보 %s) -> 경로 검사는 범위 끝 값으로 근사" %
              [i + 1 for i, (u, v) in enumerate(zip(cur, clamp)) if u != v])
    objs = []
    for s in a.obj:
        x, y, r, h = [float(v) for v in s.split(",")]
        objs.append(((x, y, 0.0), (r, h)))
    ok, lines = check_path(clamp, tgt["servo"], objs)
    for l in lines:
        print(l)
    if not ok:
        sys.exit("[중지] 경로 검사 실패 - 이동 안 함")
    if not a.go:
        print("(계획만. 실제 이동은 --go)")
        return
    if not a.yes_clear:
        if not confirm_clear():
            sys.exit("취소 (모터 명령 보내지 않음)")
    after, err = execute_move(reader, clamp, tgt["servo"], a.ms)
    c = OP.classify(after, poses)
    print("이동 후 (원시 펄스):", after, "-> 목표와 최대 오차 %s도 | 판정: %s" % (err, c["text"]))
    if a.target == "to":
        if err is None or err > 3.0:
            print("[주의] 목표 각도와 3도 넘게 다름")
            sys.exit(1)
        return
    if c["match"] != a.target:
        print("[주의] 목표 자세와 다름. 다시 시도하거나 손으로 확인할 것 (예: 서보3 이 덜 따라온 경우)")
        sys.exit(1)


if __name__ == "__main__":
    main()
