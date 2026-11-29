# -*- coding: utf-8 -*-
"""실측용: 그리퍼를 닫은 채 고정하고 기준 자세로 이동 · 유지 -> 자로 재서 view_planner / dofbot_kin 값 보정

사용법 (Jetson)
    python3 measure_pose.py                 # 'up' 자세, 그리퍼 닫힘 (dofbot_arm.GRIP_CLOSE)
    python3 measure_pose.py front           # 손목을 정면 수평으로
    python3 measure_pose.py look            # 관측 자세 (LOOK)
    python3 measure_pose.py --grip 170      # 닫힘 각도 직접 지정
    실행 후 프롬프트에서:  자세 이름 / 서보 5 개 (예: 90 90 90 0 90) / g 각도 (그리퍼) / q 종료
    종료해도 토크는 켜진 채로 마지막 자세를 유지한다 (손으로 꺾지 말 것).

자세별로 잴 것 (작업대 면 기준, mm)
    up    : 팔이 수직.  그리퍼 끝 높이       = H + L2 + L3 + L4      -> L4 (와 H) 확인
    front : 손목 수평.  그리퍼 끝 x            = L4,   손목축 높이 = H + L2 + L3
            렌즈 중심 x (손목축에서)         = CAM_ALONG
            렌즈 중심이 그리퍼 축보다 위인 거리 = CAM_NORMAL
    look  : 관측 자세.  렌즈 중심 (x, y, z)    -> calib_homography 높이 보정용 CAM 값
"""
import sys

import dofbot_arm as arm
import dofbot_kin as K
import view_planner as V

POSES = {
    "up":    [90, 90, 90, 90, 90],
    "front": [90, 90, 90, 0, 90],    # q4 = 90 -> 그리퍼가 정면 수평
    "look":  list(arm.LOOK),
}


def report(s5):
    c = V.chain(K.servo_to_q(s5))
    f = lambda p: "(%6.1f, %6.1f, %6.1f)" % tuple(p)
    print("  서보 %s   그리퍼 %d" % ([int(v) for v in s5], GRIP))
    print("  모델 예측 (베이스 기준 mm, 지금 값: H=%.1f L2=%.1f L3=%.1f L4=%.1f CAM_ALONG=%.0f CAM_NORMAL=%.0f)"
          % (K.H, K.L2, K.L3, K.L4, V.CAM_ALONG, V.CAM_NORMAL))
    print("    팔꿈치축 %s" % f(c["elbow"]))
    print("    손목축   %s" % f(c["wrist"]))
    print("    렌즈     %s" % f(c["cam"]))
    print("    그리퍼끝 %s   pitch %.0f deg" % (f(c["tcp"]), c["pitch"]))
    print("  -> 실제로 잰 값과 다르면 dofbot_kin.py (H, L4) / view_planner.py (CAM_ALONG, CAM_NORMAL) 수정")


def move(s5):
    for i, v in enumerate(s5):
        if not K.SERVO_MIN[i] <= v <= K.SERVO_MAX[i]:
            print("  범위 밖: 서보 %d = %s" % (i + 1, v))
            return
    ok, why = V.check_pose(K.servo_to_q(s5), limits=False)
    if not ok:
        print("  [거부] %s" % why)
        return
    arm._send(list(s5) + [GRIP], 2000)
    report(s5)


if __name__ == "__main__":
    args = sys.argv[1:]
    GRIP = arm.GRIP_CLOSE
    if "--grip" in args:
        i = args.index("--grip")
        GRIP = float(args[i + 1])
        del args[i:i + 2]
    print("그리퍼 닫힘 고정: %d deg (빈 그리퍼에서 서보가 웅웅거리며 힘을 주면 --grip 값을 줄일 것)" % GRIP)
    move(POSES[args[0]] if args else POSES["up"])
    while True:
        try:
            cmd = input("자세(up/front/look) | 서보 5개 | g 각도 | q > ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if cmd in ("q", "quit", ""):
            break
        if cmd in POSES:
            move(POSES[cmd])
        elif cmd.startswith("g"):
            GRIP = float(cmd[1:])
            move(arm._last[:5])
        else:
            try:
                s = [float(v) for v in cmd.replace(",", " ").split()]
            except ValueError:
                s = []
            if len(s) == 5:
                move(s)
            else:
                print("  예: front  /  90 90 90 0 90  /  g 150")
    print("종료 (토크 유지 중, 마지막 자세 그대로)")
