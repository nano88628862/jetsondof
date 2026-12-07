# -*- coding: utf-8 -*-
"""서보 각도 방향 테스트 - dofbot_kin.py 의 부호 규약이 실제 팔과 맞는지 확인

사용법 (Jetson):
    python3 servo_dir_test.py              # 1~6 번 서보 모두, ±20 도
    python3 servo_dir_test.py 2 3          # 2, 3 번만
    python3 servo_dir_test.py --delta 10   # 움직이는 폭 변경 (5~40)
    python3 servo_dir_test.py --auto       # 질문 없이 움직이기만 (관찰용)

팔을 수직 자세(서보 모두 90 도)로 세운 뒤 서보 하나씩 +delta, -delta 로 움직이고
'예상 방향'과 같았는지 묻는다. 끝에 결과와 고칠 곳을 출력한다.
방향 기준: 로봇 정면(x) 을 바라보고 선 사람이 아니라, '로봇 입장'에서 정면/왼쪽.
"""
import sys
import time
import dofbot_arm as arm

HOME = [90, 90, 90, 90, 90, arm.GRIP_OPEN]

# 서보 번호: (이름, +delta 일 때 예상, -delta 일 때 예상)  - dofbot_kin.py 주석의 규약
EXPECT = {
    1: ("베이스 회전", "위에서 볼 때 반시계 (로봇의 왼쪽으로 돈다)", "위에서 볼 때 시계 (로봇의 오른쪽으로 돈다)"),
    2: ("어깨", "뒤로 젖혀진다", "정면으로 숙여진다"),
    3: ("팔꿈치", "뒤로 굽혀진다", "정면으로 굽혀진다"),
    4: ("손목", "뒤로 굽혀진다", "정면으로 굽혀진다"),
    5: ("손목 회전", "위에서 볼 때 반시계", "위에서 볼 때 시계"),
    6: ("그리퍼", "닫힌다", "열린다"),
}
FIX = {   # 방향이 반대일 때 고칠 곳
    1: "dofbot_kin.servo_to_q / q_to_servo 의 q1 부호",
    2: "dofbot_kin.servo_to_q / q_to_servo 의 q2 부호",
    3: "dofbot_kin.servo_to_q / q_to_servo 의 q3 부호",
    4: "dofbot_kin.servo_to_q / q_to_servo 의 q4 부호",
    5: "dofbot_kin.servo_to_q / q_to_servo 의 q5 부호",
    6: "dofbot_arm.GRIP_OPEN / GRIP_CLOSE 값 서로 바꾸기",
}


def read_angle(sid):
    if arm._arm is None:
        return None
    for _ in range(3):                      # I2C 읽기는 가끔 실패하므로 재시도
        try:
            return arm._arm.Arm_serial_servo_read(sid)
        except Exception:
            time.sleep(0.02)
    return None


def move_one(sid, angle):
    s6 = list(HOME)
    s6[sid - 1] = angle
    arm._send(s6)
    time.sleep(0.3)
    got = read_angle(sid)
    print("    명령 %3d deg -> 읽은 값 %s" % (angle, "?" if got is None else "%d deg" % got))
    return got


def ask(msg, auto):
    if auto:
        time.sleep(1.0)
        return "s"
    while True:
        a = input(msg + " [y=맞음 / n=반대 / x=안 움직임 / r=다시 / q=종료] ").strip().lower()
        if a in ("y", "n", "x", "r", "q"):
            return a


def test_servo(sid, delta, auto):
    name, plus, minus = EXPECT[sid]
    lo, hi = arm.K.SERVO_MIN[sid - 1], arm.K.SERVO_MAX[sid - 1]
    print("\n=== 서보 %d : %s ===" % (sid, name))
    result = []
    for sign, expect in ((+1, plus), (-1, minus)):
        target = max(lo, min(hi, HOME[sid - 1] + sign * delta))
        while True:
            print("  %+d deg -> 예상: %s" % (sign * delta, expect))
            arm._send(HOME)
            got = move_one(sid, target)
            a = ask("  예상대로 움직였나?", auto)
            if a != "r":
                break
        arm._send(HOME)
        if a == "q":
            return result, True
        if got is not None and abs(got - target) > 5:
            print("    [경고] 읽은 각도가 명령과 %d deg 이상 차이 - 기계적 걸림/전원 확인" % abs(got - target))
        result.append((sign, a))
    return result, False


def main(argv):
    delta, auto, ids = 20, False, []
    it = iter(argv)
    for a in it:
        if a == "--delta":
            delta = int(next(it))
        elif a == "--auto":
            auto = True
        elif a.isdigit() and 1 <= int(a) <= 6:
            ids.append(int(a))
        else:
            sys.exit("알 수 없는 인자: %s" % a)
    if not 5 <= delta <= 40:
        sys.exit("--delta 는 5~40 사이")
    ids = ids or [1, 2, 3, 4, 5, 6]

    if arm._arm is None:
        print("[주의] 팔이 연결되지 않아 DRY-RUN 으로 명령만 출력한다.")
    print("서보 %s 를 ±%d deg 씩 움직인다. 팔 주변을 비우고," % (ids, delta))
    if not auto:
        input("준비되면 Enter (중단은 Ctrl+C) ")
    arm._send(HOME, 1500)
    print("시작 각도:", [read_angle(i) for i in range(1, 7)])

    results = {}
    try:
        for sid in ids:
            r, quit_ = test_servo(sid, delta, auto)
            results[sid] = r
            if quit_:
                break
    except KeyboardInterrupt:
        print("\n중단")
    finally:
        arm._send(HOME)

    if auto:
        print("\n--auto 모드: 판정 없이 종료 (팔은 수직 자세)")
        return
    print("\n================ 결과 ================")
    for sid, r in results.items():
        marks = {"y": "OK", "n": "반대", "x": "안 움직임"}
        txt = ", ".join("%+d:%s" % (s * delta, marks.get(a, a)) for s, a in r)
        print("서보 %d %-6s %s" % (sid, EXPECT[sid][0], txt))
        if any(a == "n" for _, a in r):
            print("    -> 방향 반대: %s 를 뒤집을 것" % FIX[sid])
        if any(a == "x" for _, a in r):
            print("    -> 안 움직임: 배선, 서보 ID, 전원(12V) 확인")


if __name__ == "__main__":
    main(sys.argv[1:])
