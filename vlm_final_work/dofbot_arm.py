# -*- coding: utf-8 -*-
"""DOFBOT 구동 래퍼 - 기구학(dofbot_kin) + 안전 검사 + Arm_Lib

Arm_Lib 가 없는 PC 에서는 DRY-RUN 으로 동작해 명령만 출력한다.
팀에 배포된 safety wrapper 가 있으면 _send() 안의 호출을 그것으로 바꿀 것.
"""
import time
import dofbot_kin as K

try:
    try:
        from Arm_Lib import Arm_Device
    except ImportError:                     # Arm_Lib 미설치 -> smbus 직접 구동
        from dofbot_i2c import Arm_Device
    _arm = Arm_Device()
    time.sleep(0.1)
except Exception as e:                      # PC, 또는 I2C 연결 실패
    _arm = None
    print("[dofbot_arm] DRY-RUN (Arm 드라이버 없음):", e)

LOOK = [90, 120, 0, 0, 90]                  # 관측 자세 (서보 deg). 캘리브레이션과 반드시 같은 값
GRIP_OPEN, GRIP_CLOSE = 30, 135             # 그리퍼: 물체에 맞게 조정
MAX_SPEED = 60.0                            # deg/s
WORKSPACE = dict(x=(0, 300), y=(-260, 260), z=(5, 300))   # mm, 그리퍼 끝 기준
MARGIN = 3.0                                # 서보 한계 여유 (deg)

_last = [90, 90, 90, 90, 90, GRIP_OPEN]     # 마지막으로 보낸 명령


def _send(s6, t_ms=None):
    """모든 모터 명령이 지나가는 유일한 출구."""
    global _last
    for i, v in enumerate(s6):
        if not (K.SERVO_MIN[i] <= v <= K.SERVO_MAX[i]):
            raise ValueError("서보 %d 범위 초과: %.1f" % (i + 1, v))
    dmax = max(abs(a - b) for a, b in zip(s6[:5], _last[:5]))
    t_ms = int(t_ms or max(500, dmax / MAX_SPEED * 1000))
    s6 = [int(round(v)) for v in s6]
    if _arm is None:
        print("  servo", s6, "time", t_ms, "ms")
    else:
        _arm.Arm_serial_servo_write6(s6[0], s6[1], s6[2], s6[3], s6[4], s6[5], t_ms)
        time.sleep(t_ms / 1000.0 + 0.1)
    _last = list(s6)


def move_pose(servo5, t_ms=None):
    """서보 각도 [s1..s5] 로 직접 이동 (그리퍼는 유지)."""
    _send(list(servo5) + [_last[5]], t_ms)


def move_xyz(x, y, z, roll=0.0):
    """베이스 좌표 (mm) 로 그리퍼 끝을 이동. 갈 수 없으면 False."""
    for k, v in zip("xyz", (x, y, z)):
        lo, hi = WORKSPACE[k]
        if not (lo <= v <= hi):
            print("[거부] %s=%.0f 가 작업 영역 [%d, %d] 밖" % (k, v, lo, hi))
            return False
    q = None
    for p in range(180, 89, -5):            # 수직 하강부터 차례로 기울여 본다
        for elbow in (+1, -1):
            cand = K.ik(x, y, z, p, elbow)
            if cand is not None and K.in_limits(cand, MARGIN):
                q = cand
                break
        if q is not None:
            break
    if q is None:
        print("[거부] IK 해 없음: (%.0f, %.0f, %.0f)" % (x, y, z))
        return False
    s = K.q_to_servo(q + [roll])
    _send(s + [_last[5]])
    return True


def gripper(angle):
    _send(_last[:5] + [angle], 600)


def pick(x, y, z_grasp=20.0, grip=GRIP_CLOSE, lift=60.0):
    if not move_xyz(x, y, z_grasp + lift):
        return False
    gripper(GRIP_OPEN)
    if not move_xyz(x, y, z_grasp):
        return False
    gripper(grip)
    return move_xyz(x, y, z_grasp + lift)


def place(x, y, z=95.0):
    ok = move_xyz(x, y, z)
    if ok:
        gripper(GRIP_OPEN)
    move_pose(LOOK)
    return ok


if __name__ == "__main__":
    move_pose(LOOK)
    pick(170, -60, 18)
    place(45, -215)
