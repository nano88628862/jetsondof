# -*- coding: utf-8 -*-
"""서보 자세 읽기 (run_command.pose_error) 시험 — Mock I2C (모터 · 장치 없음)
  실측 문제 (2026-12-08): LOOK 의 서보 3 = -1.5 도 -> dofbot_i2c 가 None -> '서보 자세 읽기 실패' 로 모든 실제 구동 중단
  cd ~/project/vlm_final_work && python3 tests/test_pose_read.py"""
import os
import sys
import types

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "tests"))
os.chdir(HERE)
import dofbot_i2c as DI  # noqa: E402  (smbus 는 import 만, 장치 열지 않음)
import run_command as RC  # noqa: E402
import robot_executor as RE  # noqa: E402
from _fixtures import ctx_of, FakeArm  # noqa: E402

RC.POSE_REREAD_GAP_S = 0.0
FAILS = []


def check(name, cond, info=""):
    print(("PASS " if cond else "FAIL ") + name + ("" if cond else "  " + str(info)[:200]))
    if not cond:
        FAILS.append(name)


def pulse(sid, deg):
    if sid == 5:
        return int(round((3700 - 380) * deg / 270.0 + 380))
    if sid in (2, 3, 4):
        deg = 180 - deg
    return int(round((3100 - 900) * deg / 180.0 + 900))


class Bus(object):
    def __init__(self, dev):
        self.dev, self.sid = dev, None

    def write_byte_data(self, addr, reg, val):
        self.sid = reg - DI.REG_READ

    def read_word_data(self, addr, reg):
        if self.dev.bus_error:
            raise IOError("I2C 오류 (시험)")
        p = self.dev.pulses[self.sid]
        return ((p & 0xFF) << 8) | (p >> 8)


class Dev(object):
    """dofbot_i2c.Arm_Device 흉내: Arm_serial_servo_read 는 진짜 변환식 (_pos_to_angle, 0~180 밖 None)"""
    def __init__(self, degs, none_once=(), bus_error=False):
        self.pulses = {i + 1: pulse(i + 1, d) for i, d in enumerate(degs)}
        self.addr, self.bus, self.bus_error = 0x15, None, bus_error
        self.bus = Bus(self)
        self.none_once, self.reads = set(none_once), []

    def Arm_serial_servo_read(self, sid):
        self.reads.append(sid)
        if self.bus_error:
            raise IOError("I2C 오류 (시험)")
        if sid in self.none_once:
            self.none_once.discard(sid)
            return None
        return DI._pos_to_angle(sid, self.pulses[sid])


def arm_of(dev):
    return types.SimpleNamespace(_arm=dev, LOOK=[90, 120, 0, 0, 90])


LOOK_REAL = [90.0, 120.1, -1.5, -0.5, 89.7]                 # 2026-12-08 실측 LOOK
dev = Dev(LOOK_REAL)
check("0 재현: 기존 드라이버는 LOOK 서보 3 (-1.5 도) 을 None", DI._pos_to_angle(3, dev.pulses[3]) is None)
pe = RC.pose_error(arm_of(dev))
check("1 LOOK (-1.5 도) -> 읽기 성공, LOOK 오차 < 2 도", pe is not None and pe[0] < 2.0, pe)
check("1b 경계 값은 실제 값 그대로 (0 으로 바꾸지 않음)", pe is not None and -2.0 < pe[1][2] < -1.0, pe)

pe = RC.pose_error(arm_of(Dev([90, 120, -12.0, 0, 90])))
check("2 경계 밖 5 도 넘게 벗어난 값 (-12 도, 센서 이상) -> None", pe is None, pe)
pe = RC.pose_error(arm_of(Dev(LOOK_REAL, bus_error=True)))
check("3 I2C 통신 예외 -> None", pe is None, pe)
d = Dev([90, 120, 10, 10, 90], none_once={2})
pe = RC.pose_error(arm_of(d))
check("4 일시적 None 한 번 -> 다시 읽어 성공", pe is not None and abs(pe[1][1] - 120) < 1, pe)
d = Dev([90, 120, 10, 10, 90])
RC.pose_error(arm_of(d))
check("5 정상 값은 서보마다 한 번만 읽음 (불필요한 추가 읽기 없음)", d.reads == [1, 2, 3, 4, 5], d.reads)


class AlwaysNone(Dev):
    def Arm_serial_servo_read(self, sid):
        return None


d = AlwaysNone([90, 120, 10, 10, 90])
d.pulses[4] = 0                                            # 원시 값도 이상 -> 끝까지 못 읽음
pe = RC.pose_error(arm_of(d))
check("6 재시도 후에도 못 읽으면 None (성공으로 보지 않음)", pe is None, pe)

# 실행기: 읽기 실패는 여전히 실제 구동 차단 (Hard Safety 유지)
arm = FakeArm()
arm._arm = d
ex = RE.Executor(ctx_of(arm), True)
try:
    ex.read_pose()
    check("7 실제 구동 중 자세 읽기 실패 -> SafetyAbort 유지", False)
except RE.SafetyAbort:
    check("7 실제 구동 중 자세 읽기 실패 -> SafetyAbort 유지", True)
arm = FakeArm()
arm._arm = Dev(LOOK_REAL)
ex = RE.Executor(ctx_of(arm), True)
pe = ex.ensure_look()
check("8 실제 LOOK (-1.5 도) 에서 ensure_look 통과", pe is not None and pe[0] <= RE.LOOK_TOL, pe)

print("\n%s (실패 %d)" % ("통과" if not FAILS else "실패", len(FAILS)))
sys.exit(1 if FAILS else 0)
