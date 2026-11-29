# -*- coding: utf-8 -*-
"""Arm_Lib 없이 smbus 로 DOFBOT 확장보드(I2C 0x15)를 직접 구동.

Yahboom Arm_Lib.Arm_Device 와 같은 이름/각도 규약을 쓰므로
    from dofbot_i2c import Arm_Device
로 바꿔 끼우면 된다. (python3-smbus 필요, 사용자가 i2c 그룹이어야 함)

각도 -> 펄스 변환
  서보 1~4, 6 : 0~180 deg -> 900~3100   (2, 3, 4 번은 방향 반전: 180 - deg)
  서보 5      : 0~270 deg -> 380~3700
"""
import time
import smbus

ADDR = 0x15
BUS = 1
REG_WRITE6 = 0x1D      # 6축 동시 위치 (12 byte, 상위/하위)
REG_TIME = 0x1E        # 이동 시간 ms (2 byte)
REG_READ = 0x30        # 0x30 + id 를 쓰고 0x30 에서 word 읽기
REG_TORQUE = 0x1A


def _angle_to_pos(sid, deg):
    if sid == 5:
        return int((3700 - 380) * deg / 270.0 + 380)
    if sid in (2, 3, 4):
        deg = 180 - deg
    return int((3100 - 900) * deg / 180.0 + 900)


def _pos_to_angle(sid, pos):
    if sid == 5:
        val = int(270 * (pos - 380) / (3700 - 380.0))
        return val if 0 <= val <= 270 else None
    val = int(180 * (pos - 900) / (3100 - 900.0))
    if not 0 <= val <= 180:
        return None
    return 180 - val if sid in (2, 3, 4) else val


class Arm_Device(object):
    def __init__(self, bus=BUS, addr=ADDR):
        self.addr = addr
        self.bus = smbus.SMBus(bus)

    def _check(self, sid, deg):
        hi = 270 if sid == 5 else 180
        if not 0 <= deg <= hi:
            raise ValueError("서보 %d 각도 %s 가 0~%d 범위 밖" % (sid, deg, hi))

    def Arm_serial_servo_write6(self, s1, s2, s3, s4, s5, s6, t_ms):
        data = []
        for sid, deg in enumerate((s1, s2, s3, s4, s5, s6), 1):
            self._check(sid, deg)
            pos = _angle_to_pos(sid, deg)
            data += [(pos >> 8) & 0xFF, pos & 0xFF]
        t_ms = int(t_ms)
        self.bus.write_i2c_block_data(self.addr, REG_TIME, [(t_ms >> 8) & 0xFF, t_ms & 0xFF])
        self.bus.write_i2c_block_data(self.addr, REG_WRITE6, data)

    def Arm_serial_servo_write(self, sid, deg, t_ms):
        """단일 서보 이동 (보드 레지스터 0x10 + id)."""
        self._check(sid, deg)
        pos = _angle_to_pos(sid, deg)
        t_ms = int(t_ms)
        self.bus.write_i2c_block_data(self.addr, 0x10 + sid,
                                      [(pos >> 8) & 0xFF, pos & 0xFF,
                                       (t_ms >> 8) & 0xFF, t_ms & 0xFF])

    def Arm_serial_servo_read(self, sid):
        """현재 각도 (deg). 범위 밖이면 None."""
        self.bus.write_byte_data(self.addr, REG_READ + sid, 0)
        time.sleep(0.003)
        w = self.bus.read_word_data(self.addr, REG_READ)
        pos = ((w >> 8) & 0xFF) | ((w << 8) & 0xFF00)   # 보드는 상위 바이트 먼저
        return _pos_to_angle(sid, pos)

    def Arm_serial_set_torque(self, on):
        """토크 on/off. off 면 손으로 관절을 돌릴 수 있음."""
        self.bus.write_byte_data(self.addr, REG_TORQUE, 1 if on else 0)


if __name__ == "__main__":
    arm = Arm_Device()
    print("현재 각도:", [arm.Arm_serial_servo_read(i) for i in range(1, 7)])
