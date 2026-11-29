#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""USB 카메라 V4L2 컨트롤 조회/설정 (v4l-utils 없이 ioctl, sudo 불필요)

  python3 v4l2_ctl.py                              # /dev/video0 컨트롤 목록
  python3 v4l2_ctl.py exposure_auto_priority=0     # 설정 후 목록

exposure_auto_priority=1 이면 카메라가 어두운 장면에서 노출을 늘리려고 프레임 속도를 낮춘다.
0 이면 프레임 속도를 유지한다 (어두우면 화면이 조금 어두워짐). 설정은 카메라를 다시 꽂으면 기본값으로 돌아간다.
"""
import fcntl
import os
import struct
import sys

QFMT = "II32siiiiI8x"                       # struct v4l2_queryctrl (68 bytes)
QSIZE = struct.calcsize(QFMT)


def _iowr(nr, size):
    return (3 << 30) | (size << 16) | (ord("V") << 8) | nr


VIDIOC_QUERYCTRL = _iowr(36, QSIZE)
VIDIOC_G_CTRL = _iowr(27, 8)
VIDIOC_S_CTRL = _iowr(28, 8)
NEXT = 0x80000000
TYPES = {1: "int", 2: "bool", 3: "menu", 4: "button", 6: "class"}


def list_controls(dev="/dev/video0"):
    """[(id, name, type, min, max, step, default, value, flags)]"""
    fd = os.open(dev, os.O_RDWR)
    try:
        out, cid = [], NEXT
        while True:
            buf = bytearray(struct.pack(QFMT, cid, 0, b"", 0, 0, 0, 0, 0))
            try:
                fcntl.ioctl(fd, VIDIOC_QUERYCTRL, buf)
            except OSError:
                break
            i, t, name, mn, mx, st, df, fl = struct.unpack(QFMT, bytes(buf))
            cid = i | NEXT
            if t == 6 or fl & 0x0001:
                continue
            b = bytearray(struct.pack("Ii", i, 0))
            try:
                fcntl.ioctl(fd, VIDIOC_G_CTRL, b)
                val = struct.unpack("Ii", bytes(b))[1]
            except OSError:
                val = None
            nm = name.split(b"\0")[0].decode().lower()
            for a, z in ((" ", "_"), (",", ""), ("(", ""), (")", "")):
                nm = nm.replace(a, z)
            out.append((i, nm, TYPES.get(t, t), mn, mx, st, df, val, fl))
        return out
    finally:
        os.close(fd)


def get_control(name, dev="/dev/video0"):
    for c in list_controls(dev):
        if c[1] == name:
            return c[7]
    return None


def set_control(name, value, dev="/dev/video0"):
    """성공하면 설정 후 읽은 값, 컨트롤이 없으면 None"""
    ids = {c[1]: c[0] for c in list_controls(dev)}
    if name not in ids:
        return None
    fd = os.open(dev, os.O_RDWR)
    try:
        fcntl.ioctl(fd, VIDIOC_S_CTRL, bytearray(struct.pack("Ii", ids[name], int(value))))
    finally:
        os.close(fd)
    return get_control(name, dev)


def main():
    dev = "/dev/video0"
    for a in sys.argv[1:]:
        if a.startswith("/dev/"):
            dev = a
    for a in sys.argv[1:]:
        if "=" in a:
            k, v = a.split("=", 1)
            r = set_control(k, int(v), dev)
            print("설정 {}={} -> {}".format(k, v, "없는 컨트롤" if r is None else "현재값 {}".format(r)))
    for i, nm, t, mn, mx, st, df, val, fl in list_controls(dev):
        print("  {:<28} {:<5} min={} max={} default={} value={}".format(nm, t, mn, mx, df, val))


if __name__ == "__main__":
    main()
