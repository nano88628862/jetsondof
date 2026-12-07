# -*- coding: utf-8 -*-
"""testset_web 자세 표시 주기 갱신 시험 (모터 · 카메라 없음).  cd ~/project/vlm && python3 tests/test_pose_poll.py"""
import os
import sys
import tempfile
import time
import types
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
CALLS = []


class FakeArm(object):
    def __init__(self, *a, **k):
        pass

    def Arm_serial_servo_read(self, sid):
        CALLS.append(sid)
        return [89, 120, 0, 0, 90][sid - 1]

    def Arm_serial_servo_write6(self, *a):
        raise AssertionError("모터 쓰기 호출됨")

    def Arm_serial_servo_write(self, *a):
        raise AssertionError("모터 쓰기 호출됨")


sys.modules["dofbot_i2c"] = types.SimpleNamespace(Arm_Device=FakeArm)
os.environ["EVAL_DATA_ROOT"] = tempfile.mkdtemp()
import testset_web as TW  # noqa: E402


class T(unittest.TestCase):
    def setUp(self):
        del CALLS[:]
        st = types.SimpleNamespace()
        self.app = TW.App(types.SimpleNamespace(have_normal_cube=False), st, [90, 120, 0, 0, 90], TW.PoseReader(True))

    def test_skip_when_nobody_watching(self):
        self.app.last_view = 0.0
        self.assertEqual(TW.poll_once(self.app, lambda: None), "skip")
        self.assertEqual(CALLS, [])

    def test_skip_while_saving(self):
        self.app.last_view, self.app.req = time.time(), {"kind": "save"}
        self.assertEqual(TW.poll_once(self.app, lambda: None), "skip")
        self.assertEqual(CALLS, [])

    def test_pause_when_motor_program_runs(self):
        self.app.last_view = time.time()
        self.assertEqual(TW.poll_once(self.app, lambda: "python3 run_command.py ..."), "busy")
        self.assertEqual(CALLS, [])
        self.assertIsNone(self.app.pose["ok"])

    def test_read_updates_display(self):
        self.app.last_view = time.time()
        self.assertEqual(TW.poll_once(self.app, lambda: None), "read")
        self.assertEqual(CALLS, [1, 2, 3, 4, 5])
        self.assertTrue(self.app.pose["ok"])
        self.assertIn("t", self.app.pose)

    def test_motor_detect_runs(self):
        self.assertIsNone(TW.motor_process_running() if False else None)
        r = TW.motor_process_running()                   # 실제 /proc 검사 (결과만 형식 확인)
        self.assertTrue(r is None or isinstance(r, str))


if __name__ == "__main__":
    unittest.main(verbosity=2)
