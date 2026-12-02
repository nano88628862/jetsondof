# -*- coding: utf-8 -*-
"""capture_web LOOK / LEFT / RIGHT 자세 선택 · 이동 시험 (모터 · 카메라 없음: 가짜 버스, 실제 이동 함수는 가짜로 바꿈)
  cd ~/project/vlm && python3 tests/test_pose_web.py"""
import json
import sys
import types
import unittest

sys.modules["Arm_Lib"] = types.SimpleNamespace(Arm_Device=None)   # 실수로 실제 드라이버를 열지 않게 (아래에서 가짜로 교체)
import test_wide as TWD  # noqa: E402  (가짜 I2C 버스 · 임시 폴더 Base 재사용)
sys.modules["Arm_Lib"] = types.SimpleNamespace(Arm_Device=TWD.FakeArm)
from test_wide import FakeBus, WRITES, Base, OP, CW  # noqa: E402

LOOK = [90, 120, 0, 0, 90]
LEFT = [120, 110, 10, 10, 90]
RIGHT = [60, 110, 10, 10, 90]
MOVES = []


def fake_execute(reached=True):
    def f(reader, clamp, target, ms):
        MOVES.append((list(clamp), list(target), ms))
        if reached:
            FakeBus.angles = [v + 0.5 for v in target] + [FakeBus.angles[5]]
        return reader.read(), 0.5
    return f


class PoseBase(Base):
    def setUp(self):
        Base.setUp(self)
        del MOVES[:]
        OP.set_pose("look_left", LEFT, "test")
        OP.set_pose("look_right", RIGHT, "test")
        self.old_exec, self.old_mpr = CW.PM.execute_move, CW.TW.motor_process_running
        CW.PM.execute_move = fake_execute(True)
        CW.TW.motor_process_running = lambda: None
        self.old_log = CW.POSE_LOG
        CW.POSE_LOG = self.t + "/log/pose_move.log"
        a = types.SimpleNamespace(dry=False, conf=0.5, engine=None, yaml=None, have_normal_cube=True, cube_color="red", out="x")
        self.web = CW.App(a, None)
        self.web.pose_reader = self.app.pose_reader
        self.web.allow_move = True

    def tearDown(self):
        CW.PM.execute_move, CW.TW.motor_process_running = self.old_exec, self.old_mpr
        CW.POSE_LOG = self.old_log
        Base.tearDown(self)

    def at(self, s):
        FakeBus.angles = list(s) + [30]

    def call(self, path, body):
        code, _, b = self.web.route("POST", path, json.dumps(body).encode("utf-8"))
        return code, json.loads(b.decode("utf-8"))


class TestRegister(PoseBase):
    def test_registered(self):
        p = OP.load_poses()
        self.assertEqual(p["look_left"]["servo"], LEFT)
        self.assertEqual(p["look_right"]["name"], "RIGHT")

    def test_too_close_refused(self):
        with self.assertRaises(ValueError):
            OP.set_pose("look_left", [92, 120, 0, 0, 90])            # LOOK 과 판별 모호

    def test_save_left_needs_actual_left(self):
        self.at(LOOK)
        ok, why, _ = OP.check_for_save("look_left", self.app.pose_reader.read(), OP.load_poses())
        self.assertFalse(ok)
        self.at(LEFT)
        ok, why, c = OP.check_for_save("look_left", self.app.pose_reader.read(), OP.load_poses())
        self.assertTrue(ok, why)


class TestPlanMove(PoseBase):
    def test_plan_no_motor(self):
        self.at(LOOK)
        r = CW.pose_plan(self.web, "look_left")
        self.assertTrue(r.get("ok"), r)
        self.assertEqual(MOVES, [])
        self.assertEqual(WRITES, [])

    def test_left_to_right_refused(self):
        self.at(LEFT)
        r = CW.pose_plan(self.web, "look_right")
        self.assertIn("LOOK", r["error"])
        self.assertIsNone(self.web.move_plan)

    def test_unknown_pose_refused(self):
        self.at([100, 100, 30, 30, 90])
        self.assertIn("아님", CW.pose_plan(self.web, "look_left")["error"])

    def test_move_ok_then_save_allowed(self):
        self.at(LOOK)
        pl = CW.pose_plan(self.web, "look_left")
        r = CW.pose_move_exec(self.web, self.web.move_plan)
        self.assertTrue(r.get("ok"), r)
        self.assertEqual(len(MOVES), 1)
        self.assertEqual(MOVES[0][1], LEFT)
        self.assertIsNone(self.web.move_lock)
        self.assertTrue(pl["ok"])
        ok, why, c = OP.check_for_save("look_left", self.app.pose_reader.read(), OP.load_poses())
        self.assertTrue(ok, why)
        res = CW.save_raw(self.app, TWD.img(), [], self.info("look_left"), False, c)
        meta = json.load(open("retrain_raw/meta/%s.json" % res["name"]))
        self.assertEqual(meta["observe_mode"], "look_left")
        self.assertEqual(meta["observe_pose"], "LEFT")
        self.assertIn("captured_at", meta)
        self.assertAlmostEqual(meta["servo_actual"][0], 120.5, delta=0.3)
        self.assertEqual(CW.raw_counts_by_mode()["look_left"]["images"], 1)

    def test_move_fail_locks(self):
        CW.PM.execute_move = fake_execute(False)
        self.at(LOOK)
        CW.pose_plan(self.web, "look_left")
        r = CW.pose_move_exec(self.web, self.web.move_plan)
        self.assertIn("도착 확인 실패", r["error"])
        self.assertTrue(self.web.move_lock)
        code, j = self.call("/api/pose_plan", {"target": "look"})
        self.assertEqual(code, 409)
        self.assertIn("잠김", j["error"])

    def test_pose_changed_after_plan(self):
        self.at(LOOK)
        CW.pose_plan(self.web, "look_left")
        self.at(RIGHT)
        r = CW.pose_move_exec(self.web, self.web.move_plan)
        self.assertIn("바뀜", r["error"])
        self.assertEqual(MOVES, [])


class TestRoutes(PoseBase):
    def test_dry_refused(self):
        self.web.allow_move = False
        self.web.a.dry = True
        code, j = self.call("/api/pose_plan", {"target": "look_left"})
        self.assertEqual(code, 403)
        self.assertIn("--dry", j["error"])

    def test_move_needs_confirm_and_token(self):
        code, j = self.call("/api/pose_move", {"token": "x"})
        self.assertEqual(code, 400)
        code, j = self.call("/api/pose_move", {"token": "x", "confirm_clear": True})
        self.assertEqual(code, 409)
        self.assertEqual(MOVES, [])

    def test_save_refused_while_moving(self):
        self.web.moving = True
        code, j = self.call("/api/raw_save", dict(observe_mode="look", normal_objects={"Vita 500": 1}))
        self.assertEqual(code, 409)
        code, j = self.call("/api/pose_plan", {"target": "look"})
        self.assertEqual(code, 409)

    def test_capture_5view_refused_in_move_mode(self):
        code, j = self.call("/api/capture", {"out": "dataset_defective"})
        self.assertEqual(code, 403)


if __name__ == "__main__":
    unittest.main(verbosity=1)
