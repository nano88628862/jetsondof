# -*- coding: utf-8 -*-
"""FIRST_LOOK / SECOND_LOOK(LOOK_WIDE) 원본 촬영 시험 (모터 · 카메라 없음).  cd ~/project/vlm && python3 tests/test_wide.py"""
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import types
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
VLM = os.path.dirname(HERE)
sys.path.insert(0, VLM)
WRITES = []


def angle_to_pulse(sid, deg):
    if sid == 5:
        return int(round((3700 - 380) * deg / 270.0 + 380))
    if sid in (2, 3, 4):
        deg = 180 - deg
    return int(round((3100 - 900) * deg / 180.0 + 900))


class FakeBus(object):
    """원시 펄스 읽기만 흉내. 쓰기 레지스터(0x1D 6축 이동 등) 가 오면 기록 (모터 명령 감시)"""
    angles = [90, 120, 0, 0, 90, 30]
    fail = set()

    def __init__(self):
        self.req = None

    def write_byte_data(self, addr, reg, val):
        if 0x31 <= reg <= 0x36:
            self.req = reg - 0x30
        else:
            WRITES.append(("byte", reg))

    def write_i2c_block_data(self, addr, reg, data):
        WRITES.append(("block", reg))

    def read_word_data(self, addr, reg):
        sid = self.req
        if sid in FakeBus.fail:
            return 0
        p = angle_to_pulse(sid, FakeBus.angles[sid - 1])
        return ((p & 0xFF) << 8) | ((p >> 8) & 0xFF)


class FakeArm(object):
    def __init__(self, *a, **k):
        self.bus = FakeBus()

    def Arm_serial_servo_read(self, sid):
        return FakeBus.angles[sid - 1]

    def Arm_serial_servo_write6(self, *a):
        WRITES.append("write6")

    def Arm_serial_set_torque(self, *a):
        WRITES.append("torque")


sys.modules["dofbot_i2c"] = types.SimpleNamespace(Arm_Device=FakeArm)
EVAL = tempfile.mkdtemp()
os.environ["EVAL_DATA_ROOT"] = EVAL
import observe_poses as OP  # noqa: E402
import capture_web as CW  # noqa: E402
import vision as Vi  # noqa: E402

CLASSES = ["Vita 500", "battery", "cube", "defective item", "eraser", "paper cup", "table tennis ball"]
WIDE = [90, 120, 5, 5, 90]                       # 시험용 가짜 등록값 (실제 LOOK_WIDE 아님)


def img(seed=0):
    return np.random.RandomState(seed).randint(0, 255, (480, 640, 3)).astype(np.uint8)


class Base(unittest.TestCase):
    def setUp(self):
        self.t = tempfile.mkdtemp()
        self.cwd = os.getcwd()
        os.chdir(self.t)
        self.old_pf, self.old_hd = OP.POSE_FILE, OP.HIST_DIR
        OP.POSE_FILE, OP.HIST_DIR = os.path.join(self.t, "observe_poses.json"), os.path.join(self.t, "hist")
        FakeBus.angles, FakeBus.fail = [90, 120, 0, 0, 90, 30], set()
        del WRITES[:]
        self.app = types.SimpleNamespace(a=types.SimpleNamespace(conf=0.5, engine=None, yaml=None, have_normal_cube=True, cube_color="red"),
                                         classes=CLASSES, session="s_train", pose_reader=OP.Reader(True),
                                         look=[90, 120, 0, 0, 90], raw_last=(None, 0.0), pose_tol=3.0)

    def tearDown(self):
        OP.POSE_FILE, OP.HIST_DIR = self.old_pf, self.old_hd
        os.chdir(self.cwd)
        shutil.rmtree(self.t)

    def register(self):
        FakeBus.angles = WIDE + [30]
        OP.register_wide(self.app.pose_reader.read(), note="test")
        FakeBus.angles = [90, 120, 0, 0, 90, 30]

    def info(self, mode="look", **k):
        d = dict(observe_mode=mode, normal_objects={"Vita 500": 1},
                 defects={"missing_cap": {"count": 1, "instances": [{"visibility": "visible"}]}})
        d.update(k)
        return CW.clean_raw_info(d, True)


class TestPose(Base):
    def test_raw_pulse_reads_beyond_zero(self):
        FakeBus.angles = [90, 120, -14.1, 0, 90, 30]            # 학교에서 본 상황
        a = self.app.pose_reader.read()
        self.assertAlmostEqual(a[2], -14.1, delta=0.2)
        c = OP.classify(a, OP.load_poses())
        self.assertIsNone(c["match"])
        self.assertIn("아님", c["text"])

    def test_read_fail_refuses(self):
        FakeBus.fail = {3}
        ok, why, _ = OP.check_for_save("look", self.app.pose_reader.read(), OP.load_poses())
        self.assertFalse(ok)
        self.assertIn("읽기 실패", why)

    def test_wide_unregistered_refused(self):
        ok, why, _ = OP.check_for_save("look_wide", self.app.pose_reader.read(), OP.load_poses())
        self.assertFalse(ok)
        self.assertIn("등록되지 않음", why)

    def test_register_rules(self):
        with self.assertRaises(ValueError):
            OP.register_wide(self.app.pose_reader.read())                 # LOOK 과 같은 자세
        FakeBus.angles = [84, 95, 69, -44.8, 90, 29]                      # 손으로 맞췄던 자세 (서보4 범위 밖)
        with self.assertRaises(ValueError):
            OP.register_wide(self.app.pose_reader.read())
        r = OP.register_wide(self.app.pose_reader.read(), manual_only=True)
        self.assertFalse(r["command_reachable"])
        self.assertEqual(r["out_of_command_range"], [4])
        FakeBus.angles = WIDE + [30]
        OP.register_wide(self.app.pose_reader.read())                     # 다시 등록 -> 이전 것은 history
        self.assertEqual(len(os.listdir(OP.HIST_DIR)), 1)
        self.assertTrue(OP.load_poses()["look_wide"]["command_reachable"])
        self.assertEqual(WRITES, [])                                      # 등록은 읽기만

    def test_mode_mismatch(self):
        self.register()
        ok, why, _ = OP.check_for_save("look_wide", self.app.pose_reader.read(), OP.load_poses())
        self.assertFalse(ok)
        self.assertIn("SECOND_LOOK", why)
        FakeBus.angles = WIDE + [30]
        ok, why, c = OP.check_for_save("look_wide", self.app.pose_reader.read(), OP.load_poses())
        self.assertTrue(ok, why)
        ok, why, _ = OP.check_for_save("look", self.app.pose_reader.read(), OP.load_poses())
        self.assertFalse(ok)


class TestAmbiguity(Base):
    def test_overlap_refused_and_clean_cases(self):
        self.register()                                            # WIDE = LOOK + 5도 (서보3, 4)
        poses = OP.load_poses()
        self.assertEqual(OP.pair_margin(poses), 5)
        c = OP.classify([90, 120, 2.5, 2.5, 90], poses)            # 두 범위 모두 안
        self.assertIsNone(c["match"])
        self.assertTrue(c.get("ambiguous"))
        self.assertEqual(OP.classify([90, 119.5, 1.4, 0.5, 90], poses)["match"], "look")       # 실측 수준 오차
        self.assertEqual(OP.classify([90, 120.4, 3.6, 4.4, 90], poses)["match"], "look_wide")
        ok, why, _ = OP.check_for_save("look", [90, 120, 2.5, 2.5, 90], poses)
        self.assertFalse(ok)
        self.assertIn("모호", why)

    def test_pose_move_to_plan_only(self):
        sys.argv = ["pose_move.py", "to", "--to", "90,120,5,5,90"]
        sys.path.insert(0, os.path.join(VLM, "tools"))
        import pose_move
        pose_move.main()
        self.assertEqual(WRITES, [])
        for bad in ("90,120,5,-5,90", "90,120,5"):
            sys.argv = ["pose_move.py", "to", "--to", bad]
            with self.assertRaises(SystemExit):
                pose_move.main()


class TestSave(Base):
    def test_look_and_wide_same_scene(self):
        self.register()
        dets = [Vi.Detection(3, "defective item", 0.9, (1, 1, 100, 100))]      # AI 는 정상 비타500 을 불량으로
        r1 = CW.save_raw(self.app, img(1), dets, self.info("look", scene_id="C1"), False)
        self.assertTrue(r1.get("ok"), r1)
        self.app.raw_last = (None, 0.0)
        FakeBus.angles = WIDE + [30]
        r2 = CW.save_raw(self.app, img(2), dets, self.info("look_wide", scene_id="C1"), False)
        self.assertTrue(r2.get("ok"), r2)
        m1 = json.load(io.open("retrain_raw/meta/%s.json" % r1["name"], encoding="utf-8"))
        m2 = json.load(io.open("retrain_raw/meta/%s.json" % r2["name"], encoding="utf-8"))
        self.assertEqual((m1["observe_mode"], m2["observe_mode"]), ("look", "look_wide"))
        self.assertEqual((m1["scene_id"], m2["scene_id"], m2["split_group"]), ("C1", "C1", "C1"))
        self.assertEqual(m2["observe_pose_target"], WIDE)
        self.assertAlmostEqual(m2["servo_actual"][2], 5, delta=0.3)
        self.assertEqual(m2["normal_objects"], {"Vita 500": 1})                  # 사람 기록 그대로
        self.assertEqual(m2["model_predictions"][0]["cls"], "defective item")    # AI 는 참고로만
        self.assertEqual(m2["label_status"], "unlabeled")
        self.assertFalse(os.path.exists("retrain_raw/labels"))
        self.assertIn("yaml", m2["model"])
        c = CW.raw_counts_by_mode()
        self.assertEqual((c["look"]["images"], c["look_wide"]["images"]), (1, 1))
        self.assertEqual(c["look_wide"]["cat"].get("normal_defect_mix"), 1)
        self.assertEqual(c["look_wide"]["objects"], {"Vita 500": 1, "missing_cap": 1})

    def test_mismatch_and_fail_refused_no_file(self):
        self.register()
        r = CW.save_raw(self.app, img(), [], self.info("look_wide"), False)        # 팔은 LOOK
        self.assertIn("SECOND_LOOK", r["error"])
        FakeBus.fail = {2}
        r = CW.save_raw(self.app, img(), [], self.info("look"), False)
        self.assertIn("읽기 실패", r["error"])
        self.assertFalse(os.path.exists("retrain_raw/images"))

    def test_hidden_defect_recorded(self):
        i = self.info(defects={"stained_cube": {"count": 1, "instances": [{"visibility": "hidden"}]}})
        r = CW.save_raw(self.app, img(), [], i, False)
        m = json.load(io.open("retrain_raw/meta/%s.json" % r["name"], encoding="utf-8"))
        self.assertFalse(m["defects"]["stained_cube"]["instances"][0]["visual_evidence"])
        self.assertEqual(m["defects_hidden"], 1)
        self.assertIn("판단 불가", r["warn"])

    def test_no_overwrite_and_legacy_counted(self):
        os.makedirs("retrain_raw/meta")
        io.open("retrain_raw/meta/vita_old.json", "w", encoding="utf-8").write(u'{"normal_objects": {"Vita 500": 1}, "defects": {}}')
        names = set()
        for k in range(3):
            self.app.raw_last = (None, 0.0)
            names.add(CW.save_raw(self.app, img(10 + k), [], self.info(), False)["name"])
        self.assertEqual(len(names), 3)
        c = CW.raw_counts_by_mode()
        self.assertEqual((c["legacy"], c["look"]["images"]), (1, 4))

    def test_bad_inputs(self):
        for d in (dict(observe_mode="x"), dict(scene_id="a b")):
            with self.assertRaises(ValueError):
                self.info(**d)


class TestNoMotor(Base):
    def test_pose_move_plan_only(self):
        """pose_move.py 는 --go 없이는 모터 명령 없음 (실제 하드웨어 대신 가짜 I2C 로 확인)"""
        self.register()
        sys.argv = ["pose_move.py", "look_wide"]
        sys.path.insert(0, os.path.join(VLM, "tools"))
        import pose_move
        pose_move.main()
        self.assertEqual(WRITES, [])
        self.assertNotIn("dofbot_arm", sys.modules)

    def test_capture_web_has_no_motor_call_in_raw_path(self):
        src = io.open(os.path.join(VLM, "capture_web.py"), encoding="utf-8").read()
        a = src.index("def save_raw(")
        b = src.index("def save_snap(")
        self.assertNotIn("move_pose", src[a:b])
        self.assertNotIn("mover.", src[a:b])
        self.assertNotIn("dofbot_arm", io.open(os.path.join(VLM, "observe_poses.py"), encoding="utf-8").read().split("def read_first_look")[1].split("def load_poses")[0].replace("dofbot_arm.py", ""))


if __name__ == "__main__":
    try:
        unittest.main(verbosity=2)
    finally:
        shutil.rmtree(EVAL, ignore_errors=True)
