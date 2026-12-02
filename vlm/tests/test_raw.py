# -*- coding: utf-8 -*-
"""capture_web 재학습 원본 촬영 (라벨 없음, 간소화 UI) 시험. 모터 · 카메라 없음.  cd ~/project/vlm && python3 tests/test_raw.py"""
import io
import json
import os
import shutil
import sys
import tempfile
import types
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))


class FakeArm(object):
    pose = [89, 120, 0, 0, 90]

    def __init__(self, *a, **k):
        pass

    def Arm_serial_servo_read(self, sid):
        return FakeArm.pose[sid - 1]

    def Arm_serial_servo_write6(self, *a):
        raise AssertionError("모터 쓰기 호출됨")

    def Arm_serial_servo_write(self, *a):
        raise AssertionError("모터 쓰기 호출됨")


sys.modules["dofbot_i2c"] = types.SimpleNamespace(Arm_Device=FakeArm)
EVAL = tempfile.mkdtemp()
os.environ["EVAL_DATA_ROOT"] = EVAL
import capture_web as CW  # noqa: E402
import label_editor as LE  # noqa: E402
import testset_web as TW  # noqa: E402
import vision as Vi  # noqa: E402

CLASSES = ["Vita 500", "battery", "cube", "defective item", "eraser", "paper cup", "table tennis ball"]


def img(seed=0):
    return np.random.RandomState(seed).randint(0, 255, (480, 640, 3)).astype(np.uint8)


def mixed():
    """정상 비타500 1 + 뚜껑 없는 비타500 1 (정상 · 불량 동시)"""
    return dict(normal_objects={"Vita 500": 1},
                defects={"missing_cap": {"count": 1, "instances": [{"visibility": "visible"}]}})


class T(unittest.TestCase):
    def setUp(self):
        self.t = tempfile.mkdtemp()
        self.cwd = os.getcwd()
        os.chdir(self.t)
        self.app = types.SimpleNamespace(a=types.SimpleNamespace(conf=0.5, engine=None, have_normal_cube=False),
                                         classes=CLASSES, session="s_train", pose_reader=TW.PoseReader(True),
                                         look=[90, 120, 0, 0, 90], raw_last=(None, 0.0))
        FakeArm.pose = [89, 120, 0, 0, 90]

    def tearDown(self):
        os.chdir(self.cwd)
        shutil.rmtree(self.t)

    def test_minimal_inputs(self):
        """필수는 물체 개수 + 불량 결함 보임 뿐 (촬영 조건 · 잘림 · 구역 · 묶음 없이 저장 가능)"""
        i = CW.clean_raw_info(dict(normal_objects={"Vita 500": 1}))
        self.assertEqual((i["normal_objects"], i["defects"], i["swap_group"], i["cut_any"]), ({"Vita 500": 1}, {}, None, False))
        i = CW.clean_raw_info(mixed())
        self.assertEqual(i["defects"]["missing_cap"]["physical_class"], "vita")
        self.assertNotIn("condition", i)
        self.assertEqual(i["record_source"], "user_input")

    def test_rejects(self):
        for d in (dict(), dict(normal_objects={"cube": 1}),                     # 물체 없음 / 정상 큐브 실물 없음
                  dict(defects={"missing_cap": {"count": 1, "instances": [{"visibility": ""}]}}),
                  dict(defects={"missing_cap": {"count": 2, "instances": [{"visibility": "visible"}]}}),
                  dict(normal_objects={"Vita 500": 1}, swap_group="a b")):
            with self.assertRaises(ValueError):
                CW.clean_raw_info(d)

    def test_record_is_user_input_not_ai(self):
        """AI 가 defective item 으로 검출해도 기록은 사람이 넣은 '정상 비타500 1' 그대로. 이름에도 물체 종류 없음"""
        dets = [Vi.Detection(3, "defective item", 0.88, (10, 10, 200, 300))]
        r = CW.save_raw(self.app, img(), dets, CW.clean_raw_info(dict(normal_objects={"Vita 500": 1})), False)
        self.assertTrue(r.get("ok"), r)
        self.assertTrue(r["name"].startswith("raw_"))
        self.assertEqual(r["summary"], "비타500 1")
        m = json.load(io.open("retrain_raw/meta/%s.json" % r["name"], encoding="utf-8"))
        self.assertEqual((m["normal_objects"], m["defects"]), ({"Vita 500": 1}, {}))
        self.assertEqual(m["model_predictions"][0]["cls"], "defective item")      # 예측은 따로 기록만
        self.assertEqual(m["label_status"], "unlabeled")
        self.assertFalse(os.path.exists("retrain_raw/labels"))

    def test_mixed_and_counts(self):
        CW.save_raw(self.app, img(1), [], CW.clean_raw_info(mixed()), False)
        self.app.raw_last = (None, 0.0)
        CW.save_raw(self.app, img(2), [], CW.clean_raw_info(dict(normal_objects={"Vita 500": 1, "eraser": 1})), False)
        c, total = CW.raw_counts()
        self.assertEqual((total, c["Vita 500"], c["missing_cap"], c["eraser"]), (2, 2, 1, 1))

    def test_dup_and_look(self):
        r = CW.save_raw(self.app, img(), [], CW.clean_raw_info(mixed()), False)
        self.assertTrue(r.get("ok"))
        self.assertIn("너무 빠름", CW.save_raw(self.app, img(), [], CW.clean_raw_info(mixed()), False)["error"])
        self.app.raw_last = (self.app.raw_last[0], 0.0)
        self.assertIn("같은 장면", CW.save_raw(self.app, img(), [], CW.clean_raw_info(mixed()), False)["error"])
        self.assertTrue(CW.save_raw(self.app, img(), [], CW.clean_raw_info(mixed()), True).get("ok"))
        FakeArm.pose = [76, 120, 47, 0, 90]
        self.app.raw_last = (None, 0.0)
        self.assertIn("LOOK", CW.save_raw(self.app, img(5), [], CW.clean_raw_info(mixed()), False)["error"])

    def test_raw_dest_not_eval(self):
        old = CW.RAW_OUT
        CW.RAW_OUT = os.path.join(LE.EVAL_ROOT, "x")
        try:
            with self.assertRaises(ValueError):
                CW.save_raw(self.app, img(), [], CW.clean_raw_info(mixed()), False)
        finally:
            CW.RAW_OUT = old

    def test_review_raw_starts_empty(self):
        r = CW.save_raw(self.app, img(), [Vi.Detection(3, "defective item", 0.9, (1, 1, 50, 50))],
                        CW.clean_raw_info(mixed()), False)
        app = CW.App(types.SimpleNamespace(out="dataset_defective"), None)
        app.classes = CLASSES
        res, code = app.review_saved(dict(out="retrain_raw", name=r["name"]))
        self.assertEqual(code, 200)
        s = app.snaps.get(res["sid"])
        self.assertEqual(s["dets"], [])                                      # YOLO 예측으로 미리 채우지 않음
        self.assertEqual(s["extra"]["source_meta"]["defects"]["missing_cap"]["count"], 1)


if __name__ == "__main__":
    try:
        unittest.main(verbosity=2)
    finally:
        shutil.rmtree(EVAL, ignore_errors=True)
