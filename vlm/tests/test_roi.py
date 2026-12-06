# -*- coding: utf-8 -*-
"""P4 ROI 필터 시험 (모터 · 카메라 없음).  cd ~/project/vlm && python3 tests/test_roi.py"""
import json
import os
import sys
import types
import unittest

sys.modules["Arm_Lib"] = types.SimpleNamespace(Arm_Device=None)
import test_wide as TWD  # noqa: E402  (가짜 I2C 버스 · 임시 폴더 Base)
sys.modules["Arm_Lib"] = types.SimpleNamespace(Arm_Device=TWD.FakeArm)
from test_wide import FakeBus, WRITES, Base, OP, CW  # noqa: E402
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import roi_filter as RF  # noqa: E402

LOOK = [90.0, 120.0, 0.0, 0.0, 90.0]
SIZE = (640, 480)
PICK = [[100, 100], [500, 100], [500, 400], [100, 400]]
LBOX = [[10, 10], [90, 10], [90, 90], [10, 90]]


class D(object):
    def __init__(self, box, name="Vita 500", conf=0.9):
        self.box, self.name, self.conf = tuple(float(v) for v in box), name, conf

    @property
    def center(self):
        return ((self.box[0] + self.box[2]) / 2, (self.box[1] + self.box[3]) / 2)


def row(box, name="Vita 500"):
    return (D(box, name), name, {"h": 100}, 0.0, 0.0, {})


class RoiBase(Base):
    def setUp(self):
        Base.setUp(self)
        self.old = RF.ROI_FILE
        RF.ROI_FILE = os.path.join(self.t, "roi_config.json")

    def tearDown(self):
        RF.ROI_FILE = self.old
        Base.tearDown(self)

    def save(self, pick=PICK, left=LBOX, right=None):
        RF.save(dict(pick=pick, left_box=left, right_box=right), SIZE, LOOK)
        return RF.Filter(RF.load())


class TestJudge(RoiBase):
    def test_save_load_roundtrip(self):
        f = self.save()
        self.assertEqual(f.rois["pick"].tolist(), [[float(x), float(y)] for x, y in PICK])
        self.assertIsNone(f.rois["right_box"])
        self.assertEqual(RF.load()["size"], SIZE)

    def test_inside_outside(self):
        f = self.save()
        self.assertTrue(f.judge((250, 200, 300, 260))["candidate"])
        j = f.judge((560, 200, 620, 260))                          # 오른쪽 밖
        self.assertFalse(j["candidate"])
        self.assertEqual(j["zone"], "outside")

    def test_boundary(self):
        f = self.save()
        self.assertTrue(f.judge((470, 200, 530, 260))["candidate"])   # 중심이 경계 위 (500)
        self.assertTrue(f.judge((490, 200, 530, 260))["candidate"])   # 중심 10 px 밖 (여유 15 px)
        self.assertFalse(f.judge((510, 200, 550, 260))["candidate"])  # 중심 30 px 밖, 겹침 0 %
        # 큰 물체: 중심은 40 px 밖이지만 bbox 의 60 % 가 안
        j = f.judge((380, 150, 580, 350))
        self.assertTrue(j["candidate"], j)

    def test_in_box_excluded_even_if_overlapping_pick(self):
        f = self.save(pick=[[0, 0], [639, 0], [639, 479], [0, 479]])
        j = f.judge((30, 30, 70, 70))
        self.assertFalse(j["candidate"])
        self.assertEqual(j["zone"], "left_box")

    def test_pick_unset_keeps_all(self):
        f = self.save(pick=None, left=None)
        self.assertTrue(f.judge((560, 200, 620, 260))["candidate"])

    def test_invalid(self):
        for bad in ([[1, 1], [50, 50]],                              # 점 2 개
                    [[0, 0], [700, 0], [700, 100]],                   # 화면 밖
                    [[0, 0], [10, 0], [10, 10]],                      # 너무 작음
                    [[100, 100], [300, 300], [300, 100], [100, 300]]):  # 교차
            with self.assertRaises(RF.RoiError):
                RF.save(dict(pick=bad), SIZE, LOOK)
        self.assertFalse(os.path.exists(RF.ROI_FILE))
        with open(RF.ROI_FILE, "w") as fh:
            fh.write("{broken")
        with self.assertRaises(RF.RoiError):
            RF.load()
        self.save()
        cfg = RF.load()
        with self.assertRaises(RF.RoiError):
            RF.check_context(cfg, (1280, 720), LOOK)                 # 해상도 불일치
        with self.assertRaises(RF.RoiError):
            RF.check_context(cfg, SIZE, [90, 115, 0, 0, 90])          # LOOK 불일치
        raw = json.load(open(RF.ROI_FILE))
        raw["observe_pose"] = "LEFT"
        json.dump(raw, open(RF.ROI_FILE, "w"))
        with self.assertRaises(RF.RoiError):
            RF.load()

    def test_history_kept(self):
        self.save()
        self.save(left=None)
        self.assertEqual(len(os.listdir(os.path.join(self.t, "roi_history"))), 1)


class TestRunCommand(RoiBase):
    def setUp(self):
        RoiBase.setUp(self)
        import run_command as RC
        self.RC = RC
        self.img = os.path.join(self.t, "obs.jpg")
        self.old_obs, self.old_img = RC.HM.observe, RC.HM.OUT_IMG
        RC.HM.OUT_IMG = self.img
        self.calls = 0

        def fake_observe(*a):
            self.calls += 1
            cv2.imwrite(self.img, np.zeros((SIZE[1], SIZE[0], 3), np.uint8))
            return [row((250, 200, 300, 260)), row((560, 200, 620, 260), "battery"), row((30, 30, 70, 70), "eraser")]
        RC.HM.observe = fake_observe

    def tearDown(self):
        self.RC.HM.observe, self.RC.HM.OUT_IMG = self.old_obs, self.old_img
        self.RC.ROI = None
        RoiBase.tearDown(self)

    def test_same_filter_first_and_reobserve_and_hold(self):
        self.save()
        self.assertEqual(self.RC.setup_roi(False, LOOK), "on")
        first = self.RC.observe_roi(None, None, None, None, None, None, None)
        again = self.RC.observe_roi(None, None, None, None, None, None, None)
        hio = self.RC.HoldIO(None, None, None, None, None, None, None)
        held = hio.observe()
        self.assertEqual([r[1] for r in first], ["Vita 500"])
        self.assertEqual([r[1] for r in again], ["Vita 500"])
        self.assertEqual([r["label"] for r in held], ["Vita 500"])
        self.assertEqual(self.calls, 3)
        self.assertEqual(WRITES, [])

    def test_unset_keeps_existing(self):
        self.assertEqual(self.RC.setup_roi(False, LOOK), "unset")
        self.assertEqual(len(self.RC.observe_roi(None, None, None, None, None, None, None)), 3)

    def test_corrupt_or_mismatch_stops(self):
        with open(RF.ROI_FILE, "w") as fh:
            fh.write("[]")
        with self.assertRaises(SystemExit):
            self.RC.setup_roi(False, LOOK)
        self.save()
        with self.assertRaises(SystemExit):
            self.RC.setup_roi(False, [90, 110, 0, 0, 90])
        self.RC.setup_roi(False, LOOK)
        cv2.imwrite(self.img, np.zeros((720, 1280, 3), np.uint8))
        self.RC.HM.observe = lambda *a: [row((250, 200, 300, 260))]
        with self.assertRaises(RF.RoiError):
            self.RC.observe_roi(None, None, None, None, None, None, None)
        self.assertEqual(self.RC.setup_roi(True, LOOK), "disabled")


class TestWeb(RoiBase):
    def setUp(self):
        RoiBase.setUp(self)
        a = types.SimpleNamespace(dry=True, conf=0.5, engine=None, yaml=None, have_normal_cube=True, cube_color="red", out="x")
        self.web = CW.App(a, None)
        self.web.cam_size = SIZE
        self.web.pose_state = dict(match="look", text="LOOK", angles=LOOK, t=__import__("time").time())

    def call(self, path, body=None):
        code, ct, b = self.web.route("POST" if body is not None else "GET", path,
                                     json.dumps(body).encode("utf-8") if body is not None else b"")
        return code, (json.loads(b.decode("utf-8")) if "json" in ct else b)

    def test_save_and_restore_after_restart(self):
        code, j = self.call("/api/roi_save", dict(size=list(SIZE), rois=dict(pick=PICK, left_box=None, right_box=None)))
        self.assertEqual(code, 200, j)
        a = types.SimpleNamespace(dry=True)
        web2 = CW.App(a, None)                                    # 웹 재실행
        web2.cam_size = SIZE
        web2.roi_reload()
        self.assertEqual(web2.roi["state"], "ok")
        self.assertEqual(web2.roi["flt"].rois["pick"].tolist(), [[float(x), float(y)] for x, y in PICK])

    def test_save_refused(self):
        code, j = self.call("/api/roi_save", dict(size=[1280, 720], rois=dict(pick=PICK)))
        self.assertEqual(code, 409)                                # 해상도 다름
        code, j = self.call("/api/roi_save", dict(size=list(SIZE), rois=dict(pick=[[1, 1], [2, 2]])))
        self.assertEqual(code, 400)
        self.web.pose_state = dict(match="look_left", text="LEFT", t=__import__("time").time())
        code, j = self.call("/api/roi_save", dict(size=list(SIZE), rois=dict(pick=PICK)))
        self.assertEqual(code, 409)                                # LOOK 아님
        self.assertFalse(os.path.exists(RF.ROI_FILE))

    def test_corrupt_shows_error_and_tags(self):
        with open(RF.ROI_FILE, "w") as fh:
            fh.write("{broken")
        self.web.roi_reload()
        self.assertEqual(self.web.roi["state"], "error")
        self.assertEqual(CW.roi_tags(self.web, [D((250, 200, 300, 260))]), ["Vita 500 0.90"])   # 판정 안 함
        self.save()
        self.web.roi_reload()
        tags = CW.roi_tags(self.web, [D((250, 200, 300, 260)), D((560, 200, 620, 260), "battery")])
        self.assertEqual(tags, ["Vita 500 0.90 [후보]", "battery 0.90 [ROI 밖-제외]"])   # 검출은 둘 다 표시


if __name__ == "__main__":
    unittest.main(verbosity=1)
