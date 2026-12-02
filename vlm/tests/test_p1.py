# -*- coding: utf-8 -*-
"""P1 단위 테스트 (카메라 · 모터 · TensorRT 없이).  cd ~/project/vlm && python3 tests/test_p1.py"""
import io
import json
import os
import shutil
import sys
import tempfile
import types
import unittest
import zipfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
VLM = os.path.dirname(HERE)
sys.path.insert(0, VLM)
sys.path.insert(0, os.path.join(VLM, "tools"))

# 모터 쓰기를 감시하는 가짜 I2C 드라이버 (dofbot_i2c 대신)
CALLS = []


class FakeArm(object):
    def __init__(self, *a, **k):
        CALLS.append("init")

    def Arm_serial_servo_read(self, sid):
        CALLS.append("read%d" % sid)
        return [90, 120, 0, 0, 90][sid - 1]

    def Arm_serial_servo_write6(self, *a):
        CALLS.append("WRITE6")
        raise AssertionError("모터 쓰기 호출됨")

    def Arm_serial_servo_write(self, *a):
        CALLS.append("WRITE")
        raise AssertionError("모터 쓰기 호출됨")

    def Arm_serial_set_torque(self, *a):
        CALLS.append("TORQUE")
        raise AssertionError("토크 변경 호출됨")


sys.modules["dofbot_i2c"] = types.SimpleNamespace(Arm_Device=FakeArm)
EVAL_TMP = tempfile.mkdtemp()
os.environ["EVAL_DATA_ROOT"] = EVAL_TMP               # 진짜 ~/project/datasets 를 건드리지 않음

import label_editor as LE  # noqa: E402

CLASSES = ["Vita 500", "battery", "cube", "defective item", "eraser", "paper cup", "table tennis ball"]


def img():
    rng = np.random.RandomState(0)
    return rng.randint(0, 255, (480, 640, 3)).astype(np.uint8)


def box(cls, x1=10, y1=10, x2=60, y2=70, state="ok", **k):
    d = dict(x1=x1, y1=y1, x2=x2, y2=y2, cls=cls, state=state, src="model", orig_cls=cls, conf=0.9)
    d.update(k)
    return d


class TestEditor(unittest.TestCase):
    def setUp(self):
        self.t = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.t)

    def test_pending_rejected(self):
        _, e = LE.validate_boxes([box("battery", state="pending")], CLASSES, 640, 480, False)
        self.assertTrue(any("확인" in x for x in e))

    def test_bad_class_tiny_box(self):
        _, e = LE.validate_boxes([box("dog"), box("battery", x2=12, y2=12)], CLASSES, 640, 480, False)
        self.assertEqual(len(e), 2)

    def test_background_needs_confirm(self):
        _, e = LE.validate_boxes([], CLASSES, 640, 480, False)
        self.assertTrue(e)
        b, e = LE.validate_boxes([], CLASSES, 640, 480, True)
        self.assertEqual((b, e), ([], []))

    def test_clamp_and_swap(self):
        b, e = LE.validate_boxes([box("eraser", x1=700, y1=-5, x2=600, y2=40)], CLASSES, 640, 480, False)
        self.assertEqual(e, [])
        self.assertEqual((b[0]["x1"], b[0]["x2"], b[0]["y1"]), (600, 640, 0))

    def test_defect_fields(self):
        b, e = LE.validate_boxes([box("defective item", defect_type="stained_cube", visibility="hidden")],
                                 CLASSES, 640, 480, False)
        self.assertEqual(e, [])
        self.assertEqual((b[0]["physical_class"], b[0]["quality"], b[0]["visibility"]), ("cube", "defective", "hidden"))
        _, e = LE.validate_boxes([box("defective item", defect_type="rust")], CLASSES, 640, 480, False)
        self.assertTrue(e)

    def test_each_box_keeps_own_class(self):
        """예전 버그: 모든 박스가 한 클래스로 저장됨 -> 박스마다 자기 클래스 id"""
        bs, _ = LE.validate_boxes([box("battery"), box("eraser", 100, 100, 160, 150), box("cube", 300, 200, 360, 260)],
                                  CLASSES, 640, 480, False)
        name, n = LE.save_reviewed(self.t, "rv", img(), bs, CLASSES, [], {})
        ids = [int(l.split()[0]) for l in open(os.path.join(self.t, "labels", name + ".txt"))]
        self.assertEqual(ids, [1, 4, 2])
        m = json.load(io.open(os.path.join(self.t, "meta", name + ".json"), encoding="utf-8"))
        self.assertTrue(m["reviewed"])

    def test_no_overwrite(self):
        names = {LE.save_reviewed(self.t, "rv", img(), [], CLASSES, [], {})[0] for _ in range(5)}
        self.assertEqual(len(names), 5)
        with self.assertRaises(FileExistsError):
            LE._excl_write(os.path.join(self.t, "images", sorted(names)[0] + ".jpg"), b"x")

    def test_original_image_unchanged(self):
        g = np.tile(np.linspace(0, 255, 640, dtype=np.float32), (480, 1))       # 매끈한 그림 (JPEG 손실 작음)
        a = np.dstack([g, g[::-1], np.full_like(g, 128)]).astype(np.uint8)
        bs, _ = LE.validate_boxes([box("battery")], CLASSES, 640, 480, False)
        name, _ = LE.save_reviewed(self.t, "rv", a, bs, CLASSES, [], {})
        import cv2
        b = cv2.imread(os.path.join(self.t, "images", name + ".jpg"))
        p = cv2.imread(os.path.join(self.t, "preview", name + ".jpg"))
        self.assertLess(np.abs(b.astype(int) - a.astype(int)).mean(), 12)          # JPEG 손실 정도만
        self.assertGreater(np.abs(p.astype(int) - b.astype(int)).max(), 100)       # 박스는 preview 에만

    def test_http_flow_background_flag(self):
        snaps = LE.Snapshots()
        sid = snaps.put(img(), [dict(cls="battery", conf=0.4, x1=1, y1=1, x2=50, y2=50)])
        h = lambda body: LE.handle("POST", "/edit/save", json.dumps(body).encode(), snaps, CLASSES, self.t,
                                   lambda b: "rv", lambda s: {}, 0.25)
        code, _, data = h(dict(sid=sid, boxes=[], background=False))
        self.assertEqual(code, 400)
        code, _, data = h(dict(sid=sid, boxes=[], background=True))
        self.assertEqual(code, 200)
        r = json.loads(data.decode())
        m = json.load(io.open(os.path.join(self.t, "meta", r["name"] + ".json"), encoding="utf-8"))
        self.assertTrue(m["background_but_model_detected"])
        code, _, _ = h(dict(sid=sid, boxes=[box("battery")], background=True))
        self.assertEqual(code, 400)


class TestCaptureWebLegacy(unittest.TestCase):
    def test_save_snap_fixed(self):
        import capture_web as CW
        import vision as Vi
        t = tempfile.mkdtemp()
        old = CW.RETRAIN_OUT
        CW.RETRAIN_OUT = t
        try:
            app = types.SimpleNamespace(classes=CLASSES, last=(img(), [Vi.Detection(1, "battery", 0.9, (1, 1, 40, 40)),
                                                                       Vi.Detection(4, "eraser", 0.8, (100, 100, 150, 150))]))
            name, n = CW.save_snap(app, "cube")            # 예전엔 둘 다 cube(2) 로 저장됐음
            ids = [int(l.split()[0]) for l in open(os.path.join(t, "labels", name + ".txt"))]
            self.assertEqual(ids, [1, 4])
            with self.assertRaises(RuntimeError):
                CW.save_snap(app, CW.BACKGROUND)          # 검출이 있는데 배경 -> 거부
        finally:
            CW.RETRAIN_OUT = old
            shutil.rmtree(t)
        self.assertNotIn("WRITE6", CALLS)


class TestTestsetWeb(unittest.TestCase):
    def setUp(self):
        import testset_web as TW
        self.TW = TW
        self.t = LE.EVAL_ROOT
        self.st = TW.Store(self.t, "test", "look_t", dict(engine="e", classes=CLASSES))
        self.app = TW.App(types.SimpleNamespace(have_normal_cube=False), self.st, [90, 120, 0, 0, 90], None)

    def tearDown(self):
        shutil.rmtree(os.path.join(self.t, "look_t"), ignore_errors=True)

    def test_no_motor_module(self):
        src = io.open(os.path.join(VLM, "testset_web.py"), encoding="utf-8").read()
        self.assertNotIn("import dofbot_arm", src)
        self.assertNotIn("servo_write", src)
        r = self.TW.PoseReader(True)
        self.assertEqual(r.read(), [90.0, 120.0, 0.0, 0.0, 90.0])
        self.assertFalse([c for c in CALLS if c in ("WRITE6", "WRITE", "TORQUE")])

    def test_pose_status(self):
        self.assertTrue(self.TW.pose_status([90, 121, 0, 0, 90], [90, 120, 0, 0, 90])["ok"])
        self.assertFalse(self.TW.pose_status([90, 100, 0, 0, 90], [90, 120, 0, 0, 90])["ok"])
        self.assertIsNone(self.TW.pose_status(None, [90, 120, 0, 0, 90])["ok"])
        self.assertFalse(self.TW.pose_status([76, None, 46, None, 90], [90, 120, 0, 0, 90])["ok"])   # 실제로 읽힌 값
        self.assertIsNone(self.TW.pose_status([90, None, 0, None, 90], [90, 120, 0, 0, 90])["ok"])

    def test_read_look_from_source(self):
        self.assertEqual(self.TW.read_look(), [90.0, 120.0, 0.0, 0.0, 90.0])

    def test_clean_info(self):
        ok = self.app.clean_info(dict(condition="battery_eraser", normal_objects={"battery": 1, "eraser": 1}))
        self.assertEqual(ok["normal_objects"], {"battery": 1, "eraser": 1})
        self.assertEqual(ok["object_positions"], {"battery": [None], "eraser": [None]})     # 구역은 선택
        sc = lambda vis, pos=None, n=1: {"stained_cube": {"count": n, "instances": [{"visibility": vis, "position": pos}] * n}}
        for bad in (dict(condition="pos_single", normal_objects={"cube": 1}),          # 정상 큐브 실물 없음
                    dict(condition="background", normal_objects={"battery": 1}),
                    dict(condition="pos_single"),
                    dict(condition="nope", normal_objects={"battery": 1}),
                    dict(condition="defect_mixed", defects=sc("x")),
                    dict(condition="defect_mixed", defects=sc("hidden", "P9")),                # 없는 구역
                    dict(condition="defect_mixed", defects={"stained_cube": {"count": 2, "instances": [{"visibility": "hidden"}]}}),
                    dict(condition="pos_single", normal_objects={"battery": 1}, object_positions={"battery": ["P1", "P2"]})):
            with self.assertRaises(ValueError):
                self.app.clean_info(bad)
        d = self.app.clean_info(dict(condition="defect_mixed", normal_objects={"battery": 2},
                                     object_positions={"battery": ["P3", ""]}, defects=sc("hidden", "P1")))
        self.assertEqual(d["defects"]["stained_cube"]["instances"], [{"visibility": "hidden", "position": "P1"}])
        self.assertEqual(d["object_positions"]["battery"], ["P3", None])
        self.assertEqual(d["positions"], ["P1", "P3"])
        self.assertIn("로봇 좌표", d["positions_note"])

    def test_save_dup_and_burst(self):
        info = self.app.clean_info(dict(condition="pos_single", normal_objects={"battery": 1},
                                        object_positions={"battery": ["P2"]}))
        self.assertEqual(info["positions"], ["P2"])
        a = img()
        n1 = self.st.save_one(a, a, [], info)
        self.assertIsNotNone(self.st.check_dup(a, False))          # 1초 이내
        self.st.last_t -= 5
        self.assertIn("같은 장면", self.st.check_dup(a, False))
        self.assertIsNone(self.st.check_dup(a, True))
        self.assertIsNone(self.st.check_dup(255 - a, False))
        m = json.load(io.open(os.path.join(self.st.dir, "meta", n1 + ".json"), encoding="utf-8"))
        self.assertEqual((m["split"], m["label_status"], m["synthetic"]), ("test", "unlabeled", False))
        self.assertIn("test", m["session"])
        fr = [(img(), [], 1.0 + i * 0.1) for i in range(5)]
        b = self.st.save_burst(fr, info)
        bj = json.load(io.open(os.path.join(self.st.dir, "bursts", b, "burst.json"), encoding="utf-8"))
        self.assertEqual(bj["n_frames"], 5)
        c, total, nb = self.st.counts()
        self.assertEqual((total, nb, c.get("pos_single")), (1, 1, 1))


    def test_human_label_flow(self):
        """평가용 정답: 모델 박스를 미리 채우지 않고, 사람이 그린 박스만 split 폴더에 저장. 덮어쓰기 없음"""
        info = self.app.clean_info(dict(condition="pos_single", normal_objects={"battery": 1}))
        a = img()
        name = self.st.save_one(a, a, [types.SimpleNamespace(name="eraser", conf=0.9, box=(1, 1, 50, 50))], info)
        sid = self.app.open_label(name)
        code, _, data = self.app.route("GET", "/edit/snap/" + sid, b"")
        r = json.loads(data.decode())
        self.assertEqual((r["dets"], r["prefill"], r["model_n"]), ([], False, 1))     # 모델 박스 숨김
        body = json.dumps(dict(sid=sid, boxes=[box("battery", src="user")])).encode()
        code, _, data = self.app.route("POST", "/edit/save", body)
        self.assertEqual(code, 200, data)
        ids = [l.split()[0] for l in open(os.path.join(self.st.dir, "labels", name + ".txt"))]
        self.assertEqual(ids, ["1"])
        lm = json.load(io.open(os.path.join(self.st.dir, "labels_meta", name + ".json"), encoding="utf-8"))
        self.assertEqual((lm["label_status"], lm["prefilled_from_model"]), ("human_labeled", False))
        with self.assertRaises(ValueError):
            self.app.open_label(name)                      # 이미 라벨 있음
        self.assertEqual([i["labeled"] for i in self.app.recent()], [True])


class TestDestGuards(unittest.TestCase):
    def test_guards(self):
        with self.assertRaises(ValueError):
            LE.assert_train_dest(os.path.join(LE.EVAL_ROOT, "x"))          # 학습 데이터를 평가 폴더에
        LE.assert_train_dest(tempfile.gettempdir())
        LE.assert_eval_dest(os.path.join(LE.EVAL_ROOT, "look_v1", "test"))
        LE.assert_eval_dest(os.path.join(LE.EVAL_ROOT, "look_v1", "val"))
        for bad in (os.path.join(LE.EVAL_ROOT, "look_v1", "train"), os.path.join(LE.EVAL_ROOT, "look_v1"),
                    os.path.join(VLM, "retrain_data"), os.path.join(LE.EVAL_ROOT, "a", "test", "x")):
            with self.assertRaises(ValueError):
                LE.assert_eval_dest(bad)
        with self.assertRaises(ValueError):
            LE.save_reviewed(os.path.join(LE.EVAL_ROOT, "look_v1", "test"), "rv", img(), [], CLASSES, [], {})
        with self.assertRaises(ValueError):
            LE.save_labels_existing(tempfile.gettempdir(), "x", (480, 640), [], CLASSES, {})


class TestReviewSaved(unittest.TestCase):
    """capture_web: 자동 촬영 사진(예전 클래스 id) 검수 -> retrain_data 에 새 사본, 원본 보존"""

    def test_review_copy(self):
        import capture_web as CW
        import cv2
        t = tempfile.mkdtemp()
        cwd, old = os.getcwd(), CW.RETRAIN_OUT
        os.chdir(t)
        try:
            CW.RETRAIN_OUT = "retrain_data"
            for sub in ("images", "labels"):
                os.makedirs(os.path.join("dataset_defective", sub))
            cv2.imwrite("dataset_defective/images/d1.jpg", img())
            io.open("dataset_defective/classes.txt", "w").write(u"defective\n")
            io.open("dataset_defective/labels/d1.txt", "w").write(u"0 0.5 0.5 0.2 0.2\n")
            app = CW.App(types.SimpleNamespace(out="dataset_defective"), None)
            app.classes = CLASSES
            r, code = app.review_saved(dict(out="dataset_defective", name="d1"))
            self.assertEqual(code, 200)
            s = app.snaps.get(r["sid"])
            self.assertEqual((s["dets"][0]["cls"], s["dets"][0]["orig_cls"]), ("defective item", "defective"))
            b = dict(s["dets"][0], state="ok", src="model", defect_type="dented_cup", visibility="visible")
            code, _, data = LE.handle("POST", "/edit/save", json.dumps(dict(sid=r["sid"], boxes=[b])).encode(),
                                      app.snaps, CLASSES, "retrain_data", lambda x: "rv", lambda s: dict(s["extra"]), 0.25)
            self.assertEqual(code, 200, data)
            new = json.loads(data.decode())["name"]
            self.assertEqual(open("retrain_data/labels/%s.txt" % new).read().split()[0], "3")   # defective item = 3
            self.assertEqual(open("dataset_defective/labels/d1.txt").read(), "0 0.5 0.5 0.2 0.2\n")  # 원본 그대로
            m = json.load(io.open("retrain_data/meta/%s.json" % new, encoding="utf-8"))
            self.assertEqual((m["source_folder"], m["source_image"], m["purpose"]), ("dataset_defective", "d1.jpg", "train"))
            # 예전 retrain_data 사진 검수 -> 원본 meta 에 superseded_by
            r2, _ = app.review_saved(dict(out="retrain_data", name=new))
            s2 = app.snaps.get(r2["sid"])
            b2 = dict(s2["dets"][0], state="ok", src="model")
            code, _, data = LE.handle("POST", "/edit/save", json.dumps(dict(sid=r2["sid"], boxes=[b2])).encode(),
                                      app.snaps, CLASSES, "retrain_data", lambda x: "rv", lambda s: dict(s["extra"]), 0.25)
            self.assertEqual(code, 200, data)
            m1 = json.load(io.open("retrain_data/meta/%s.json" % new, encoding="utf-8"))
            self.assertEqual(m1["superseded_by"], json.loads(data.decode())["name"])
            self.assertEqual(app.review_saved(dict(out="../etc", name="x"))[1], 400)
        finally:
            os.chdir(cwd)
            CW.RETRAIN_OUT = old
            shutil.rmtree(t)


class TestDatasetTool(unittest.TestCase):
    def setUp(self):
        import dataset_tool as DT
        self.DT = DT
        self.t = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.t)

    def test_import_cvat(self):
        d = os.path.join(self.t, "test")
        os.makedirs(os.path.join(d, "images"))
        os.makedirs(os.path.join(d, "meta"))
        open(os.path.join(d, "images", "a.jpg"), "wb").write(b"x")
        json.dump(dict(defects={"stained_cube": {"count": 1, "instances": [{"visibility": "hidden"}]}}, normal_objects={"battery": 1}),
                  open(os.path.join(d, "meta", "a.json"), "w"))
        xml = """<annotations><image id="0" name="a.jpg" width="640" height="480">
<box label="battery" xtl="10" ytl="20" xbr="110" ybr="220" occluded="0"></box>
<box label="defective item" xtl="300" ytl="200" xbr="360" ybr="260" occluded="0">
<attribute name="defect_type">stained_cube</attribute><attribute name="visibility">hidden</attribute></box>
</image></annotations>"""
        zp = os.path.join(self.t, "e.zip")
        with zipfile.ZipFile(zp, "w") as z:
            z.writestr("annotations.xml", xml)
        self.DT.cmd_import_cvat(d, zp)
        ls = [l.split()[0] for l in open(os.path.join(d, "labels", "a.txt"))]
        self.assertEqual(ls, ["1", "3"])
        m = json.load(open(os.path.join(d, "labels_meta", "a.json")))
        self.assertEqual(m["objects"][1]["physical_class"], "cube")
        before = open(os.path.join(d, "labels", "a.txt")).read()
        self.DT.cmd_import_cvat(d, zp)                         # 두 번째: 이미 라벨 있으면 건너뜀 (덮어쓰지 않음)
        self.assertEqual(open(os.path.join(d, "labels", "a.txt")).read(), before)

    def test_zip_slip_blocked(self):
        zp = os.path.join(self.t, "evil.zip")
        with zipfile.ZipFile(zp, "w") as z:
            z.writestr("../../evil.txt", "x")
        with self.assertRaises(SystemExit):
            self.DT.safe_extract(zp, os.path.join(self.t, "out"))
        self.assertFalse(os.path.exists(os.path.join(self.t, "..", "evil.txt")))

    def test_names_order(self):
        self.assertEqual(self.DT.read_names(), CLASSES)


if __name__ == "__main__":
    try:
        unittest.main(verbosity=2)
    finally:
        shutil.rmtree(EVAL_TMP, ignore_errors=True)
