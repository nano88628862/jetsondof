# -*- coding: utf-8 -*-
"""P5 VLM Inspector 시험 (모터 · 카메라 · 실제 서버 없음).  cd ~/project/vlm && python3 tests/test_p5.py"""
import json
import os
import sys
import time
import types
import unittest

sys.modules["Arm_Lib"] = types.SimpleNamespace(Arm_Device=None)
import test_wide as TWD  # noqa: E402
sys.modules["Arm_Lib"] = types.SimpleNamespace(Arm_Device=TWD.FakeArm)
from test_wide import WRITES, OP, CW  # noqa: E402
import numpy as np  # noqa: E402
import requests  # noqa: E402
import inspector as IN  # noqa: E402
import homography_move as HM  # noqa: E402
import roi_filter as RF  # noqa: E402
from test_roi import RoiBase, D, row, PICK, LBOX, SIZE, LOOK  # noqa: E402

GOOD = {"physical_class": "table tennis ball", "quality": "defective", "defect_kind": "dent_ball", "judgeable": True,
        "reason": "공 한쪽이 눌려 있음"}


class Resp(object):
    def __init__(self, code, body):
        self.status_code, self.body = code, body

    def json(self):
        if isinstance(self.body, Exception):
            raise self.body
        return self.body


def fake_post(result=None, code=200, exc=None, body=None):
    calls = []

    def post(url, json=None, timeout=None):
        calls.append((url, timeout))
        if exc:
            raise exc
        return Resp(code, body if body is not None else {"result": result, "raw": "x", "latency_s": 1.2, "model": "gemma3:4b"})
    post.calls = calls
    return post


def img():
    return np.random.RandomState(1).randint(0, 255, (480, 640, 3)).astype(np.uint8)


class TestCheck(unittest.TestCase):
    def test_valid(self):
        r, p = IN.check_result(GOOD)
        self.assertIsNone(p)
        self.assertTrue(r["ok"])
        r, p = IN.check_result(dict(GOOD, physical_class="Vita 500", quality="normal", defect_kind="none"))
        self.assertTrue(r["ok"])

    def test_contradictions_blocked(self):
        for bad in (dict(GOOD, quality="normal"),                                  # 정상 + 불량 유형
                    dict(GOOD, defect_kind="none"),                                # 불량 + none
                    dict(GOOD, physical_class="paper cup"),                        # dent_ball 인데 컵
                    dict(GOOD, defect_kind="stain_cube"),                          # 공에 큐브 얼룩
                    dict(GOOD, judgeable=False),                                   # 판단 불가인데 불량
                    dict(GOOD, quality="unknown"),                                 # unknown + 유형
                    dict(GOOD, physical_class="unknown")):
            r, p = IN.check_result(bad)
            self.assertEqual(p, "모순", bad)
            self.assertEqual((r["quality"], r["defect_kind"], r["ok"]), ("unknown", "unknown", False))

    def test_bad_fields(self):
        for bad in ([], "x", dict(GOOD, quality="broken"), dict(GOOD, defect_kind="crack"), dict(GOOD, judgeable="yes"),
                    {k: v for k, v in GOOD.items() if k != "reason"}):
            r, p = IN.check_result(bad)
            self.assertFalse(r["ok"])
            self.assertEqual(r["quality"], "unknown")


class TestInspect(unittest.TestCase):
    def test_ok(self):
        post = fake_post(GOOD)
        r = IN.inspect(img(), (100, 100, 160, 160), post=post)
        self.assertTrue(r["ok"])
        self.assertEqual(r["defect_kind"], "dent_ball")
        self.assertTrue(post.calls[0][0].endswith("/inspect"))
        self.assertEqual(len(post.calls), 1)                        # 재요청 없음

    def test_failures_are_unknown(self):
        cases = [fake_post(exc=requests.exceptions.Timeout()), fake_post(exc=requests.exceptions.ConnectionError()),
                 fake_post(code=500, body={"error": "Ollama"}), fake_post(body=ValueError("not json")),
                 fake_post(body={"result": None, "error": "JSON 해석 실패"}), fake_post({"physical_class": "dog"})]
        for post in cases:
            r = IN.inspect(img(), (100, 100, 160, 160), post=post)
            self.assertFalse(r["ok"])
            self.assertEqual((r["physical_class"], r["quality"], r["defect_kind"]), ("unknown", "unknown", "unknown"))
            self.assertTrue(r["reason"])

    def test_crop(self):
        im, cb = IN.crop(img(), (300, 200, 340, 300))
        a, b, c, d = cb
        self.assertTrue(a <= 300 - 20 and c >= 340 + 20 and b <= 200 - 20 and d >= 300 + 20)  # 여유 포함
        self.assertEqual(im.shape[:2], (d - b, c - a))
        im, cb = IN.crop(img(), (630, 470, 639, 479))                # 가장자리 · 작은 물체: 프레임 안으로 잘림
        self.assertTrue(cb[2] <= 640 and cb[3] <= 480)
        r = IN.inspect(img(), (600, 400, 900, 700), post=fake_post(GOOD))   # 해상도 불일치 의심
        self.assertFalse(r["ok"])
        self.assertIn("밖", r["reason"])


class TestFuse(unittest.TestCase):
    def test_not_checked(self):
        f = IN.fuse("defective item", "ball", "defective item:ball")
        self.assertEqual((f["inspection_status"], f["physical_class"], f["quality"], f["grasp_profile"]),
                         ("not_checked", "table tennis ball", "defective", "defective item:ball"))
        f = IN.fuse("Vita 500", None, "Vita 500")
        self.assertEqual((f["inspection_status"], f["quality"], f["defect_kind"]), ("not_checked", "normal", "none"))

    def test_agreed(self):
        v, _ = IN.check_result(GOOD)
        f = IN.fuse("defective item", "ball", "defective item:ball", v)
        self.assertEqual((f["inspection_status"], f["defect_kind"], f["grasp_profile"]), ("agreed", "dent_ball", "defective item:ball"))
        v, _ = IN.check_result(dict(physical_class="Vita 500", quality="defective", defect_kind="no_cap_vita", judgeable=True, reason="r"))
        f = IN.fuse("defective item", "vita", "defective item:vita", v)
        self.assertEqual((f["inspection_status"], f["defect_kind"], f["grasp_profile"]), ("agreed", "no_cap_vita", "defective item:vita"))

    def test_conflict_no_profile(self):
        v, _ = IN.check_result(dict(physical_class="cube", quality="defective", defect_kind="stain_cube", judgeable=True, reason="r"))
        f = IN.fuse("defective item", "ball", "defective item:ball", v)            # 규칙 ball, VLM cube (실제 사례)
        self.assertEqual((f["inspection_status"], f["grasp_profile"], f["physical_class"]), ("conflict", None, "unknown"))
        self.assertEqual(f["vlm"]["defect_kind"], "stain_cube")                    # VLM 원본 보존
        v, _ = IN.check_result(dict(physical_class="Vita 500", quality="defective", defect_kind="label_damage_vita", judgeable=True, reason="r"))
        f = IN.fuse("Vita 500", None, "Vita 500", v)                               # YOLO 정상, VLM 불량
        self.assertEqual((f["inspection_status"], f["grasp_profile"]), ("conflict", None))

    def test_unknown(self):
        f = IN.fuse("defective item", "cup", "defective item:cup", IN.unknown("시간 초과"))
        self.assertEqual((f["inspection_status"], f["grasp_profile"]), ("unknown", "defective item:cup"))

    def test_policy(self):
        self.assertFalse(IN.need_vlm("defective item", "off"))
        self.assertTrue(IN.need_vlm("defective item", "auto"))
        self.assertFalse(IN.need_vlm("Vita 500", "auto", u"비타500을 들어서 멈춰"))
        self.assertTrue(IN.need_vlm("Vita 500", "auto", u"불량 비타500 을 왼쪽에"))
        self.assertTrue(IN.need_vlm("Vita 500", "all"))


class TestMappingInheritance(unittest.TestCase):
    def setUp(self):
        store, _ = HM.load_params(HM.PARAMS_FILE)                    # 실제 grasp_params.json (읽기만)
        self.a = types.SimpleNamespace(store=store, **{"cli_" + k: None for k in HM.PARAM_KEYS})

    def test_five_kinds(self):
        self.assertEqual(set(IN.KIND_CLASS), {"no_cap_vita", "label_damage_vita", "dent_ball", "dent_cup", "stain_cube"})
        self.assertEqual(set(IN.KIND_PROFILE), set(IN.KIND_CLASS))
        self.assertEqual(set(IN.LEGACY_KIND.values()) - {"unknown"}, set(IN.KIND_CLASS))
        for k, prof in IN.KIND_PROFILE.items():
            self.assertEqual(IN.PROFILE_PARENT[prof], IN.KIND_CLASS[k])

    def test_existing_three_profiles_kept(self):
        for sub, parent in (("ball", "table tennis ball"), ("vita", "Vita 500"), ("cup", "paper cup")):
            self.assertEqual(HM.DEFECT_PARENT[sub], parent)
            self.assertEqual(IN.profile_params("defective item:" + sub, self.a), HM.params_for("defective item:" + sub, self.a))
        self.assertEqual(HM.defect_subtype(40, 0.5), "vita")
        self.assertEqual(HM.defect_subtype(40, 0.0), "ball")
        self.assertEqual(HM.defect_subtype(70, 0.0), "cup")

    def test_inherits_normal(self):
        for prof, parent in IN.PROFILE_PARENT.items():
            p, q = IN.profile_params(prof, self.a), HM.params_for(parent, self.a)
            own = self.a.store.get(HM._key(prof), {})
            for k in HM.PARAM_KEYS:
                self.assertEqual(p[k], own.get(k, q[k]), (prof, k))        # 정상품 값 + 불량 전용 값만 다름
        vita = IN.profile_params("defective item:vita", self.a)
        own = self.a.store.get(HM._key("defective item:vita"), {})              # 기존 vita 전용 값 (팀원이 조정, 숫자 고정 안 함)
        self.assertTrue(own)
        for k, v in own.items():
            self.assertEqual(vita[k], v)
        self.assertEqual(vita["h"], HM.params_for("Vita 500", self.a)["h"])
        self.assertEqual(IN.profile_params("defective item:cube", self.a), HM.params_for("cube", self.a))

    def test_cli_still_wins(self):
        self.a.cli_grip_close = 99.0
        self.assertEqual(IN.profile_params("defective item:cube", self.a)["grip_close"], 99.0)


class TestCache(unittest.TestCase):
    def test_reuse_only_same(self):
        yy, xx = np.mgrid[0:480, 0:640]                                  # 실제 사진처럼 부드러운 영상
        im = np.dstack([(xx * 0.3) % 255, (yy * 0.4) % 255, ((xx + yy) * 0.2) % 255]).astype(np.uint8)
        c = IN.Cache()
        v, _ = IN.check_result(GOOD)
        c.put(im, (100, 100, 160, 160), "defective item", "ball", v)
        self.assertTrue(c.get(im, (102, 101, 161, 161), "defective item", "ball")["cached"])
        self.assertIsNone(c.get(im, (200, 200, 260, 260), "defective item", "ball"))       # 위치 바뀜
        self.assertIsNone(c.get(im, (100, 100, 160, 160), "defective item", "cup"))        # 규칙 유형 바뀜
        im2 = im.copy()
        im2[100:160, 100:160] = 0
        self.assertIsNone(c.get(im2, (100, 100, 160, 160), "defective item", "ball"))      # 모습 바뀜
        c2 = IN.Cache()
        c2.put(im, (100, 100, 160, 160), "defective item", "ball", IN.unknown("x"))
        self.assertIsNone(c2.get(im, (100, 100, 160, 160), "defective item", "ball"))      # unknown 은 저장 안 함


class TestRunCommandScene(RoiBase):
    def setUp(self):
        RoiBase.setUp(self)
        import run_command as RC
        self.RC = RC
        self.old = (RC.HM.observe, RC.HM.OUT_IMG, IN.inspect, IN.LOG_FILE)
        self.calls = []
        IN.LOG_FILE = os.path.join(self.t, "inspect.jsonl")

        def fake_inspect(im, box, tag=None, **k):
            self.calls.append(tuple(box))
            r, _ = IN.check_result(GOOD)
            r.update(latency_s=1.0, model="fake", raw="{}")
            return r
        IN.inspect = fake_inspect
        RC.INSPECT_CACHE = None
        self.img_path = os.path.join(self.t, "obs.jpg")
        RC.HM.OUT_IMG = self.img_path
        import cv2
        cv2.imwrite(self.img_path, np.zeros((480, 640, 3), np.uint8))
        self.rows = [row((250, 200, 300, 260), "defective item"), row((560, 200, 620, 260), "defective item")]
        self.rows[0][5].update(sub="ball", width=42.0, brown=0.0)
        self.rows[0] = (self.rows[0][0], "defective item:ball") + self.rows[0][2:]
        RC.HM.observe = lambda *a: list(self.rows)
        self.vi = __import__("vision")
        self.old_ff = self.vi.fresh_frame
        self.vi.fresh_frame = lambda cap, n=1: img()

    def tearDown(self):
        self.RC.HM.observe, self.RC.HM.OUT_IMG, IN.inspect, IN.LOG_FILE = self.old
        self.vi.fresh_frame = self.old_ff
        self.RC.ROI = None
        RoiBase.tearDown(self)

    def det(self):
        return types.SimpleNamespace(detect=lambda im: [r[0] for r in self.rows])

    def test_roi_then_inspect_only_candidates(self):
        self.save()
        self.RC.setup_roi(False, LOOK)
        rows = self.RC.observe_roi(None, None, None, None, None, None, None)
        self.assertEqual(len(rows), 1)                                  # ROI 밖 하나 제외
        ext = self.RC.inspect_rows(rows, None, self.det(), None, u"불량품 검사", "auto")
        self.assertEqual(len(self.calls), 1)                            # 후보만 VLM
        sc = self.RC.scene_of(rows, ext)
        self.assertEqual(sc[0]["inspection_status"], "agreed")
        self.assertEqual(sc[0]["defect_kind"], "dent_ball")
        self.assertEqual(sc[0]["grasp_profile"], "defective item:ball")
        self.assertEqual(sc[0]["name"], "defective item:ball")          # 기존 name 그대로
        self.assertTrue(os.path.exists(IN.LOG_FILE))
        self.RC.inspect_rows(rows, None, self.det(), None, u"불량품 검사", "auto")
        self.assertEqual(len(self.calls), 1)                            # 같은 물체 · 같은 모습 -> 재사용
        self.assertEqual(WRITES, [])

    def test_scene_compat(self):
        rows = self.RC.observe_roi(None, None, None, None, None, None, None)
        old = self.RC.scene_of(rows)
        self.assertEqual([sorted(o) for o in old], [["conf", "id", "name", "x", "y"]] * len(rows))
        ext = self.RC.inspect_rows(rows, None, self.det(), None, None, "off")
        new = self.RC.scene_of(rows, ext)
        for o, n in zip(old, new):
            self.assertEqual({k: n[k] for k in o}, o)                   # 기존 키 · 값 불변
            self.assertEqual(n["inspection_status"], "not_checked")
        self.assertEqual(self.calls, [])

    def test_moved_object_unknown(self):
        rows = self.RC.observe_roi(None, None, None, None, None, None, None)
        moved = types.SimpleNamespace(detect=lambda im: [D((10, 400, 60, 460), "defective item")])
        ext = self.RC.inspect_rows(rows[:1], None, moved, None, None, "all")
        self.assertEqual(ext[0]["inspection_status"], "unknown")
        self.assertEqual(self.calls, [])

    def test_inspect_with_go_refused(self):
        old = sys.argv
        try:
            for extra in (["--go"], ["--sim"]):
                sys.argv = ["run_command.py", "x", "--inspect", "auto"] + extra
                with self.assertRaises(SystemExit):
                    self.RC.main()
        finally:
            sys.argv = old
        self.assertEqual(WRITES, [])


class TestWebInspect(RoiBase):
    def test_job_roi_candidates(self):
        a = types.SimpleNamespace(dry=True, conf=0.5, engine=None, yaml=None, have_normal_cube=True, cube_color="red", out="x")
        web = CW.App(a, np.load(os.path.join(TWD.VLM, "H.npy")))
        web.cam_size = SIZE
        self.save()
        web.roi_reload()
        web.pose_state = dict(match="look", text="LOOK", angles=LOOK, t=time.time())
        old, oldlog = IN.inspect, IN.LOG_FILE
        IN.LOG_FILE = os.path.join(self.t, "i.jsonl")
        calls = []
        IN.inspect = lambda im, box, tag=None, **k: calls.append(box) or dict(IN.check_result(GOOD)[0], latency_s=0.5)
        try:
            CW.inspect_job(web, img(), [D((250, 200, 300, 260), "defective item"), D((560, 200, 620, 260), "battery")])
        finally:
            IN.inspect, IN.LOG_FILE = old, oldlog
        self.assertEqual(len(calls), 1)
        self.assertEqual(web.insp["state"], "done")
        it = web.insp["items"][0]
        self.assertIn(it["rule"], ("ball", "cup", "vita", "cube"))        # 팀원 현재 규칙 (cube 추가됨)
        self.assertIn("width", it["features"])
        self.assertIn("1 개 제외", web.insp["text"])


class TestRuleV2(unittest.TestCase):
    """2026-12-03 기존 데이터의 실제 측정값으로 경계 확인 (값은 log/p5 분석 결과에서 옮김)"""
    def setUp(self):
        import defect_rules_v2 as V2
        self.V2, self.R = V2, dict(HM.DEFECT_RULES)

    def c(self, **f):
        base = dict(width=45.0, brown=0.0, dark=0.0, vivid=0.0, white=0.0, round=None)
        base.update(f)
        return self.V2.classify(base, self.R)

    def test_known(self):
        self.assertEqual(self.c(brown=0.5, dark=0.6), "vita")
        self.assertEqual(self.c(dark=0.74), "vita")
        self.assertEqual(self.c(vivid=0.4), "cube")
        self.assertEqual(self.c(vivid=0.005, white=0.9, width=42.0), "ball")
        self.assertEqual(self.c(vivid=0.1, white=0.1, round=0.85), "cube")

    def test_previous_wrong_cases_now_unknown(self):
        # 팀원 규칙이 ball 로 본 LOOK 얼룩 큐브 4 개 (실측값)
        self.assertEqual(self.c(brown=0.07, dark=0.04, vivid=0.02, white=0.01, width=49.7), "unknown")
        self.assertEqual(self.c(vivid=0.25, white=0.07, width=42.7, round=0.904), "unknown")
        self.assertEqual(self.c(vivid=0.14, white=0.48, width=43.4), "unknown")
        self.assertEqual(self.c(brown=0.05, vivid=0.01, white=0.33, width=53.2), "unknown")
        # 팀원 규칙이 cube 로 본 L1 찌그러진 컵 (white 0.39 이상, 원형도 0.86~0.92)
        self.assertEqual(self.c(vivid=0.10, white=0.45, round=0.88), "unknown")

    def test_cup_never_from_rule_and_wide_ball_unknown(self):
        self.assertEqual(self.c(vivid=0.005, white=0.9, width=70.0), "unknown")
        for f in (dict(vivid=0.1, white=0.6, width=70.0), dict(vivid=0.08, white=0.5, round=0.92)):
            self.assertNotEqual(self.c(**f), "cup")

    def test_subtype_runs_on_image(self):
        sub, f = self.V2.subtype(img(), (200, 150, 260, 210), np.load(os.path.join(TWD.VLM, "H.npy")))
        self.assertIn(sub, self.V2.SUBTYPES)
        self.assertTrue(set(("width", "brown", "dark", "vivid", "white")) <= set(f))

    def test_unknown_gets_no_grasp_profile(self):
        f = IN.fuse("defective item", "unknown", "defective item:unknown")
        self.assertIsNone(f["grasp_profile"])
        self.assertEqual(f["physical_class"], "unknown")
        v, _ = IN.check_result(GOOD)
        self.assertIsNone(IN.fuse("defective item", "unknown", "defective item:unknown", v)["grasp_profile"])


DENT_CUP = {"physical_class": "paper cup", "quality": "defective", "defect_kind": "dent_cup", "judgeable": True,
            "reason": "컵 옆면이 찌그러져 있음"}


class TestCupCheck(RoiBase):
    """'불량 컵' 명령: YOLO paper cup -> VLM dent_cup 이면 defective item:cup (paper cup 파지 값 상속)"""
    def setUp(self):
        RoiBase.setUp(self)
        import run_command as RC
        self.RC = RC
        self.old = (RC.HM.observe, IN.inspect, IN.LOG_FILE, RC.CUP_CHECK)
        IN.LOG_FILE = os.path.join(self.t, "i.jsonl")
        RC.INSPECT_CACHE = None
        self.a = RC.hm_args(False, False, 0.5)
        self.cup = row((250, 200, 330, 300), "paper cup")
        self.cup = (self.cup[0], "paper cup", RC.HM.params_for("paper cup", self.a), 190.0, 12.0, {})
        self.ball = (D((400, 200, 460, 260), "defective item"), "defective item:ball",
                     RC.HM.params_for("defective item:ball", self.a), 208.0, -40.0, {"sub": "ball"})
        RC.HM.observe = lambda *x: [self.cup, self.ball]
        self.vi = __import__("vision")
        self.old_ff = self.vi.fresh_frame
        self.vi.fresh_frame = lambda cap, n=1: img()
        self.det = types.SimpleNamespace(detect=lambda im: [self.cup[0], self.ball[0]])
        self.calls = []

    def tearDown(self):
        self.RC.HM.observe, IN.inspect, IN.LOG_FILE, self.RC.CUP_CHECK = self.old
        self.vi.fresh_frame = self.old_ff
        self.RC.ROI = None
        RoiBase.tearDown(self)

    def answer(self, res):
        def f(im, box, tag=None, **k):
            self.calls.append(k.get("timeout"))
            if res is None:
                return IN.unknown("시간 초과 (90 초)", latency_s=90.0)
            r, _ = IN.check_result(res)
            r.update(latency_s=48.0)
            return r
        IN.inspect = f

    def obs(self):
        return self.RC.observe_roi(None, None, self.det, None, None, None, self.a)

    def test_words(self):
        w = self.RC.wants_cup_check
        self.assertTrue(w(u"불량컵을  왼쪽 상자에 넣어"))
        self.assertTrue(w(u"찌그러진 컵을 집어"))
        self.assertFalse(w(u"컵을  왼쪽 상자에 넣어"))
        self.assertFalse(w(u"불량 비타 500을 왼쪽 상자에 넣어"))
        self.assertFalse(w(None))

    def test_dent_cup_relabeled_and_inherits(self):
        self.RC.CUP_CHECK = True
        self.answer(DENT_CUP)
        rows = self.obs()
        self.assertEqual([r[1] for r in rows], ["defective item:cup", "defective item:ball"])
        self.assertEqual(rows[0][2], self.RC.HM.params_for("defective item:cup", self.a))
        self.assertEqual(rows[0][2]["h"], self.RC.HM.params_for("paper cup", self.a)["h"])   # 좌표 높이 같음
        self.assertEqual((rows[0][3], rows[0][4]), (190.0, 12.0))
        self.assertEqual(self.calls, [self.RC.CUP_TIMEOUT])                       # 컵만 1 번
        sc = self.RC.scene_of(rows)
        self.assertEqual(sc[0]["name"], "defective item:cup")
        # 실행 중 재관측: 같은 컵이면 결과 재사용, nearest 로 다시 찾음
        again = self.obs()
        self.assertEqual(len(self.calls), 1)
        self.assertIs(self.RC.nearest(again, sc[0]), again[0])
        self.assertEqual(WRITES, [])

    def test_normal_or_failed_stays_paper_cup(self):
        self.RC.CUP_CHECK = True
        for res in (dict(DENT_CUP, quality="normal", defect_kind="none", reason="정상"), None,
                    dict(DENT_CUP, physical_class="cube", defect_kind="stain_cube")):
            self.RC.INSPECT_CACHE = None
            self.answer(res)
            rows = self.obs()
            self.assertEqual(rows[0][1], "paper cup", res)

    def test_off_by_default(self):
        self.RC.CUP_CHECK = False
        self.answer(DENT_CUP)
        self.assertEqual(self.obs()[0][1], "paper cup")
        self.assertEqual(self.calls, [])


if __name__ == "__main__":
    unittest.main(verbosity=1)
