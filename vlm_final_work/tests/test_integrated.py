# -*- coding: utf-8 -*-
"""통합 작업본 (충돌 회피 + 클래스 확정) 비구동 테스트. 모터 · 카메라 없음
  cd ~/project/vlm_integrated_work && python3 tests/test_integrated.py"""
import os
import sys
import types

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
os.chdir(HERE)
import numpy as np  # noqa: E402
import collision_guard as CG  # noqa: E402
import dofbot_kin as K  # noqa: E402
import homography_move as HM  # noqa: E402
import multi_view as MV  # noqa: E402
import robot_executor as RE  # noqa: E402
RE.PATH_MODE = "guard"   # 이 시험은 연구용 충돌 회피 경로 (collision_guard) 를 검사한다 (대회 기본은 legacy)
import view_planner as V  # noqa: E402

FAILS = []


def check(name, cond, info=""):
    print(("PASS " if cond else "FAIL ") + name + ("" if cond else "  " + str(info)[:400]))
    if not cond:
        FAILS.append(name)


H = np.load("H.npy")
LOOK = [90.0, 120.0, 0.0, 0.0, 90.0]
cam = tuple(float(v) for v in V.chain(K.servo_to_q(LOOK))["cam"])
a = types.SimpleNamespace(**{"cli_" + k: None for k in HM.PARAM_KEYS})
a.store, _ = HM.load_params(HM.PARAMS_FILE)
CUT = dict(edge=2, edge_sides=["right", "bottom"], edge_severe=True)


def det(cls, conf, box, x, y, view=90.0, **kw):
    d = dict(box=list(box), label=cls, name=cls, base=cls, conf=conf, x=x, y=y, h=30.0, edge=0, edge_sides=[],
             edge_severe=False, view=view)
    d.update(kw)
    return d


def vdet(cls, conf, x, y, view, box=(200, 150, 300, 250), **kw):
    out = MV.vote_groups([[det(cls, conf, box, x, y, view, **kw)]])[0]
    out.update(view=view, vname=MV.view_name(view), idx=0, roi_ok=True, edge_err=None, round=1)
    return out


def fuse(views):
    return MV.fuse([dict(s1=s1, name=MV.view_name(s1), round=1, dets=ds) for s1, ds in views], H, cam, a)["objects"]


# ---- 1. 중복 등록 정리
g = MV.vote_groups([[det("table tennis ball", 0.9, (520, 260, 640, 480), 170, -60, **CUT),
                     det("paper cup", 0.7, (530, 300, 640, 480), 175, -62, **CUT)]] * 3)
check("1 같은 장 잘린 이중 상자 (IoU<0.6, 중심 포함) -> 한 물체", len(g) == 1, [(x["base"], x["x"]) for x in g])
g = MV.vote_groups([[det("cube", 0.9, (100, 100, 160, 160), 200, 40), det("cube", 0.9, (170, 100, 230, 160), 200, 0)]] * 2)
check("2 같은 장 떨어진 두 상자 -> 두 물체", len(g) == 2)
objs = fuse([(90.0, [vdet("paper cup", 0.8, 200, -50, 90.0, box=(560, 300, 640, 480), **CUT)]),
             (70.0, [vdet("table tennis ball", 0.95, 205, -58, 70.0)])])
ball = [o for o in objs if o["final"] == "table tennis ball"]
frag = [o for o in objs if o["final"] != "table tennis ball"]
check("3 (final) 같은 사진 근거 없는 잘린 조각 -> 지우지 않고 '불확실 중복' (수량 · 파지 제외)", len(objs) == 2 and frag
      and frag[0]["countable"] is False and not frag[0]["graspable"], [(o["final"], o.get("countable"), o["block"]) for o in objs])
check("3b 조각의 클래스 표는 섞지 않음 -> 탁구공 확정 · 파지 가능", ball and ball[0]["class_status"] == "confirmed" and ball[0]["graspable"],
      ball and ball[0]["class_reason"])
d1 = vdet("table tennis ball", 0.95, 205, -58, 70.0, box=(200, 150, 300, 250))
d2 = vdet("paper cup", 0.8, 200, -50, 70.0, box=(230, 180, 330, 280), **CUT)     # 같은 사진, 겹치는 잘린 상자 (IoU<0.3)
objs = MV.fuse([dict(s1=70.0, name="BASE_RIGHT", round=1, dets=[d1]), dict(s1=70.0, name="BASE_RIGHT", round=2, dets=[d1, d2])],
               H, cam, a)["objects"]
check("3c 같은 사진 겹침 근거가 있으면 조각 흡수 (객체 1)", len(objs) == 1, [(o["final"], o.get("dup_fragments")) for o in objs])
objs = fuse([(90.0, [vdet("cube", 0.9, 200, 0, 90.0, box=(100, 100, 200, 200)),
                     vdet("eraser", 0.8, 215, 30, 90.0, box=(560, 300, 640, 480), **CUT)])])
check("4 같은 사진에 겹치지 않게 따로 잡힌 잘린 물체 -> 별개로 유지", len(objs) == 2, [(o["final"], o["distinct_note"]) for o in objs])
# ---- 2. 온전한 검출 우선 / 충돌은 보류 표시 (차단 아님)
objs = fuse([(90.0, [vdet("paper cup", 0.83, 200, -50, 90.0, edge=1, edge_sides=["top"])]),
             (70.0, [vdet("table tennis ball", 0.93, 203, -52, 70.0)])])
check("5 가벼운 잘림 0.83 vs 온전 0.93 -> 온전 우선 확정", len(objs) == 1 and objs[0]["final"] == "table tennis ball"
      and objs[0]["class_status"] == "confirmed", [(o["final"], o["class_status"], o["class_reason"]) for o in objs])
objs = fuse([(90.0, [vdet("battery", 0.8, 200, 0, 90.0)]), (110.0, [vdet("eraser", 0.9, 204, 3, 110.0)])])
check("6 온전 vs 온전 충돌 -> hold (graspable 유지, 실행기가 재확인)", len(objs) == 1 and objs[0]["hold"] and objs[0]["graspable"],
      [(o["final"], o["class_status"], o["hold"], o["graspable"]) for o in objs])
sc = MV.scene_for_planner(objs)
check("6b 계획기 장면: hold 표시, 근거 필드 없음", sc[0].get("hold") and "evidence" not in sc[0], sc)

# ---- 3. 재관측 회전 안전 검사 (회전 확인 옵션 꺼짐)
arm = types.SimpleNamespace(LOOK=LOOK, WORKSPACE=dict(x=(0, 300), y=(-260, 260), z=(5, 300)), MARGIN=3.0,
                            GRIP_OPEN=30, GRIP_CLOSE=135)
ctx = dict(arm=arm, a=a, H=H, cam=cam, cap=types.SimpleNamespace(get=lambda k: 640 if k == 3 else 480),
           boxes={"left": tuple(HM.BOX_LEFT), "right": tuple(HM.BOX_RIGHT)})
ex = RE.Executor(ctx, False, sweep_ok=False)
ex.report = lambda *a_, **k: None
look_poly = MV.footprint(H, cam, 90.0)
ok, why = ex.rotate_safe(110.0, [], look_poly)
ok_far, why_far = ex.rotate_safe(110.0, [dict(x=150.0, y=60.0, h=128.0, name="Vita 500")], look_poly)
print("   회전 검사 (물체 없음):", ok, why)
print("   회전 검사 (경로 옆 비타):", ok_far, why_far)
check("7 회전 안전 검사가 결과와 이유를 돌려줌 (옵션 꺼짐이 곧 거부는 아님)", isinstance(ok, bool) and why, why)
ex2 = RE.Executor(ctx, False, sweep_ok=True)
ok2, why2 = ex2.rotate_safe(110.0, [], look_poly)
check("7b 회전 확인 옵션 켜짐이면 확인 못 한 곳도 허용", ok2, why2)
check("7c 옵션 꺼짐 + 확인 못 한 곳 -> 이유에 '회전 경로 확인' 안내", ok or u"회전 경로 확인" in why, why)

# ---- 4. 실행기 자동 재확인 (모터는 가짜: rot_locate 를 대체)
D = types.SimpleNamespace(box=[300, 150, 380, 230], conf=0.9, name="table tennis ball")


def rows_with(status, cut=0):
    info = dict(votes={"table tennis ball": 2}, stable=True, intact=True, class_status=status, class_reason="test",
                final_base="table tennis ball", cut=cut)
    return [(D, "table tennis ball", HM.params_for("table tennis ball", a), 200.0, 40.0, info)]


exm = RE.Executor(ctx, True, sweep_ok=False)                # motion=True 지만 실제 팔 명령은 아래 가짜 함수만 호출
exm.report = lambda *a_, **k: None
exm.ensure_look = lambda: None
exm.check_stop = lambda: None
exm.observe = lambda: rows_with("conflict")
tried = []


def fake_rot(o, s1, by_id):
    tried.append(s1)
    if len(tried) == 1:
        raise RE.ExecAbort(u"첫 자세 재확인 실패 (가짜)")
    return (None, o["name"], HM.params_for(o["name"], a), 201.0, 41.0, dict(class_status="confirmed")), []


exm.rot_locate = fake_rot
row, rows, s1 = exm.relocate(dict(name="table tennis ball", x=200.0, y=40.0, rep_s1=90.0), {})
check("8 충돌 -> 회전 확인 옵션 꺼져도 자동 재확인 시도, 첫 자세 실패 시 다음 자세", len(tried) == 2 and s1 == tried[1],
      tried)
check("8b 재확인 자세 = 물체를 화면 가운데로 (y>0 -> 90 보다 큼)", tried[0] > 90.0, tried)
exm.rot_locate = lambda o, s1, by_id: (_ for _ in ()).throw(RE.ExecAbort(u"계속 실패"))
try:
    exm.relocate(dict(name="table tennis ball", x=200.0, y=40.0, rep_s1=90.0), {})
    held = False
except RE.ClassHold as e:
    held, msg = True, str(e)
check("9 모든 재확인 실패 -> ClassHold (모터 명령 없이 보류)", held)
exd = RE.Executor(ctx, False, sweep_ok=False)
exd.report = lambda *a_, **k: None
exd.ensure_look = lambda: None
exd.check_stop = lambda: None
exd.observe = lambda: rows_with("weak")
try:
    exd.relocate(dict(name="table tennis ball", x=200.0, y=40.0, rep_s1=90.0), {})
    msg = ""
except RE.ClassHold as e:
    msg = str(e)
print("   Dry-run 보류:", msg[:200])
check("10 Dry-run 보류 메시지에 자세별 재확인 가능 여부", u"Dry-run" in msg and (u"재확인 가능" in msg or u"회전" in msg), msg)
exd.observe = lambda: rows_with("confirmed")
row, rows, s1 = exd.relocate(dict(name="table tennis ball", x=200.0, y=40.0, rep_s1=90.0), {})
check("11 확정이면 LOOK 좌표로 진행", s1 == 90.0)

# ---- 5. 장애물 지도: 중복 없음 · 잘린 좌표 반경 확장 · 보류 물체도 장애물
rows_o = [(None, "cube", HM.params_for("cube", a), 200.0, 0.0, dict(cut=0, class_status="confirmed")),
          (None, "eraser", HM.params_for("eraser", a), 200.0, 60.0, dict(cut=2, class_status="weak"))]
obs = CG.obstacles(rows_o, rows_o[0])
check("12 대상 제외 · 보류(weak) 물체는 장애물로 유지", len(obs) == 1 and obs[0]["label"] == "eraser", obs)
check("12b 심하게 잘린 좌표는 장애물 반경 +20", obs and obs[0]["r"] >= CG.obj_size("eraser", HM.params_for("eraser", a))[0] + 19.9, obs)

print("\n%d 실패" % len(FAILS) if FAILS else "\n모두 통과")
sys.exit(1 if FAILS else 0)
