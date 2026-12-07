# -*- coding: utf-8 -*-
"""클래스 확정 · 병합 단위 테스트 (가상 검출, 모터 · 카메라 없음). 모든 클래스 공통 규칙 확인
  cd 작업본 && python3 tests/test_class_vote.py"""
import os
import sys
import types

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
os.chdir(HERE)
import numpy as np  # noqa: E402
import dofbot_kin as K  # noqa: E402
import homography_move as HM  # noqa: E402
import multi_view as MV  # noqa: E402
import robot_executor as RE  # noqa: E402
import view_planner as V  # noqa: E402

FAILS = []


def check(name, cond, info=""):
    print(("PASS " if cond else "FAIL ") + name + ("" if cond else "  " + str(info)))
    if not cond:
        FAILS.append(name)


def det(cls, conf, box=(200, 150, 300, 250), x=200.0, y=0.0, edge=0, sides=None, severe=False, view=90.0):
    return dict(box=list(box), label=cls, name=cls, base=cls, conf=conf, x=x, y=y, h=30.0, edge=edge,
                edge_sides=sides or [], edge_severe=severe, view=view)


CUT = dict(edge=2, sides=["right", "bottom"], severe=True)          # 귀퉁이 = 심한 잘림
TOP = dict(edge=1, sides=["top"], severe=False)                     # 위 변 = 가벼운 잘림 (키 큰 물체)

# 1. 온전한 고신뢰 다수 + 심하게 잘린 다른 클래스 1 -> 확정 (모든 클래스 공통: battery / eraser 로)
g = MV.vote_groups([[det("battery", 0.9)], [det("battery", 0.88)], [det("eraser", 0.8, **CUT)]])
check("1 온전 다수 > 잘린 다른 클래스", g[0]["base"] == "battery" and g[0]["class_status"] == "confirmed", g[0]["class_reason"])
# 2. 심하게 잘린 검출만 (이번 사례 모양: ball 0.93 / cup 0.76 / cup 0.76) -> 근거 부족 (보류)
g = MV.vote_groups([[det("table tennis ball", 0.93, **CUT)], [det("table tennis ball", 0.76, **CUT)], [det("paper cup", 0.76, **CUT)]])
check("2 심한 잘림만 -> weak", g[0]["class_status"] == "weak", g[0]["class_reason"])
# 3. 위 변만 닿은 키 큰 물체 (가벼운 잘림) -> 확정 (기존처럼 사용)
g = MV.vote_groups([[det("Vita 500", 0.9, **TOP)] for _ in range(3)])
check("3 위 변 가벼운 잘림 -> confirmed", g[0]["class_status"] == "confirmed", g[0]["class_reason"])
# 4. 낮은 신뢰도 (0.6) 온전 x3 -> weak, 확정 기준을 0.55 로 낮추면 confirmed (조절 가능)
g = MV.vote_groups([[det("cube", 0.6)] for _ in range(3)])
check("4a conf 0.6 < 0.75 -> weak", g[0]["class_status"] == "weak", g[0]["class_reason"])
old = MV.CLASS_CONF
MV.CLASS_CONF = 0.55
g = MV.vote_groups([[det("cube", 0.6)] for _ in range(3)])
check("4b CLASS_CONF 0.55 -> confirmed", g[0]["class_status"] == "confirmed", g[0]["class_reason"])
MV.CLASS_CONF = old
# 5. 같은 자세 반복의 영향 제한: LOOK 9 회 cup vs BASE_RIGHT 1 회 ball (둘 다 온전 고신뢰) -> 자세당 1 -> 충돌
ev = [dict(cls="paper cup", conf=0.8, cut=0, view=90.0, shot=i) for i in range(9)] + \
     [dict(cls="table tennis ball", conf=0.95, cut=0, view=70.0, shot=0)]
cd = MV.class_decide(ev)
check("5 같은 자세 9 회가 1 자세를 압도하지 않음 -> conflict", cd["status"] == "conflict", cd)
# 6. 한 장 안 이중 클래스 (같은 상자, 온전): 가중치 같으면 conf 높은 쪽 1 표
g = MV.vote_groups([[det("eraser", 0.9), det("battery", 0.8)] for _ in range(3)])
check("6 같은 장 이중 클래스 -> 높은 conf", g[0]["base"] == "eraser" and len(g) == 1, g)

# ---- fuse 병합 규칙
H = np.load("H.npy")
cam = tuple(float(v) for v in V.chain(K.servo_to_q([90, 120, 0, 0, 90]))["cam"])
a = types.SimpleNamespace(**{"cli_" + k: None for k in HM.PARAM_KEYS})
a.store, _ = HM.load_params(HM.PARAMS_FILE)


def vdet(cls, conf, x, y, view, rnd=1, cut=None):
    d = det(cls, conf, x=x, y=y, view=view, **(cut or {}))
    out = MV.vote_groups([[d]])[0]
    out.update(view=view, vname=MV.view_name(view), idx=0, roi_ok=True, edge_err=None, round=rnd)
    return out


def fuse(dets_by_view):
    views = [dict(s1=s1, name=MV.view_name(s1), round=1, dets=ds) for s1, ds in dets_by_view]
    return MV.fuse(views, H, cam, a)["objects"]


# 7. 다른 클래스, 10 mm, 한쪽 심한 잘림 -> 합치지 않음 (예전: 잘림 여유로 합쳐 표가 섞임)
objs = fuse([(90.0, [vdet("paper cup", 0.8, 200, -50, 90.0, cut=CUT)]), (70.0, [vdet("table tennis ball", 0.95, 205, -58, 70.0)])])
check("7 다른 클래스 + 심한 잘림 -> 표 섞지 않음 (final: 근거 없으면 불확실 중복으로 남김)", len(objs) == 2 and
      any(o.get("countable") is False for o in objs), [(o["final"], o.get("countable")) for o in objs])
ball = [o for o in objs if o["final"] == "table tennis ball"]
check("7b 공은 다른 자세 온전 검출로 확정 · 파지 가능", ball and ball[0]["class_status"] == "confirmed" and ball[0]["graspable"],
      ball and ball[0]["block"])
# 8. 다른 클래스, 8 mm, 둘 다 온전 -> 합침 + 충돌이면 파지 보류
objs = fuse([(90.0, [vdet("eraser", 0.9, 200, 0, 90.0)]), (110.0, [vdet("battery", 0.9, 205, 5, 110.0)])])
check("8 다른 클래스 둘 다 온전 -> 한 물체, conflict 보류 표시 (실행기 재확인)", len(objs) == 1
      and objs[0]["class_status"] == "conflict" and objs[0]["hold"], [(o["final"], o["class_status"], o["hold"]) for o in objs])
# 9. 같은 사진의 두 물체는 가까워도 합치지 않음
objs = fuse([(90.0, [vdet("cube", 0.9, 200, 0, 90.0), vdet("cube", 0.9, 212, 0, 90.0)])])
check("9 같은 사진 두 물체 -> 별개", len(objs) == 2, [(o["x"], o["y"]) for o in objs])
# 10. 2 차 병합: 같은 자세에서 따로 보였던 두 무리는 합치지 않음
objs = fuse([(90.0, [vdet("cube", 0.9, 200, 0, 90.0), vdet("cube", 0.9, 240, 0, 90.0)]),
             (90.0, [vdet("cube", 0.9, 200, 0, 90.0), vdet("cube", 0.9, 240, 0, 90.0)])])
check("10 같은 자세에서 따로 보인 두 큐브 -> 2 개", len(objs) == 2, [(o["x"], o["y"], o["merge"]) for o in objs])

# ---- 실행기: 파지 전 판단 보류 (Dry-run)
arm = types.SimpleNamespace(LOOK=[90.0, 120.0, 0.0, 0.0, 90.0], WORKSPACE=dict(x=(0, 300), y=(-260, 260), z=(5, 300)),
                            MARGIN=3.0, GRIP_OPEN=30, GRIP_CLOSE=135)
ctx = dict(arm=arm, a=a, H=H, cam=cam, cap=types.SimpleNamespace(get=lambda k: 640 if k == 3 else 480),
           boxes={"left": tuple(HM.BOX_LEFT), "right": tuple(HM.BOX_RIGHT)})
ex = RE.Executor(ctx, False)
ex.report = lambda *a_, **k: None
ex.ensure_look = lambda: None
ex.check_stop = lambda: None
D = types.SimpleNamespace(box=[300, 150, 380, 230], conf=0.9, name="table tennis ball")


def rows_with(status):
    info = dict(votes={"table tennis ball": 2, "paper cup": 1}, stable=True, intact=True, class_status=status,
                class_reason="test", final_base="table tennis ball")
    return [(D, "table tennis ball", HM.params_for("table tennis ball", a), 200.0, 0.0, info)]


for st, expect_hold in (("conflict", True), ("weak", True), ("confirmed", False)):
    ex.observe = lambda st=st: rows_with(st)
    try:
        ex.relocate(dict(name="table tennis ball", x=200.0, y=0.0, rep_s1=90.0), {})
        held = False
        msg = ""
    except RE.ExecAbort as e:
        held, msg = True, str(e)
    check("11 실행기 %s -> %s" % (st, u"보류" if expect_hold else u"진행"), held == expect_hold, msg)

print("\n%d 실패" % len(FAILS) if FAILS else "\n모두 통과")
sys.exit(1 if FAILS else 0)
