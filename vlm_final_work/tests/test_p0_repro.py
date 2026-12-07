# -*- coding: utf-8 -*-
"""P0 안정성 문제 재현 · 회귀 테스트 (Mock, 모터 · 카메라 없음)
  cd ~/project/vlm_final_work && python3 tests/test_p0_repro.py"""
import math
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
import robot_executor as RE  # noqa: E402
RE.PATH_MODE = "guard"   # 이 시험은 연구용 충돌 회피 경로 (collision_guard) 를 검사한다 (대회 기본은 legacy)
import view_planner as V  # noqa: E402

FAILS = []


def check(name, cond, info=""):
    print(("PASS " if cond else "FAIL ") + name + ("" if cond else "  " + str(info)[:300]))
    if not cond:
        FAILS.append(name)


LOOK = [90.0, 120.0, 0.0, 0.0, 90.0]
H = np.load("H.npy")
cam = tuple(float(v) for v in V.chain(K.servo_to_q(LOOK))["cam"])
a = types.SimpleNamespace(**{"cli_" + k: None for k in HM.PARAM_KEYS})
a.store, _ = HM.load_params(HM.PARAMS_FILE)


class FakeDev(object):
    """서보 읽기만 흉내 (모터 없음)"""
    def __init__(self, pose, grip=100.0):
        self.pose, self.grip = list(pose), grip

    def Arm_serial_servo_read(self, i):
        return self.grip if i == 6 else self.pose[i - 1]


class FakeArm(object):
    """dofbot_arm 대신: move_pose / gripper 를 기록만 (실제 장치 없음)"""
    LOOK = LOOK
    WORKSPACE = dict(x=(0, 300), y=(-260, 260), z=(5, 300))
    MARGIN = 3.0
    GRIP_OPEN, GRIP_CLOSE = 30, 135

    def __init__(self, grip=100.0):
        self._arm = FakeDev(LOOK, grip)
        self.sent = []

    def move_pose(self, s, t_ms=None):
        self.sent.append(("move", [float(v) for v in s[:5]]))
        self._arm.pose = [float(v) for v in s[:5]]

    def gripper(self, g):
        self.sent.append(("grip", float(g)))


def ctx_of(arm):
    return dict(arm=arm, a=a, H=H, cam=cam, cap=types.SimpleNamespace(get=lambda k: 640 if k == 3 else 480),
                boxes={"left": tuple(HM.BOX_LEFT), "right": tuple(HM.BOX_RIGHT)})


def row(label, x, y, info=None):
    D = types.SimpleNamespace(box=[300, 150, 380, 230], conf=0.9, name=label)
    return (D, label, HM.params_for(label, a), float(x), float(y), dict(info or {}, stable=True, intact=True,
                                                                        class_status="confirmed", final_base=label))


def make_ex(arm, motion, rows_seq):
    ex = RE.Executor(ctx_of(arm), motion)
    ex.report = lambda *a_, **k: None
    it = iter(rows_seq)
    last = [None]

    def obs():
        try:
            last[0] = next(it)
        except StopIteration:
            pass
        return last[0]
    ex.observe = obs
    return ex


# ---- 1. 빈 리스트 all(): 처리 대상 0 개인데 결과 ok
ex = make_ex(FakeArm(), False, [[]])
st = ex.run_l2(scene=[])
check("1 처리 대상 0 개 -> 결과가 ok 가 아님", st["result"] != "ok", st["result"])

# ---- 2. 원래 자리 확인 못 함 (verify_gone None) 을 성공으로 세지 않음
arm = FakeArm(grip=100.0)                                   # 그리퍼 100 < 135-8 -> 잡음
ex = make_ex(arm, True, [[row("cube", 200, 0)]] * 10)
ex.verify_gone = lambda r, s1, by_id: None
res = ex._object(dict(id=0, name="cube", x=200.0, y=0.0, rep_s1=90.0), "left", {}, [])
check("2 결과 확인 불가 -> 'ok' 가 아님 (미확인)", res != u"ok" and u"미확인" in res, res)

# ---- 3. 계획한 서보 순서와 실제 명령이 같음 (실제 명령은 계획 순서를 벗어나지 않음)
arm = FakeArm(grip=100.0)
ex = make_ex(arm, True, [[row("cube", 200, 0)]] * 10)
ex.verify_gone = lambda r, s1, by_id: True
res = ex._object(dict(id=0, name="cube", x=200.0, y=0.0, rep_s1=90.0), "left", {}, [])
plans = [c for c in ex.state.get("plans", [])]
check("3 실제 명령 = 계획 순서 (ok)", res == u"ok" and plans and plans[-1]["sent"] == plans[-1]["planned"],
      (res, plans[-1] if plans else None))

# ---- 4. 빈손 재시도 복귀: 검사하지 않은 LOOK 직행 금지 (복귀 경로도 충돌 검사)
arm = FakeArm(grip=134.0)                                   # 거의 다 닫힘 -> 빈손
ex = make_ex(arm, True, [[row("cube", 200, 0)]] * 20)          # 경로는 통과 -> 빈손 재시도 분기까지 진행
ex.verify_gone = lambda r, s1, by_id: True
try:                                                        # 복귀 경로가 위험하면 SafetyAbort (현재 자세 정지) 도 정상
    res = ex._object(dict(id=0, name="cube", x=200.0, y=0.0, rep_s1=90.0), "left", {}, [])
except RE.SafetyAbort as e:
    res = u"안전 정지: %s" % e
print("   빈손 결과:", res[:120], "| 복귀 기록:", ex.state.get("returns"))
check("4 빈손 복귀 경로 검사 기록", any(u"복귀" in (r.get("what") or "") for r in ex.state.get("returns", [])),
      ex.state.get("returns"))
moves_after_grip = [v for k, v in arm.sent if k == "move"]
check("4b 빈손 뒤 LOOK 명령은 검사 통과한 복귀에서만", all(r.get("ok") for r in ex.state["returns"]) or
      arm.sent[-1][0] != "move" or arm.sent[-1][1] != LOOK, ex.state["returns"])

# ---- 5. go_look: 경유점 IK 실패 시 LOOK 으로 무검증 직행하지 않음
sim = RE.ArmProxy(FakeArm(), False, start=[60.0, 100.0, 10.0, 10.0, 90.0])
ok = RE.go_look(sim, dict(pref=180, via_return=[(400.0, 0.0, 300.0)]))          # 닿을 수 없는 경유점
check("5 go_look 경유점 실패 -> False, LOOK 명령 없음", ok is False and not any(
    k == "move" and v == LOOK for k, v in sim.prims), sim.prims)

# ---- 6. 장애물 제외는 대상 자신만: 대상 15 mm 옆 다른 물체는 장애물로 남음
tgt = row("cube", 200, 0)
rows = [tgt, row("eraser", 212, 9)]
obs = CG.obstacles(rows, tgt)
check("6 대상 제외 · 15 mm 옆 실제 물체는 장애물 유지", len(obs) == 1 and obs[0]["label"] == "eraser", obs)
rows = [tgt, row("cube", 210, 5, dict(src="rot"))]           # 다른 관측(회전)에서 본 같은 대상 -> 관측마다 한 개만 대응
obs = CG.obstacles(rows, tgt)
check("6b 다른 관측의 같은 대상 (가장 가까운 같은 종류 1 개) 은 제외", len(obs) == 0, obs)

# ---- 7. 적응형 보간: 큰 관절 이동은 20 단계보다 촘촘히
n_small = CG.seg_steps([90, 120, 0, 0, 90], [92, 118, 0, 0, 90])
n_big = CG.seg_steps([90, 120, 0, 0, 90], [20, 60, 40, 10, 90])
check("7 큰 이동은 더 촘촘한 검사 (>= 20, 최대 이동 2.5도/단계 이하)", n_small >= 20 and n_big >= math.ceil(70 / 2.5),
      (n_small, n_big))

# ---- 8. 시간 제한: 남은 시간이 물체 하나 예산보다 적으면 다음 물체를 시작하지 않음 (가상 시간)
clock = [1000.0]
ex = make_ex(FakeArm(), False, [[row("cube", 200, 0)]] * 5)
ex.clock = lambda: clock[0]
ex.deadline = 1000.0 + 20.0                                 # 20 초 남음 < 물체 예산
st = ex.run_l2(scene=[dict(id=0, name="cube", x=200.0, y=0.0, h=30.0, conf=0.9, rep_s1=90.0, graspable=True, block=[])])
check("8 시간 부족 -> 새 물체 시작 안 함 (timeout, 모터 명령 없음)", st["result"] == "timeout" and not ex.c["arm"].sent,
      (st["result"], st.get("reason")))

# ---- 9. 예상 못 한 예외 -> 결과 error 로 기록 (상태가 비어 있지 않음)
ex = make_ex(FakeArm(), False, [[row("cube", 200, 0)]])
ex._l2 = lambda *a_, **k: 1 / 0
try:
    ex.run_l2(scene=[])
except ZeroDivisionError:
    pass
check("9 예상 못 한 예외 -> result error", ex.state.get("result") == "error", ex.state.get("result"))

print("\n%d 실패" % len(FAILS) if FAILS else "\n모두 통과")
sys.exit(1 if FAILS else 0)
