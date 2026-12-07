# -*- coding: utf-8 -*-
"""경로 방식 (PATH_MODE) 시험 — 대회 기본 legacy (운영 검증 기존 경로) 와 연구용 guard (collision_guard) 분리 (Mock, 모터 · 카메라 없음)
  cd ~/project/vlm_final_work && python3 tests/test_path_mode.py"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "tests"))
os.chdir(HERE)
from _fixtures import FakeArm, ctx_of, row, LOOK  # noqa: E402
import collision_guard as CG  # noqa: E402
import robot_executor as RE  # noqa: E402

FAILS = []


def check(name, cond, info=""):
    print(("PASS " if cond else "FAIL ") + name + ("" if cond else "  " + str(info)[:300]))
    if not cond:
        FAILS.append(name)


def make_ex(arm, motion, rows, mode=None):
    ex = RE.Executor(ctx_of(arm), motion, path_mode=mode)
    ex.report = lambda *a_, **k: None
    ex.observe = lambda: rows
    ex.verify_gone = lambda r, s1, by_id: True
    return ex


# 실제 로그 장면 (12-06 '건전지 왼쪽 비타500 오른쪽', 실제 완료): 개선본 충돌 검사는 비타500 과 14 mm 라며 차단했던 장면
SCENE = [row("battery", 190, 7), row("Vita 500", 175, -33), row("cube", 191, 52)]
TARGET = dict(id=0, name="battery", x=190.0, y=7.0, rep_s1=90.0)

# ---- 1. 기본값 · 설정
check("1 대회 기본 PATH_MODE = legacy (exec_config.json)", RE.PATH_MODE == "legacy" and RE.EXEC_CFG_USED.get("PATH_MODE") == "legacy",
      (RE.PATH_MODE, RE.EXEC_CFG_USED))
check("1b 실행기 상태에 경로 방식 기록", make_ex(FakeArm(), False, SCENE).state["path_mode"] == "legacy")
try:
    RE.Executor(ctx_of(FakeArm()), False, path_mode="off")
    check("1c 잘못된 값 거부", False)
except ValueError:
    check("1c 잘못된 값 거부", True)
r = subprocess.run([sys.executable, "-c", "import robot_executor as RE; print(RE.PATH_MODE)"], cwd=HERE,
                   env=dict(os.environ, VLM_PATH_MODE="guard"), stdout=subprocess.PIPE, stderr=subprocess.PIPE)
check("1d 환경 변수 VLM_PATH_MODE=guard 로 연구용 전환", r.stdout.decode().strip().endswith("guard"), r.stdout + r.stderr)
r = subprocess.run([sys.executable, "-c", "import robot_executor"], cwd=HERE, env=dict(os.environ, VLM_PATH_MODE="gaurd"),
                   stdout=subprocess.PIPE, stderr=subprocess.PIPE)
check("1e 오타 (gaurd) 는 조용히 넘어가지 않고 실행 중단", r.returncode != 0 and b"PATH_MODE" in r.stderr)

# ---- 2. legacy 는 collision_guard 의 판정 함수를 부르지 않음
called = []
orig = (CG.choose, CG.obstacles, CG.check_collision)


def spy(name):
    def f(*a, **k):
        called.append(name)
        raise AssertionError("legacy 에서 %s 호출" % name)
    return f


CG.choose, CG.obstacles, CG.check_collision = spy("choose"), spy("obstacles"), spy("check_collision")
try:
    arm = FakeArm(grip=100.0)                            # 100 < 135-8 -> 잡음
    ex = make_ex(arm, True, SCENE)
    res = ex._object(TARGET, "left", {}, [])
    check("2 legacy: 충돌 회피가 막던 실제 성공 장면 -> 실행 (ok)", res == u"ok", res)
    check("2b legacy: collision_guard 판정 함수 호출 0 회", not called, called)
    plan = ex.state["plans"][-1]
    check("2c Safety Wrapper: 실제 명령 = 사전 점검한 순서", plan["sent"] == plan["planned"])
    # 기대 순서 = 운영본과 같은 방식 (경유점 없는 기존 경로) 을 따로 계산
    k, _e = RE.plan_motion(arm, SCENE[0], SCENE, tuple(ctx_of(arm)["boxes"]["left"]))
    sim = RE.ArmProxy(arm, False, start=LOOK)
    RE.seq_pick(sim, k) and RE.seq_place(sim, k)
    check("2d 서보 명령 순서 = 기존 경로 (경유점 없음)", plan["planned"] == sim.prims and not k.get("via_pick"),
          (len(plan["planned"]), len(sim.prims)))
    check("2e 이동 높이 확보 유지 (다른 물체 최고 128 mm 위로)", k["zt"] > 128.0, k["zt"])
    check("2f 사전 점검 통과한 경로만 (check_prims)", RE.check_prims(LOOK, sim.prims)[0])

    # ---- 3. 물리 한계 · IK 검사 유지 (legacy 에서도 모터 명령 없이 멈춤)
    arm = FakeArm()
    ex = make_ex(arm, True, [row("cube", 420, 0)])
    res = ex._object(dict(id=0, name="cube", x=420.0, y=0.0, rep_s1=90.0), "left", {}, [])
    check("3 작업 영역 밖 (IK 없음) -> 실패, 모터 명령 0", res.startswith(u"실패") and not arm.sent, (res, arm.sent[:2]))
    orig_cp = RE.check_prims
    RE.check_prims = lambda start, prims, offset=0: (False, u"3->4 구간: 작업대 높이 (시험)")
    try:
        arm = FakeArm()
        ex = make_ex(arm, True, SCENE)
        res = ex._object(TARGET, "left", {}, [])
        check("3b 사전 점검 (작업대 · 베이스 · 서보 범위) 실패 -> 실패, 모터 명령 0", u"사전 점검 실패" in res and not arm.sent, res)
    finally:
        RE.check_prims = orig_cp
    check("3c 관절 제한 검사 유지", not RE.pose_in_limits([90, 200, 0, 0, 90])[0])

    # ---- 4. 안전 정지 유지
    arm = FakeArm()
    ex = make_ex(arm, True, SCENE)
    ex.stop.set()
    try:
        ex._object(TARGET, "left", {}, [])
        check("4 정지 요청 -> 시작 안 함", False)
    except RE.StopRequested:
        check("4 정지 요청 -> 시작 안 함 (모터 명령 0)", not arm.sent, arm.sent[:2])

    # ---- 5. 빈손 복구: 검사한 경로 (서보 범위 · 작업대 · 베이스) 로 LOOK, 충돌 검사 없이
    arm = FakeArm(grip=float(SCENE[0][2]["grip_close"]))   # 명령한 닫힘 각까지 닫힘 -> 빈손
    ex = make_ex(arm, True, SCENE)
    res = ex._object(TARGET, "left", {}, [])
    rets = ex.state["returns"]
    check("5 빈손 -> 재시도 후 '파지 n회 실패' (안전 정지 아님)", u"파지" in res and u"실패" in res, res)
    check("5b 복구 복귀 경로 검사 통과 · 기록", rets and all(r_["ok"] for r_ in rets), rets)
    check("5c 복구 중 collision_guard 호출 0 회", not called, called)
finally:
    CG.choose, CG.obstacles, CG.check_collision = orig

# ---- 6. guard (연구용) 는 그대로 보존: 같은 장면을 차단
arm = FakeArm(grip=100.0)
ex = make_ex(arm, True, SCENE, mode="guard")
res = ex._object(TARGET, "left", {}, [])
check("6 guard (연구용): 같은 장면 '경로 막힘', 모터 명령 0", res.startswith(u"경로 막힘") and not arm.sent, res[:120])

# ---- 7. 다른 개선 기능의 의존성: collision_guard 없이 import 가능
code = ("import sys; import multi_view, validator, vision, run_command; "
        "print('collision_guard' in sys.modules)")
r = subprocess.run([sys.executable, "-c", code], cwd=HERE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
check("7 다중 관측 · 검증기 · vision · run_command 는 collision_guard 에 의존하지 않음",
      r.returncode == 0 and r.stdout.decode().strip().endswith("False"), (r.stdout + r.stderr)[-300:])

print("\n%s (실패 %d)" % ("통과" if not FAILS else "실패", len(FAILS)))
sys.exit(1 if FAILS else 0)
