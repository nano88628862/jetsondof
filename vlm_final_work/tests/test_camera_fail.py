# -*- coding: utf-8 -*-
"""카메라 프레임 실패를 '물체 없음' 으로 오판하지 않는지 (Mock, 모터 · 카메라 없음)
  실측 문제 (2026-12-08 06:37): 실제 구동 중 손목 카메라 USB 끊김 -> HM.observe None -> vote_observe 가 [] 로 바꿈
  -> verify_gone '원래 자리 비었음' -> '완료' (근거 없는 성공)
  cd ~/project/vlm_final_work && python3 tests/test_camera_fail.py"""
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "tests"))
os.chdir(HERE)
from _fixtures import FakeArm, ctx_of, row  # noqa: E402
import robot_executor as RE  # noqa: E402
import run_command as RC  # noqa: E402

FAILS = []


def check(name, cond, info=""):
    print(("PASS " if cond else "FAIL ") + name + ("" if cond else "  " + str(info)[:200]))
    if not cond:
        FAILS.append(name)


def ctx(arm):
    c = ctx_of(arm)
    c.update(det=None, classes=None)
    return c


orig = RC.observe_roi
try:
    seq = []
    RC.observe_roi = lambda *a, **k: seq.pop(0) if seq else None
    arm = FakeArm()
    c = ctx(arm)

    seq[:] = [None, None]
    check("1 모든 장 프레임 없음 -> None (물체 없음 [] 이 아님)", RE.vote_observe(c, c["a"]) is None)
    seq[:] = [[], []]
    check("2 프레임은 있고 물체 없음 -> [] (기존과 같음)", RE.vote_observe(c, c["a"]) == [])
    seq[:] = [None, [row("eraser", 200, 5)]]
    r = RE.vote_observe(c, c["a"])
    check("3 한 장만 실패 -> 나머지 장으로 결과 (계속 진행)", r is not None and len(r) == 1 and r[0][1] == "eraser", r)

    ex = RE.Executor(c, False)
    ex.report = lambda *a, **k: None
    seq[:] = [None, None]
    try:
        ex.observe()
        check("4 실행기 관측: 프레임 없음 -> SensorError", False)
    except RE.SensorError:
        check("4 실행기 관측: 프레임 없음 -> SensorError", True)

    # 5. 실제 구동 흐름: 집기 · 놓기 뒤 결과 확인 때 카메라가 끊김 -> '완료' 가 아니어야 함
    arm = FakeArm(grip=100.0)
    c = ctx(arm)
    ex = RE.Executor(c, True)
    ex.report = lambda *a, **k: None
    good = [row("eraser", 200, 5)]
    seq[:] = [good, good, None, None, None, None]          # 재검출 2 장은 정상, 결과 확인 관측은 모두 실패
    try:
        res = ex._object(dict(id=0, name="eraser", x=200.0, y=5.0, rep_s1=90.0), "right", {}, [])
        check("5 놓은 뒤 카메라 끊김 -> '완료' 로 보고하지 않음", res != u"ok", res)
    except RE.SensorError as e:
        check("5 놓은 뒤 카메라 끊김 -> SensorError (완료 아님)", True)
    check("5b 모터 명령은 실제로 나감 (집기 · 놓기까지는 진행)", any(k == "move" for k, _v in arm.sent))

    # 6. 정상: 결과 확인 관측에 물체 없음 -> 완료 (기존 동작 유지)
    arm = FakeArm(grip=100.0)
    c = ctx(arm)
    ex = RE.Executor(c, True)
    ex.report = lambda *a, **k: None
    seq[:] = [good, good, [], []]
    res = ex._object(dict(id=0, name="eraser", x=200.0, y=5.0, rep_s1=90.0), "right", {}, [])
    check("6 결과 확인 프레임 정상 · 원래 자리 비었음 -> ok (기존 동작)", res == u"ok", res)
finally:
    RC.observe_roi = orig

print("\n%s (실패 %d)" % ("통과" if not FAILS else "실패", len(FAILS)))
sys.exit(1 if FAILS else 0)
