# -*- coding: utf-8 -*-
"""L5 실패 상황 Mock 재현 (모터 · 카메라 없음). 실패가 '성공' 으로 바뀌지 않는지, 무한 재시도가 없는지, 센서 오류 · 관측 불가 ·
실제 실패가 구분되는지 확인.  python3 tests/test_l5_failures.py"""
import os
import sys
import types

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(HERE)
import homography_move as HM  # noqa: E402
import robot_executor as RE  # noqa: E402
RE.RECOVER_MOVED = False                                  # 이 시험은 이동 복구 (C2) 이전의 기존 동작을 확인 (복구는 tests/test_recover_moved.py)
import validator as VAL  # noqa: E402
from _fixtures import FakeArm, ctx_of, row, LOOK  # noqa: E402

FAILS = []


def check(name, cond, info=""):
    print(("PASS " if cond else "FAIL ") + name + ("" if cond else "  " + str(info)[:300]))
    if not cond:
        FAILS.append(name)


def make(arm, motion, observe, gone=True):
    ex = RE.Executor(ctx_of(arm), motion)               # report 는 실제 함수 (작업 상태 기록), 화면 전달만 없음
    if observe is not None:
        ex.observe = observe
    ex.verify_gone = (lambda r, s1, b: gone) if not callable(gone) else gone
    return ex


def const(rows):
    return lambda: [tuple(r) for r in rows]


O = dict(id=0, name="cube", x=200.0, y=0.0, rep_s1=90.0)
scene = [dict(id=0, name="cube", x=200.0, y=0.0, h=30.0, conf=0.9, rep_s1=90.0, graspable=True, block=[])]

# 1. 그리퍼가 닫혔지만 물체 없음 -> 재시도 상한 뒤 실패 (무한 재시도 없음)
arm = FakeArm(grip=134.0)
ex = make(arm, True, const([row("cube", 200, 0)]))
r = ex._object(dict(O), "left", {}, [])
n_grip_close = sum(1 for k, v in arm.sent if k == "grip" and v > 100)
check("1 빈손 -> 실패, 재시도 상한 (닫기 %d 회 = 1 + MAX_RETRY)" % n_grip_close,
      r.startswith(u"실패") and n_grip_close == 1 + RE.MAX_RETRY, (r, n_grip_close))
# 2. 잘못된 물체 파지 / 3. 미끄러짐으로 원래 자리에 그대로 -> 원래 자리 재관측에 남아 있음 -> 재시도 상한 뒤 실패
arm = FakeArm(grip=100.0)
ex = make(arm, True, const([row("cube", 200, 0)]), gone=False)
r = ex._object(dict(O), "left", {}, [])
check("2/3 놓은 뒤에도 원래 자리에 있음 -> 성공 아님 (재시도 상한)", r.startswith(u"실패"), r)
# 4. 결과 확인 불가 (재관측 실패) -> 미확인 (성공 아님)
ex = make(FakeArm(grip=100.0), True, const([row("cube", 200, 0)]), gone=None)
r = ex._object(dict(O), "left", {}, [])
check("4 결과 확인 불가 -> 미확인", r.startswith(u"미확인"), r)
# 5. 물체 위치가 크게 바뀜 / 6. 가려져 안 보임 / 7. 재관측 후 사라짐 -> 찾지 못함 실패 (모터 명령 없음)
for name, rows in ((u"5 위치 변경 (150 mm 이동)", [row("cube", 200, 150)]), (u"6 가림 (검출 없음)", []),
                   (u"7 다른 종류만 보임", [row("eraser", 200, 0)])):
    arm = FakeArm(grip=100.0)
    ex = make(arm, True, const(rows))
    r = ex._object(dict(O), "left", {}, [])
    check(name + " -> 실패, 모터 명령 없음", r.startswith(u"실패") and not arm.sent, (r, arm.sent[:2]))
# 5b. 조금 이동 (15 mm) -> 최신 좌표로 다시 맞춰 진행 (과잉 차단 아님)
arm = FakeArm(grip=100.0)
ex = make(arm, True, const([row("cube", 212, 9)]))
r = ex._object(dict(O), "left", {}, [])
check("5b 15 mm 이동 -> 최신 좌표로 성공 (과잉 차단 아님)", r == u"ok", r)
# 8. 카메라 프레임 실패 -> 센서 오류 (실패 · 물체 없음과 구분)
def boom(c, a_):
    raise RuntimeError("카메라 프레임 없음")
_orig_vo = RE.vote_observe
RE.vote_observe = boom                                      # 실제 경로 (Executor.observe -> vote_observe) 에서 실패
ex = make(FakeArm(), True, None)
st = ex.run_l2(scene=list(scene))
RE.vote_observe = _orig_vo
check("8 카메라 오류 -> result sensor_error", st["result"] == "sensor_error", (st["result"], st["reason"]))
# 9. IK 실패 (닿지 않는 위치) -> 실패, 모터 명령 없음
arm = FakeArm(grip=100.0)
ex = make(arm, True, const([row("cube", 420, 0)]))
r = ex._object(dict(O, x=420.0), "left", {}, [])
check("9 IK 실패 -> 실패, 모터 명령 없음", r.startswith(u"실패") and not arm.sent, (r, arm.sent[:2]))
# 10. 모터 명령 실패 (안전 계층 거부) -> 안전 중단 (더 보내지 않음)
class BadArm(FakeArm):
    def move_pose(self, s, t_ms=None):
        if len(self.sent) >= 2:
            raise ValueError("서보 2 범위 초과")
        FakeArm.move_pose(self, s, t_ms)
arm = BadArm(grip=100.0)
ex = make(arm, True, const([row("cube", 200, 0)]))
st = ex.run_l2(scene=list(scene))
check("10 모터 명령 실패 -> aborted, 이후 명령 없음", st["result"] == "aborted" and len(arm.sent) <= 3, (st["result"], len(arm.sent)))
# 11. 잘못된 JSON · 응답 지연 (계획기): 검증기가 실행 전에 막음
for bad in ("not json", None, {"status": "ok"}, {"status": "ok", "steps": [{"object_id": "x", "box": "left"}]}):
    e = VAL.validate(bad, [dict(id=0, name="cube")], ("left", "right"), u"큐브를 왼쪽에")
    check("11 잘못된 계획 %r -> 거부" % (bad,), bool(e), e)
# 12. 정상 성공 경로: 성공 / 상자 안 확인 범위 기록
arm = FakeArm(grip=100.0)
ex = make(arm, True, const([row("cube", 200, 0)]))
st = ex.run_l2(scene=list(scene))
t = st["tasks"][-1] if st["tasks"] else {}
check("12 정상 -> ok, 상자 안은 '미확인' 으로 기록 (근거 없는 성공 금지)", st["result"] == "ok" and u"미확인" in t.get("box_check", ""),
      (st["result"], t.get("box_check")))

print("\n%d 실패" % len(FAILS) if FAILS else "\n모두 통과")
sys.exit(1 if FAILS else 0)
