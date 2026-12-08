# -*- coding: utf-8 -*-
"""C2 이동된 물체 복구 (R6 복구 시험) - Mock 팔 · Mock 관측 · Mock 탐색 (모터 · 카메라 · 외부 API 없음)
  cd ~/project/vlm_final_work && python3 tests/test_recover_moved.py"""
import os
import sys
import time
import types

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "tests"))
os.chdir(HERE)
from _fixtures import FakeArm, ctx_of, row  # noqa: E402
import multi_view as MV  # noqa: E402
import robot_executor as RE  # noqa: E402

FAILS = []
RE.DIAG_LOG = None
RE.RECOVER_MOVED = True


def check(name, cond, info=""):
    print(("PASS " if cond else "FAIL ") + name + ("" if cond else "  " + str(info)[:400]))
    if not cond:
        FAILS.append(name)


CUBE = dict(id=0, name="cube", x=200.0, y=0.0, rep_s1=90.0)


def make(seq, grip=100.0, gone=True, motion=True, scan=None, scene=None):
    """seq: observe() 가 차례로 돌려줄 행 목록 (마지막 것을 계속). scan: 다중 시점 탐색 통합 결과 objects (None = 탐색 호출 시 실패)"""
    arm = FakeArm(grip=grip)
    ex = RE.Executor(ctx_of(arm), motion)
    calls = dict(obs=0, scan=0, gone=[])

    def observe():
        i = min(calls["obs"], len(seq) - 1)
        calls["obs"] += 1
        r = seq[i]
        return r(ex) if callable(r) else r
    ex.observe = observe

    def verify_gone(r, s1, by_id):
        calls["gone"].append((round(r[3]), round(r[4]), s1))
        return gone(len(calls["gone"])) if callable(gone) else gone
    ex.verify_gone = verify_gone

    class FakeScanner(object):
        def __init__(self, *a, **k):
            pass

        def scan(self, seq_, known=(), rounds=1):
            calls["scan"] += 1
            calls["scan_rounds"] = rounds
            return [dict(name="LOOK", s1=90.0, dets=[])]
    MV.Scanner = FakeScanner
    MV.fuse = lambda views, H, cam, a: {"objects": list(scan or [])}
    by_id = dict((o["id"], o) for o in (scene or [CUBE]))
    return ex, arm, calls, by_id


def run(ex, by_id, o=CUBE, box="left"):
    return ex.run_steps([dict(object_id=o["id"], box=box)], list(by_id.values()))


ORIG_SCANNER, ORIG_FUSE = MV.Scanner, MV.fuse
try:
    # 1. 기존 위치에서 정상 재검출 -> 기존과 같음 (복구 없음)
    ex, arm, calls, by_id = make([[row("cube", 203, 2)]])
    st = run(ex, by_id)
    check("1 정상 재검출: ok, 복구 기록 없음, 관측 1 회", st["result"] == "ok" and not st.get("recoveries") and calls["obs"] == 1 and calls["scan"] == 0,
          (st["result"], st.get("recoveries"), calls))
    sent_on = list(arm.sent)
    RE.RECOVER_MOVED = False
    ex, arm, calls, by_id = make([[row("cube", 203, 2)]])
    run(ex, by_id)
    RE.RECOVER_MOVED = True
    check("1b 정상 재검출 모터 명령: 복구 켜기 / 끄기 동일", sent_on == arm.sent)

    # 2. 40 mm 밖으로 옮긴 단일 대상 (LOOK 에 보임)
    ex, arm, calls, by_id = make([[row("cube", 140, 70), row("battery", 230, -40)]])
    st = run(ex, by_id)
    rc = (st.get("recoveries") or [{}])[0]
    check("2 이동된 단일 대상: LOOK 전체에서 찾아 기존 파지 경로 -> ok", st["result"] == "ok" and rc.get("result") == "recovered"
          and rc.get("to_xy") == [140, 70] and rc.get("from_xy") == [200, 0] and u"LOOK" in rc.get("via", ""), (st["result"], rc))
    check("2b 결과 확인 (verify_gone) 은 새 좌표 기준", calls["gone"] and calls["gone"][-1][:2] == (140, 70), calls["gone"])
    check("2c 다중 시점 탐색은 안 씀 (LOOK 에서 찾음)", calls["scan"] == 0)
    check("2d 실행 표에 복구 기록 (새 위치)", u"새 위치 (140, 70)" in (st["tasks"][-1].get("recover") or u""), st["tasks"][-1])

    # 3. LOOK 에 없음 -> 다중 시점 탐색 1 회로 찾음 (회전 시점 대표)
    ex, arm, calls, by_id = make([[row("battery", 230, -40)]], scan=[dict(id=9, name="cube", x=120.0, y=-110.0, rep_s1=70.0, graspable=True)])
    got = []
    ex.rot_locate = lambda o, s1, b: (got.append((o["x"], o["y"], s1)) or
                                      ((None, "cube", row("cube", 120, -110)[2], 120.0, -110.0, {}), []))
    st = run(ex, by_id)
    rc = (st.get("recoveries") or [{}])[0]
    check("3 LOOK 에 없음 -> 다중 시점 탐색 1 회 (1 회차) -> 새 위치 회전 시점 재검출 -> ok",
          st["result"] == "ok" and calls["scan"] == 1 and calls.get("scan_rounds") == 1 and got and got[0] == (120.0, -110.0, 70.0)
          and rc.get("result") == "recovered", (st["result"], calls, got, rc))
    check("3b 결과 확인은 새 좌표 · 회전 시점", calls["gone"] and calls["gone"][-1] == (120, -110, 70.0), calls["gone"])

    # 4. 완전히 사라짐 (LOOK · 다중 시점 모두 없음) -> 기존 실패 + 복구 실패 이유, 파지 모터 명령 없음
    ex, arm, calls, by_id = make([[row("battery", 230, -40)]], scan=[dict(id=9, name="battery", x=230.0, y=-40.0, rep_s1=90.0, graspable=True)])
    st = run(ex, by_id)
    r = st["results"][0]
    check("4 사라짐: 기존 실패 문장 + 복구 실패 이유, 파지 안 함", r.startswith(u"실패: cube 를 (200, 0) 근처 40 mm 안에서 찾지 못함")
          and u"이동 복구 실패: 다중 시점 탐색에도 같은 라벨 없음" in r and not arm.sent and calls["scan"] == 1, (r, arm.sent))

    # 5. 같은 종류 후보 복수 (LOOK) -> 모호: 잡지 않음
    ex, arm, calls, by_id = make([[row("cube", 140, 70), row("cube", 150, -80)]])
    st = run(ex, by_id)
    check("5 후보 2 개 -> 대상 불확실로 실패, 파지 없음", u"후보 2 개" in st["results"][0] and not arm.sent and calls["scan"] == 0, (st["results"], arm.sent))
    ex, arm, calls, by_id = make([[]], scan=[dict(id=1, name="cube", x=120.0, y=-110.0, rep_s1=70.0, graspable=True),
                                             dict(id=2, name="cube", x=130.0, y=110.0, rep_s1=110.0, graspable=True)])
    st = run(ex, by_id)
    check("5b 다중 시점 탐색 후보 2 개 -> 대상 불확실, 파지 없음", u"후보 2 개" in st["results"][0] and not arm.sent, st["results"])

    # 6. 다른 종류만 발견 -> 다른 물체를 잡지 않음
    ex, arm, calls, by_id = make([[row("battery", 140, 70)]], scan=[dict(id=1, name="battery", x=140.0, y=70.0, rep_s1=90.0, graspable=True)])
    st = run(ex, by_id)
    check("6 다른 종류만 -> 실패, 파지 없음", st["results"][0].startswith(u"실패") and not arm.sent, st["results"])
    # 6b 불량품은 세부 종류까지 일치
    DC = dict(id=0, name="defective item:cup", x=200.0, y=0.0, rep_s1=90.0)
    ex, arm, calls, by_id = make([[row("defective item:ball", 140, 70)]], scan=[], scene=[DC])
    st = run(ex, by_id, DC)
    check("6b 불량 컵 대상에 불량 공만 -> 잡지 않음 (세부 종류 일치 필요)", st["results"][0].startswith(u"실패") and not arm.sent, st["results"])
    ex, arm, calls, by_id = make([[row("defective item:cup", 140, 70)]], scene=[DC])
    st = run(ex, by_id, DC)
    check("6c 불량 컵 이동 -> 같은 세부 종류 찾아 ok", st["result"] == "ok" and st["recoveries"][0]["result"] == "recovered", (st["result"], st.get("recoveries")))

    # 7. 시간 부족 · 정지 요청 -> 기존 종료 조건 (복구 시작 안 함)
    def shrink(ex_):
        ex_.deadline = ex_.clock() + 10.0                          # 첫 재검출 뒤 남은 시간 10 s < 물체 예산 45 s
        return [row("cube", 140, 70)]
    ex, arm, calls, by_id = make([shrink, [row("cube", 140, 70)]])
    ex.deadline = ex.clock() + 170.0
    st = run(ex, by_id)
    check("7 시간 부족 -> timeout (복구 탐색 · 파지 안 함)", st["result"] == "timeout" and not arm.sent and calls["obs"] == 1
          and st["recoveries"][0]["result"] == "exception", (st["result"], calls, st.get("recoveries")))

    def stop(ex_):
        ex_.stop.set()
        return [row("cube", 140, 70)]
    ex, arm, calls, by_id = make([stop, [row("cube", 140, 70)]])
    st = run(ex, by_id)
    check("7b 정지 요청 -> stopped (복구 안 함)", st["result"] == "stopped" and not arm.sent, (st["result"], arm.sent))

    # 8. 복구 후 기존 결과 검증: 원래 자리 (새 위치) 에 그대로 -> 기존 재시도 · 실패 처리
    ex, arm, calls, by_id = make([[row("cube", 140, 70)]], gone=False)
    st = run(ex, by_id)
    check("8 복구 후 놓았는데 새 위치에 그대로 -> 기존 재시도 (최대 %d 회) 후 실패, 확인은 새 좌표" % (1 + RE.MAX_RETRY),
          st["results"][0].startswith(u"실패: cube 파지 %d회 실패" % (1 + RE.MAX_RETRY)) and all(g[:2] == (140, 70) for g in calls["gone"])
          and len(calls["gone"]) == 1 + RE.MAX_RETRY, (st["results"], calls["gone"]))
    ex, arm, calls, by_id = make([[row("cube", 140, 70)]], gone=None)
    st = run(ex, by_id)
    check("8b 복구 후 확인 못 함 -> 미확인 (성공 아님)", st["results"][0].startswith(u"미확인"), st["results"])

    # 9. 복구 꺼짐 -> 기존 동작 (같은 문장, 추가 관측 없음)
    RE.RECOVER_MOVED = False
    ex, arm, calls, by_id = make([[row("cube", 140, 70)]])
    st = run(ex, by_id)
    RE.RECOVER_MOVED = True
    check("9 꺼짐 -> 기존 실패 문장 그대로, 관측 1 회, 복구 기록 없음",
          st["results"][0] == u"실패: cube 를 (200, 0) 근처 40 mm 안에서 찾지 못함" and calls["obs"] == 1 and not st.get("recoveries")
          and not arm.sent, (st["results"], calls))
    check("9b 꺼짐 -> 실행 표에 '안 함: 설정 꺼짐'", st["tasks"][-1].get("recover") == u"안 함: 설정 꺼짐", st["tasks"][-1])
    # 회전 시점 대표 물체 못 찾음 (기존 '보류') 도 꺼짐이면 그대로
    RE.RECOVER_MOVED = False
    ex, arm, calls, by_id = make([[row("battery", 230, -40)]], scene=[dict(CUBE, rep_s1=70.0)])

    def rot_nf(o, s1, b):
        raise RE.NotFound(u"cube 를 BASE_RIGHT 에서 (200, 0) 근처 40 mm 안에 못 찾음")
    ex.rot_locate = rot_nf
    st = run(ex, by_id, dict(CUBE, rep_s1=70.0))
    RE.RECOVER_MOVED = True
    check("9c 꺼짐 · 회전 시점 못 찾음 -> 기존 보류 문장 그대로",
          st["results"][0] == u"보류: 파지 전 판단 보류: cube 재검출 실패 (cube 를 BASE_RIGHT 에서 (200, 0) 근처 40 mm 안에 못 찾음)", st["results"])

    # 10. 복구 대상이 아닌 경우 (구분)
    ex, arm, calls, by_id = make([[row("cube", 200, 0)], [], [row("cube", 140, 70)]], grip=134.0)
    st = run(ex, by_id)
    check("10 빈손 재시도 뒤 못 찾음 -> 복구 안 함 (파지 전 첫 재검출만)", not st.get("recoveries") and st["results"][0].startswith(u"실패: cube 를")
          and u"빈손" in st["tasks"][-1].get("recover", u""), (st["results"], st["tasks"][-1].get("recover")))
    ex, arm, calls, by_id = make([[row("cube", 140, 70)]], scene=[CUBE, dict(id=1, name="cube", x=150.0, y=-80.0, rep_s1=90.0)])
    st = run(ex, by_id)
    check("10b 처음 장면에 같은 라벨 2 개 -> 복구 안 함 (단일 대상만)", not st.get("recoveries") and u"같은 라벨 2 개" in st["tasks"][-1].get("recover", u""),
          st["tasks"][-1])
    ex, arm, calls, by_id = make([[row("cube", 205, 0), row("cube", 196, 3)]])
    st = run(ex, by_id)
    check("10c 모호 (같은 종류 둘 비슷한 거리) -> 기존 실패, 복구 안 함", u"비슷한 거리" in st["results"][0] and not st.get("recoveries"), st["results"])
    ex, arm, calls, by_id = make([None])
    ex.observe = lambda: (_ for _ in ()).throw(RE.SensorError(u"관측 결과 없음"))
    st = run(ex, by_id)
    check("10d 카메라 오류 -> sensor_error (복구 안 함)", st["result"] == "sensor_error" and not st.get("recoveries"), st["result"])
    ex, arm, calls, by_id = make([[row("cube", 140, 70)]])
    ex.state["tasks"] = []
    ex._recovered.add(0)
    st = run(ex, by_id)
    check("10e 같은 물체 두 번째 복구 없음 (물체당 1 회)", u"이미 복구 시도함" in st["tasks"][-1].get("recover", u""), st["tasks"][-1])
    # Dry-run: LOOK 전체만 (회전 탐색 안 함)
    ex, arm, calls, by_id = make([[row("battery", 230, -40)]], motion=False)
    st = run(ex, by_id)
    check("10f Dry-run: LOOK 에 없으면 다중 시점 탐색 안 함 (모터 없음)", calls["scan"] == 0 and u"Dry-run" in st["results"][0], st["results"])
    ex, arm, calls, by_id = make([[row("cube", 140, 70)]], motion=False)
    st = run(ex, by_id)
    check("10g Dry-run: LOOK 이동 대상 -> 새 위치로 사전 점검 통과 (모터 명령 없음)", st["result"] == "ok" and not arm.sent
          and st["recoveries"][0]["to_xy"] == [140, 70], (st["result"], arm.sent))
finally:
    MV.Scanner, MV.fuse = ORIG_SCANNER, ORIG_FUSE

print("\n%s (실패 %d)" % ("통과" if not FAILS else "실패", len(FAILS)))
sys.exit(1 if FAILS else 0)
