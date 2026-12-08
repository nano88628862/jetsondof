# -*- coding: utf-8 -*-
"""2026-12-08 실물 실패 재현 (Mock, 모터 · 카메라 없음)
  A. 08:50 · 08:52: 종이컵을 (182, 43) 에서 집은 뒤 비타500 (200, 48) 을 '이미 처리한 위치' 로 막음 (다른 종류인데 20 mm 안)
  B. 08:44 · 08:52: 대표 시점이 BASE_RIGHT 인 큐브를 회전 시점 좌표로 3 회 빈손 (LOOK 좌표 파지는 대부분 성공)
     -> LOOK 에서 다시 찾으면 LOOK 좌표 사용 (잘려도), 못 찾으면 기존처럼 회전 재검출
  cd ~/project/vlm_final_work && python3 tests/test_grasp_coord.py"""
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "tests"))
os.chdir(HERE)
from _fixtures import FakeArm, ctx_of, row  # noqa: E402
import robot_executor as RE  # noqa: E402

FAILS = []


def check(name, cond, info=""):
    print(("PASS " if cond else "FAIL ") + name + ("" if cond else "  " + str(info)[:300]))
    if not cond:
        FAILS.append(name)


def make_ex(rows, motion=False):
    ex = RE.Executor(ctx_of(FakeArm()), motion)
    reports = []
    ex.report = lambda *a, **k: reports.append((a, k))
    ex.observe = lambda: rows
    ex.verify_gone = lambda r, s1, by_id: True
    return ex, reports


# ---- A. 중복 작업 방지는 같은 종류만
ex, _ = make_ex([row("Vita 500", 200, 48)])
res = ex._object(dict(id=1, name="Vita 500", x=202.8, y=45.3, rep_s1=90.0), "left", {}, [(182.0, 43.0, "paper cup")])
check("A1 08:50 재현: 종이컵을 집은 자리 18 mm 옆 비타500 -> 막지 않음", res == u"ok", res)
ex, _ = make_ex([row("Vita 500", 200, 48)])
res = ex._object(dict(id=1, name="Vita 500", x=202.8, y=45.3, rep_s1=90.0), "left", {}, [(195.0, 45.0, "Vita 500")])
check("A2 같은 종류가 방금 처리한 자리에 그대로 있으면 막음 (기존 목적 유지)", u"이미 처리한 위치" in res, res)
done = []
ex, _ = make_ex([row("cube", 169, -15)])
ex._object(dict(id=2, name="cube", x=169.0, y=-15.0, rep_s1=90.0), "left", {}, done)
check("A3 처리한 자리 기록에 종류 포함", done and len(done[0]) == 3 and done[0][2] == "cube", done)

# ---- B. 회전 시점 대표 물체: LOOK 에서 먼저
called = []
ex, rep = make_ex([row("cube", 175, -58)])
ex.rot_locate = lambda o, s1, by_id: called.append(s1) or (_ for _ in ()).throw(AssertionError("회전 재검출 호출"))
res = ex._object(dict(id=3, name="cube", x=182.0, y=-57.0, rep_s1=70.0), "left", {}, [])
check("B1 08:44 재현: BASE_RIGHT 대표 큐브를 LOOK 에서 찾으면 LOOK 좌표로 (회전 없음)", res == u"ok" and not called, (res, called))
check("B2 LOOK 좌표 사용을 진행 기록에 남김", any(u"LOOK 좌표로 파지" in (a[0] if a else u"") for a, k in rep))
called = []
ex, rep = make_ex([row("battery", 230, 40)])                       # LOOK 에 큐브 없음
ex.rot_locate = lambda o, s1, by_id: (called.append(s1), ((None, "cube", ex.c["a"] and row("cube", 173, -106)[2], 173.0, -106.0, {}), []))[1]
res = ex._object(dict(id=3, name="cube", x=173.0, y=-106.0, rep_s1=70.0), "left", {}, [])
check("B3 LOOK 에서 못 찾으면 기존처럼 회전 자세 재검출", called == [70.0], (res, called))

print("\n%s (실패 %d)" % ("통과" if not FAILS else "실패", len(FAILS)))
sys.exit(1 if FAILS else 0)
