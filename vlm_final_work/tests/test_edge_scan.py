# -*- coding: utf-8 -*-
"""2026-12-08 화면 잘림 · 회전 차단 처리 시험 (Mock, 모터 · 카메라 없음)
  A. 잘림만으로 파지 보류하지 않음 (07:25 · 07:32 비타500 오른쪽 · 위 귀퉁이, 07:38 종이컵 왼쪽 · 위 귀퉁이 재현)
     - 위치 불안정 · 못 찾음 · 클래스 충돌은 그대로 막음
  B. 전체 탐색: 물체 근접으로 막힌 회전만 건너뛰고 계속, 지나온 구간으로는 LOOK 복귀. 다른 사유 (작업대 · 베이스) 는 그대로 중단
  cd ~/project/vlm_final_work && python3 tests/test_edge_scan.py"""
import io
import os
import sys
import types

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "tests"))
os.chdir(HERE)
from _fixtures import FakeArm, ctx_of, row, LOOK  # noqa: E402
import multi_view as MV  # noqa: E402
import robot_executor as RE  # noqa: E402
RE.RECOVER_MOVED = False                                  # 이 시험은 이동 복구 (C2) 이전의 기존 동작을 확인 (복구는 tests/test_recover_moved.py)

FAILS = []


def check(name, cond, info=""):
    print(("PASS " if cond else "FAIL ") + name + ("" if cond else "  " + str(info)[:300]))
    if not cond:
        FAILS.append(name)


def cut_row(label, x, y, box, **info):
    r = row(label, x, y)
    r[0].box = box
    r[5].update(info, intact=False, edge=1)                 # _fixtures.row 은 intact=True 로 만든다 -> 잘린 상태로 덮어씀
    return r


def make_ex(arm, motion, rows):
    ex = RE.Executor(ctx_of(arm), motion)
    reports = []
    ex.report = lambda *a, **k: reports.append((a, k))
    ex.observe = lambda: rows
    ex.verify_gone = lambda r, s1, by_id: True
    return ex, reports


# ---- A. 잘림
CASES = [("Vita 500", 187, -33, [400.0, 0.0, 639.0, 300.0], "오른쪽 · 위 귀퉁이 (07:25 / 07:32)"),
         ("paper cup", 210, 42, [0.0, 0.0, 180.0, 260.0], "왼쪽 · 위 귀퉁이 (07:38 / 07:39)")]
for name, x, y, box, what in CASES:
    arm = FakeArm()
    ex, reports = make_ex(arm, False, [cut_row(name, x, y, box)])
    res = ex._object(dict(id=0, name=name, x=float(x), y=float(y), rep_s1=90.0), "left", {}, [])
    check("A1 %s %s -> 보류 아님 (Dry-run 사전 점검 통과)" % (name, what), res == u"ok", res)
    check("A2 %s 잘림은 경고로 기록" % name, any(u"잘림" in (a[0] if a else u"") for a, k in reports), reports[:3])
# 클래스 충돌은 여전히 보류 (잘림 완화가 클래스 판단까지 바꾸지 않음)
arm = FakeArm()
r = cut_row("Vita 500", 187, -33, [400.0, 0.0, 639.0, 300.0])
r[5].update(class_status="conflict", class_reason=u"Vita 500 vs defective item")
ex, _ = make_ex(arm, False, [r])
res = ex._object(dict(id=0, name="Vita 500", x=187.0, y=-33.0, rep_s1=90.0), "left", {}, [])
check("A3 클래스 충돌은 그대로 보류", res.startswith(u"보류"), res)
# 위치 불안정은 그대로 막음
r = cut_row("Vita 500", 187, -33, [400.0, 0.0, 639.0, 300.0])
r[5].update(stable=False, spread=25.0)
ex, _ = make_ex(FakeArm(), False, [r])
res = ex._object(dict(id=0, name="Vita 500", x=187.0, y=-33.0, rep_s1=90.0), "left", {}, [])
check("A4 위치 불안정은 그대로 막음 (보류 · 실패)", res != u"ok", res)
# 못 찾음은 그대로 막음
ex, _ = make_ex(FakeArm(), False, [cut_row("Vita 500", 260, 60, [400.0, 0.0, 639.0, 300.0])])
res = ex._object(dict(id=0, name="Vita 500", x=187.0, y=-33.0, rep_s1=90.0), "left", {}, [])
check("A5 40 mm 안에서 못 찾음은 그대로 막음", res != u"ok", res)
src = io.open("robot_executor.py", encoding="utf-8").read()
check("A6 회전 재확인의 '잘린 좌표로 파지하지 않음' 거부 제거 (LOOK 과 같은 기준)", u"잘린 좌표로 파지하지 않음" not in src)
src = io.open("multi_view.py", encoding="utf-8").read()
check("A7 전체 탐색 결과: 잘림만으로 hold 하지 않음", u'hold.append(u"심하게 잘린 좌표만 있음' not in src)


# ---- B. 전체 탐색 회전 차단
class Arm(FakeArm):
    pass


def scanner(block):
    arm = FakeArm()
    c = ctx_of(arm)
    sc = MV.Scanner(c, True, None, lambda text, **kw: None, sweep_ok=True)
    sc.capture = lambda s1, shots=None: dict(s1=float(s1), name=MV.view_name(s1), dets=[], jpeg=None, t_capture=0.0)
    orig = MV.sweep_check

    def fake(cur, target, objects, observed):
        return block(cur, target, objects)
    MV.sweep_check = fake
    return sc, arm, orig


known = [dict(x=168.0, y=-18.0, h=128.0, name="defective item:vita")]
# B1: 90 -> 110 이 물체 근접으로 막힘 -> 110 만 건너뛰고 70 촬영 후 LOOK 복귀
sc, arm, orig = scanner(lambda cur, t, objs: (False, u"회전 경로가 defective item:vita (168, -18, 높이 128 mm) 와 가까움", None)
                        if (abs(t[0] - 110) < 1 and objs) else (True, "", None))
try:
    views = sc.scan(MV.FULL_SCAN, known, rounds=2)
    names = [v["name"] for v in views]
    check("B1 막힌 회전 (BASE_LEFT) 만 건너뛰고 탐색 계속", "BASE_LEFT" not in names and "BASE_RIGHT" in names and "LOOK" in names, names)
    check("B2 건너뛴 시점 · 이유 기록", sc.skipped and all(s["view"] == "BASE_LEFT" for s in sc.skipped), sc.skipped)
    check("B3 끝에 LOOK 복귀", abs(arm._arm.pose[0] - 90) < 1, arm._arm.pose)
finally:
    MV.sweep_check = orig
# B4: 70 -> 90 복귀가 (70 에서 새로 본 물체 때문에) 막혀도, 이번 탐색에서 지나온 구간이면 되돌아옴
calls = []


def blk(cur, t, objs):
    calls.append((round(cur[0]), round(t[0]), len(objs)))
    if abs(t[0] - 90) < 1 and cur[0] < 85 and objs:            # 70 -> 90 복귀를 물체 근접으로 막음
        return False, u"회전 경로가 paper cup (160, -45, 높이 70 mm) 와 가까움", None
    return True, "", None


sc, arm, orig = scanner(blk)
try:
    views = sc.scan(MV.FULL_SCAN, known, rounds=1)
    check("B4 지나온 구간 (90 -> 70) 으로는 LOOK 복귀 (물체 근접 검사 생략)", abs(arm._arm.pose[0] - 90) < 1 and not sc.skipped, (arm._arm.pose, sc.skipped, calls))
finally:
    MV.sweep_check = orig
# B5: 작업대 · 베이스 경로 거부는 그대로 탐색 중단
sc, arm, orig = scanner(lambda cur, t, objs: (False, u"경로 검사 거부: 작업대 높이", None) if abs(t[0] - 110) < 1 else (True, "", None))
try:
    try:
        sc.scan(MV.FULL_SCAN, known, rounds=1)
        check("B5 작업대 · 베이스 경로 거부는 탐색 중단 (기존)", False)
    except MV.ScanBlocked:
        check("B5 작업대 · 베이스 경로 거부는 탐색 중단 (기존)", False, "ScanBlocked 로 건너뜀")
    except MV.ScanAbort:
        check("B5 작업대 · 베이스 경로 거부는 탐색 중단 (기존)", True)
finally:
    MV.sweep_check = orig

print("\n%s (실패 %d)" % ("통과" if not FAILS else "실패", len(FAILS)))
sys.exit(1 if FAILS else 0)
