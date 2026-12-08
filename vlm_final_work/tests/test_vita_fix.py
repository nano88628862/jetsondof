# -*- coding: utf-8 -*-
"""비타500 위쪽 잘림 좌표 보정 시험 (Mock, 모터 · 카메라 없음)
  cd ~/project/vlm_final_work && python3 tests/test_vita_fix.py"""
import json
import os
import sys
import tempfile
import types

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "tests"))
os.chdir(HERE)
for k in ("VLM_VITA_FIX", "VLM_TCP_CORR", "VLM_REACH_EXT"):
    os.environ.pop(k, None)
os.environ["VLM_TCP_CORR"] = "0"
os.environ["VLM_REACH_EXT"] = "0"
from _fixtures import FakeArm, ctx_of, row, a as A_ARGS, H, cam  # noqa: E402
import homography_move as HM  # noqa: E402
import robot_executor as RE  # noqa: E402
import vita_fix as VF  # noqa: E402

FAILS = []
RE.DIAG_LOG = None
RE.RECOVER_MOVED = False


def check(name, cond, info=""):
    print(("PASS " if cond else "FAIL ") + name + ("" if cond else "  " + str(info)[:400]))
    if not cond:
        FAILS.append(name)


def use(cfg):
    f = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)
    json.dump(dict(VF.DEFAULT, **cfg), f)
    f.close()
    VF.CFG_FILE = f.name


ORIG = VF.CFG_FILE
use(dict(enabled=True))
BOX_FAIL = [10, 0, 334, 382]                                     # 실측 (199.7, 17.0): 기존 (180.7, 18.0)
r = VF.compute("Vita 500", BOX_FAIL, H, cam, 180.7, 18.0)
check("1 실패 위치 실측 bbox: 보정 적용, x 199~202, y 기존 유지", r["applied"] and 199 <= r["x"] <= 202 and r["y"] == 18.0, r)
check("1b 불량 비타500 도 적용", VF.compute("defective item:vita", BOX_FAIL, H, cam, 180.7, 18.0)["applied"])
for name, box, why in (("cube", BOX_FAIL, u"비타500 아님"), ("Vita 500", [10, 20, 334, 382], u"위쪽 안 잘림"),
                       ("Vita 500", [0, 0, 330, 480], u"아래 변 잘림"), ("Vita 500", [0, 0, 330, 60], u"실측 범위"),
                       ("Vita 500", [0, 0, 330, 400], u"실측 범위")):
    r = VF.compute(name, box, H, cam, 180.0, 18.0)
    check(u"2 미적용: %s %s -> %s (좌표 그대로)" % (name, box, why), not r["applied"] and why in r["reason"] and (r["x"], r["y"]) == (180.0, 18.0), r)
r = VF.compute("Vita 500", [0, 0, 163, 218], H, cam, 194.5, 32.3)
check("3 왼쪽 잘림: 기본 설정이면 y 기존 유지", r["applied"] and r["y"] == 32.3, r)
use(dict(enabled=True, side_cut_bottom_y=True))
r = VF.compute("Vita 500", [0, 0, 163, 218], H, cam, 194.5, 32.3)
check("3b side_cut_bottom_y 켜면 하단 기반 y", r["applied"] and abs(r["y"] - 32.3) > 5, r)
use(dict(enabled=False))
check("4 꺼짐 -> 미적용", not VF.compute("Vita 500", BOX_FAIL, H, cam, 180.7, 18.0)["applied"])
use(dict(enabled=True))
os.environ["VLM_VITA_FIX"] = "0"
check("4b VLM_VITA_FIX=0 -> 미적용", not VF.compute("Vita 500", BOX_FAIL, H, cam, 180.7, 18.0)["applied"])
os.environ.pop("VLM_VITA_FIX")


# ---- 실행기: 파지 목표만 보정, 매칭 · 확인 · 중복 · 재시도 힌트는 기존 좌표
def vrow(x, y, box=BOX_FAIL, label="Vita 500"):
    rw = row(label, x, y)
    D = types.SimpleNamespace(box=list(box), conf=0.95, name=label)
    return (D,) + rw[1:]


def make(rows_seq, grip=100.0, gone=True):
    arm = FakeArm(grip=grip)
    ex = RE.Executor(ctx_of(arm), True)
    calls = dict(n=0, gone=[], plans=[])
    def observe():
        i = min(calls["n"], len(rows_seq) - 1)
        calls["n"] += 1
        return rows_seq[i]
    ex.observe = observe
    ex.verify_gone = lambda rr, s1, b: calls["gone"].append((round(rr[3], 1), round(rr[4], 1))) or gone
    orig = RE.plan_motion
    def pm(arm_, row_, rows_, place, tcp=True):
        calls["plans"].append((round(row_[3], 1), round(row_[4], 1), [(round(r[3]), round(r[4])) for r in rows_]))
        return orig(arm_, row_, rows_, place, tcp)
    RE.plan_motion = pm
    return ex, arm, calls, orig


O = dict(id=0, name="Vita 500", x=181.0, y=18.0, rep_s1=90.0)
ex, arm, calls, orig = make([[vrow(180.7, 18.0)]])
try:
    st = ex.run_steps([dict(object_id=0, box="left")], [O])
finally:
    RE.plan_motion = orig
t = st["tasks"][-1]
check("5 보정 적용 -> 파지 목표 x ~200 으로 계획 · 성공", st["result"] == "ok" and calls["plans"] and 199 <= calls["plans"][0][0] <= 202, (st["result"], calls["plans"]))
check("5b 이동 높이 계산의 '다른 물체' 에 대상 자신의 기존 검출 없음", all(abs(x - 181) > 5 or abs(y - 18) > 5 for x, y in calls["plans"][0][2][:-1]), calls["plans"][0][2])
check("5c 결과 확인 (verify_gone) 은 기존 좌표", calls["gone"] == [(180.7, 18.0)], calls["gone"])
check("5d 실행 기록에 기존 · 보정 좌표 · 보정량", u"기존 (181, 18) -> 파지 목표 (" in (t.get("vita_fix") or u""), t.get("vita_fix"))
done = []
ex, arm, calls, orig = make([[vrow(180.7, 18.0)]])
try:
    ex._object(dict(O), "left", {}, done)
finally:
    RE.plan_motion = orig
check("6 중복 작업 방지 기록은 기존 좌표", done and abs(done[0][0] - 180.7) < 0.1, done)
# 재시도: 빈손 -> 새 관측으로 다시 계산 (힌트 = 기존 좌표, 보정 중복 없음)
ex, arm, calls, orig = make([[vrow(180.7, 18.0)], [vrow(183.0, 17.0, box=[10, 0, 334, 370])]], grip=134.0)
try:
    st = ex.run_steps([dict(object_id=0, box="left")], [O])
finally:
    RE.plan_motion = orig
xs = [p[0] for p in calls["plans"]]
check("7 재시도마다 새 관측으로 보정 (기존 좌표 힌트로 매칭 성공, 이중 보정 없음)", len(xs) == 3 and all(195 <= x <= 210 for x in xs)
      and u"40 mm" not in (st["results"][0] if st.get("results") else u""), (xs, st.get("results")))
# 다른 물체 · 꺼짐: 모터 명령 기존과 같음
def run_label(label, x, y, box):
    a2 = FakeArm(grip=100.0)
    e2 = RE.Executor(ctx_of(a2), True)
    e2.observe = lambda: [vrow(x, y, box, label)]
    e2.verify_gone = lambda *q: True
    e2.run_steps([dict(object_id=0, box="left")], [dict(id=0, name=label, x=x, y=y, rep_s1=90.0)])
    return a2.sent
on_cube = run_label("cube", 200.0, 20.0, BOX_FAIL)
use(dict(enabled=False))
off_cube = run_label("cube", 200.0, 20.0, BOX_FAIL)
off_vita = run_label("Vita 500", 180.7, 18.0, BOX_FAIL)
use(dict(enabled=True))
on_vita_ok = run_label("Vita 500", 180.7, 18.0, [10, 20, 334, 382])         # 위쪽 안 잘림
check("8 다른 물체 (큐브) 는 켜고 끄든 같은 모터 명령", on_cube == off_cube)
check("8b 위쪽 안 잘린 비타500 은 기존 (꺼짐) 과 같은 모터 명령", on_vita_ok == run_label("Vita 500", 180.7, 18.0, [10, 20, 334, 382]))
check("8c 보정 적용 비타500 은 다른 명령 (꺼짐과 다름)", off_vita != run_label("Vita 500", 180.7, 18.0, BOX_FAIL))
VF.CFG_FILE = ORIG
check("9 저장소 설정: 켜짐 · 옆 잘림 y 끔 · 범위 72~382 · 실측 표", VF.load_cfg()["enabled"] is True and VF.load_cfg()["side_cut_bottom_y"] is False
      and (VF.load_cfg()["v_lo"], VF.load_cfg()["v_hi"]) == (72, 382) and len(VF.load_cfg()["table"]) == 6)
# 2 차 실측 (마커 85-93 사이, 93): 표 보간으로 하단 기반 + 보정
r = VF.compute("Vita 500", [152, 0, 332, 72], H, cam, 207.5, 8.4)
check("10 실측 x 278 (아래 변 72 px): 적용, 기존 207 -> 275~281", r["applied"] and 275 <= r["x"] <= 281, r)
r = VF.compute("Vita 500", [120, 0, 327, 140], H, cam, 201.3, 11.1)
check("10b 실측 x 261 (아래 변 140 px): 적용, 기존 201 -> 258~265", r["applied"] and 258 <= r["x"] <= 265, r)

print("\n%s (실패 %d)" % ("통과" if not FAILS else "실패", len(FAILS)))
sys.exit(1 if FAILS else 0)
