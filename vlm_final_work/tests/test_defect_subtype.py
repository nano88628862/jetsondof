# -*- coding: utf-8 -*-
"""불량 세부 종류 개선 시험 (Mock + 실제 손목 카메라 원본 사진, 모터 · 카메라 없음)
  cd ~/project/vlm_final_work && python3 tests/test_defect_subtype.py"""
import json
import os
import subprocess
import sys
import types

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "tests"))
os.chdir(HERE)
from _fixtures import FakeArm, ctx_of, row  # noqa: E402
import defect_rules_v2 as DR2  # noqa: E402
import homography_move as HM  # noqa: E402
import multi_view as MV  # noqa: E402
import robot_executor as RE  # noqa: E402
import vla_bridge as VB  # noqa: E402

FAILS = []


def check(name, cond, info=""):
    print(("PASS " if cond else "FAIL ") + name + ("" if cond else "  " + str(info)[:300]))
    if not cond:
        FAILS.append(name)


R = HM.DEFECT_RULES
F = lambda **k: dict(dict(width=50.0, brown=0.0, dark=0.0, vivid=0.0, white=0.0, round=None, white_all=0.0, lines=0), **k)
# 실제 사진에서 잰 특징 (tools/defect_eval.py, 2026-12-08)
check("1 비타 (갈색 · 어두움, 흰색 0.30 이하) -> vita 유지", DR2.classify(F(brown=0.506, dark=0.675, white=0.053, white_all=0.16, lines=0), R) == "vita")
check("1b 비타 (어두움 0.96) -> vita 유지", DR2.classify(F(brown=0.041, dark=0.959, white=0.008, white_all=0.30, lines=2), R) == "vita")
check("2 컵 안쪽 그늘 (어두움 0.48) 이지만 흰 바탕 -> cup (예전: vita)", DR2.classify(F(brown=0.034, dark=0.477, vivid=0.102, white=0.148, white_all=0.45, lines=0), R) == "cup")
check("3 직선 모서리 9 개 -> cube (흰 테이프 큐브, 예전: ball)", DR2.classify(F(vivid=0.137, white=0.479, white_all=0.55, lines=9, width=43.4), R) == "cube")
check("4 공 (흰 곡면, 직선 0) -> ball 유지", DR2.classify(F(vivid=0.005, white=0.97, white_all=0.8, lines=0, width=41.0), R) == "ball")
check("5 SUBTYPES 에 cup 추가", "cup" in DR2.SUBTYPES)


class D(object):
    def __init__(s):
        s.box, s.name, s.conf = [10, 10, 60, 60], "defective item", 0.9


orig = DR2.subtype
DR2.subtype = lambda img, box, H: ("unknown", F())
try:
    lab = VB.label_of_v2(D(), None, None)
    check("6 규칙이 모름 -> v1 로 억지 지정하지 않고 unknown", lab == "defective item:unknown", lab)
finally:
    DR2.subtype = orig

dets = [dict(name="defective item:ball", conf=0.9), dict(name="defective item:unknown", conf=0.95),
        dict(name="defective item:ball", conf=0.8), dict(name="defective item:cube", conf=0.92)]
n, sc = MV._subtype_vote(dets, dict(name="defective item:cube"))
check("7 여러 시점 투표: ball 2 표 > cube 1 표 (잘린 한 장이 뒤집지 못함)", n == "defective item:ball", (n, sc))
n, _ = MV._subtype_vote([dict(name="defective item:unknown", conf=0.9)], dict(name="defective item:unknown"))
check("7b 표가 없으면 그대로 (unknown)", n == "defective item:unknown")
n, _ = MV._subtype_vote([dict(name="cube", conf=0.9)], dict(name="cube"))
check("7c 정상품은 그대로", n == "cube")


def make_ex(rows):
    ex = RE.Executor(ctx_of(FakeArm()), False)
    rep = []
    ex.report = lambda *a, **k: rep.append((a, k))
    ex.observe = lambda: rows
    ex.verify_gone = lambda *a: True
    return ex, rep


ex, rep = make_ex([row("defective item:cup", 210, 20)])
ex.inspect_subtype = lambda o: ("cup", u"Gemini paper cup / dent_cup, 2.1 s")
res = ex._object(dict(id=0, name="defective item:unknown", x=210.0, y=20.0, rep_s1=90.0), "right", {}, [])
check("8 모름 -> Gemini 가 dent_cup -> 컵 파라미터로 진행", res == u"ok" and any(u"Gemini" in (a[0] if a else u"") for a, k in rep), (res, rep[:2]))
ex, rep = make_ex([row("defective item:cup", 210, 20)])
ex.inspect_subtype = lambda o: (None, u"Gemini unknown / unknown")
res = ex._object(dict(id=0, name="defective item:unknown", x=210.0, y=20.0, rep_s1=90.0), "right", {}, [])
check("9 Gemini 도 모름 -> 건너뜀 (억지 파지 안 함)", res.startswith(u"차단: 불량 세부 종류 불명"), res)
called = []
ex, rep = make_ex([row("defective item:ball", 210, 20)])
ex.inspect_subtype = lambda o: called.append(1) or ("ball", "")
ex._object(dict(id=0, name="defective item:ball", x=210.0, y=20.0, rep_s1=90.0), "right", {}, [])
check("10 종류가 정해진 불량품은 Gemini 를 부르지 않음 (시간)", not called)

# 실제 손목 카메라 원본 사진 (정답 = 사람이 입력한 종류)
if os.path.exists("log/defect_eval_set.json") and os.path.isdir(os.path.expanduser("~/project/vlm/retrain_raw/images")):
    r = subprocess.run([sys.executable, "tools/defect_eval.py"], cwd=HERE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    rows = json.load(open("log/defect_eval_rows.json"))
    ok = sum(x["v2"] == x["truth"] for x in rows)
    vita = [x for x in rows if x["truth"] == "vita"]
    check("11 실제 사진 %d 장: 규칙 정답 %d (85 %% 이상)" % (len(rows), ok), ok >= 0.85 * len(rows), ok)
    check("11b 비타 %d 장 모두 vita (기존 규칙 유지)" % len(vita), all(x["v2"] == "vita" for x in vita))
else:
    print("SKIP 11 실제 사진 없음")

print("\n%s (실패 %d)" % ("통과" if not FAILS else "실패", len(FAILS)))
sys.exit(1 if FAILS else 0)
