# -*- coding: utf-8 -*-
"""2026-12-08 대회 당일 실패 재현 · 회귀 (Mock, 모터 · 카메라 · 계획기 서버 없음)
  A. 06:44 규칙 계획기: '비타500을 왼쪽' 에 불량 비타500 까지 넣음 -> 검증기 거부
  B. 06:48 비타500 conf 0.95 인데 귀퉁이 잘림으로 클래스 weak (v11)
  C. 설정: 전체 탐색 회차, 모델별 값 (v9 는 기존 값 유지)
  D. Gemini 실패 사유 기록 · 회전 경로 확인 기본값
  cd ~/project/vlm_final_work && python3 tests/test_day_fixes.py"""
import io
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
os.chdir(HERE)
FAILS = []


def check(name, cond, info=""):
    print(("PASS " if cond else "FAIL ") + name + ("" if cond else "  " + str(info)[:300]))
    if not cond:
        FAILS.append(name)


# ---- A. 규칙 계획기
import vla_bridge as VB  # noqa: E402
import validator as VAL  # noqa: E402
SCENE = [dict(id=0, name="cube", x=163, y=58), dict(id=1, name="defective item:vita", x=182, y=39),
         dict(id=2, name="eraser", x=179, y=-8), dict(id=3, name="Vita 500", x=195, y=-31), dict(id=4, name="battery", x=173, y=-37)]
cmd = u"지우개를 오른쪽에 넣고 비타500을 왼쪽에 넣어"
plan, _ = VB.rule_plan(cmd, SCENE)
ids = [(s["object_id"], s["box"]) for s in plan["steps"]]
check("A1 06:44 명령: 지우개 -> 오른쪽, 정상 비타500 만 -> 왼쪽", ids == [(2, "right"), (3, "left")], plan)
check("A2 검증기 통과", VAL.validate(plan, SCENE, ["left", "right"], cmd) == [], VAL.validate(plan, SCENE, ["left", "right"], cmd))
plan, _ = VB.rule_plan(u"불량품은 오른쪽, 정상품은 왼쪽으로 분류해", SCENE)
check("A3 '불량' 을 말한 명령은 불량 비타500 을 불량으로 (기존 동작)", (1, "right") in [(s["object_id"], s["box"]) for s in plan["steps"]], plan)
plan, _ = VB.rule_plan(u"비타500을 왼쪽에 넣어", [dict(id=1, name="defective item:vita", x=182, y=39)])
check("A4 불량 비타500 만 있으면 '비타500' 명령은 실행 계획 없음 (되묻기 · 거부)", not plan["steps"], plan)

# ---- B · C. 모델별 클래스 설정 (별도 프로세스: 설정은 import 때 읽음)
code = u"""
import multi_view as MV
ev = [dict(cls="Vita 500", conf=0.95, cut=2, view="LOOK", shot=0), dict(cls="Vita 500", conf=0.95, cut=2, view="LOOK", shot=1),
      dict(cls="Vita 500", conf=0.96, cut=2, view="BASE_RIGHT", shot=0)]
ev2 = [dict(cls="table tennis ball", conf=0.92, cut=0, view="LOOK", shot=0), dict(cls="paper cup", conf=0.81, cut=2, view="BASE_LEFT", shot=0)]
print(MV.class_decide(ev)["status"] if isinstance(MV.class_decide(ev), dict) else MV.class_decide(ev)[1], MV.SCAN_ROUNDS, MV.STRONG_MAX_CUT)
r = MV.class_decide(ev2); print(r["final"] if isinstance(r, dict) else r[0], r["status"] if isinstance(r, dict) else r[1])
"""
def run(model):
    r = subprocess.run([sys.executable, "-c", code], cwd=HERE, env=dict(os.environ, VLM_MODEL=model),
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return (r.stdout.decode("utf-8") + r.stderr.decode("utf-8")).split()
v11, v9 = run("v11"), run("v9")
check("B1 v11: 비타500 conf 0.95 귀퉁이 잘림만 있어도 클래스 confirmed", v11[:1] == ["confirmed"], v11)
check("B2 v9: 기존과 같이 weak (모델별 분리)", v9[:1] == ["weak"], v9)
check("B3 v11: 온전한 탁구공 vs 잘린 종이컵 -> 탁구공 confirmed (기존 규칙 유지)", v11[3:6] == ["table", "tennis", "ball"] and v11[6:7] == ["confirmed"], v11)
check("C1 전체 탐색 회차 2 (설정)", v11[1:2] == ["2"] and v9[1:2] == ["2"], (v11, v9))
check("C2 v9 클래스 근거 잘림 한도 1 (기존), v11 은 2", v9[2:3] == ["1"] and v11[2:3] == ["2"], (v11, v9))

# ---- D. 기록 · 화면 기본값
src = io.open("command_web.py", encoding="utf-8").read()
check("D1 실행 기록에 계획기 출처 (Gemini 실패 사유) 저장", '"planner_source": res.get("planner_source")' in src)
check("D2 '회전 경로 확인' 기본 켬 (끄면 회전 안 함은 그대로)", 'id="rc" checked' in src and 'confirm_rotate:$(\'rc\').checked' in src)

print("\n%s (실패 %d)" % ("통과" if not FAILS else "실패", len(FAILS)))
sys.exit(1 if FAILS else 0)
