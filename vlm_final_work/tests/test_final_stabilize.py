# -*- coding: utf-8 -*-
"""대회 당일 안정화 시험 (2026-12-08): I2 타임아웃 · Gemini 실패 대체 · I3 사전 검사 생략 · I4 재검출 실패 진단 · 시간 기록
Mock 만 (모터 · 카메라 · 외부 API 없음)
  cd ~/project/vlm_final_work && python3 tests/test_final_stabilize.py"""
import io
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "tests"))
os.chdir(HERE)
from _fixtures import FakeArm, ctx_of, row  # noqa: E402
import requests  # noqa: E402
import robot_executor as RE  # noqa: E402
RE.RECOVER_MOVED = False                                  # 이 시험은 이동 복구 (C2) 이전의 기존 동작을 확인 (복구는 tests/test_recover_moved.py)

FAILS = []


def check(name, cond, info=""):
    print(("PASS " if cond else "FAIL ") + name + ("" if cond else "  " + str(info)[:300]))
    if not cond:
        FAILS.append(name)


RE.DIAG_LOG = None                                          # 시험 기록이 실제 진단 로그에 섞이지 않게


def env_val(code, **env):
    r = subprocess.run([sys.executable, "-c", code], cwd=HERE, env=dict(os.environ, **env),
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return r.stdout.decode().strip().splitlines()[-1] if r.stdout else r.stderr.decode()[-300:]


# ---- I2 타임아웃
check("I2-1 검사 대기 기본 10 s", env_val("import inspector; print(inspector.TIMEOUT)") == "10.0")
check("I2-2 검사 대기 환경 변수로 바꿈 (INSPECT_TIMEOUT=7)", env_val("import inspector; print(inspector.TIMEOUT)", INSPECT_TIMEOUT="7") == "7.0")
import command_web as CW  # noqa: E402
check("I2-3 계획 대기 기본 20 s", CW.PLANNER_TIMEOUT == 20.0, CW.PLANNER_TIMEOUT)
seen = {}


def slow(*a, **k):
    seen["timeout"] = k.get("timeout")
    raise requests.exceptions.Timeout("mock")


orig = CW.requests.post
CW.requests.post = slow
try:
    out, err = CW.ask_planner(u"큐브를 왼쪽에", [dict(id=0, name="cube", x=200, y=0, conf=0.9)], {"left": (0, 0)}, None)
finally:
    CW.requests.post = orig
check("I2-4 계획기 시간 초과 -> 계획 없음 (None, 사유) = 호출부가 규칙 계획기로 대체", out is None and u"20" in err and seen["timeout"] == 20.0,
      (out, err, seen))


class R503(object):
    status_code = 503

    def json(self):
        return {"error": "Gemini 요청 한도 초과"}


CW.requests.post = lambda *a, **k: R503()
try:
    out, err = CW.ask_planner(u"큐브를 왼쪽에", [dict(id=0, name="cube", x=200, y=0, conf=0.9)], {"left": (0, 0)}, None)
finally:
    CW.requests.post = orig
check("I2-5 503 -> 계획 없음 (규칙 계획기 대체)", out is None and u"503" in err, err)


def conn(*a, **k):
    raise requests.exceptions.ConnectionError("mock")


CW.requests.post = conn
try:
    out, err = CW.ask_planner(u"큐브를 왼쪽에", [], {"left": (0, 0)}, None)
finally:
    CW.requests.post = orig
check("I2-6 연결 실패 -> 계획 없음 (규칙 계획기 대체)", out is None and err, err)
src = io.open("command_web.py", encoding="utf-8").read()
i_fb, i_val = src.index(u'res["planner_source"] = u"rule (Gemini 실패'), src.index(u"errs = validate(plan, objects, boxes, cmd)")
check("I2-7 규칙 계획기 대체 계획도 같은 검증기를 거친 뒤 실행", i_fb < i_val)

# ---- I3 전체 탐색이면 LOOK 사전 검사 생략 (판단 why 가 검사보다 앞)
i_why = src.index(u"why = None")
i_skip = src.index(u'res["inspect_skipped"]')
i_insp = src.index(u"RC.inspect_rows(rows")
check("I3-1 다중 관측 판단이 검사보다 먼저", i_why < i_skip < i_insp)
check("I3-2 생략 조건은 why (통합 장면으로 바뀌는 경우) 일 때만", u"if VB.wants_inspect(cmd) and rows and why:" in src)
check("I3-3 L5 수준 표시 · 결과 확인 · 재요청 경로는 그대로",
      u'level=("L5" if (VB.wants_inspect(cmd)' in src and u"feedback=\"; \".join(errs)" in src and u"verify_gone" in io.open("robot_executor.py", encoding="utf-8").read())

# ---- 시간 기록
for k in (u'["look_obs_s"]', u'["plan_wall_s"]', u'["exec_s"]', u'["elapsed_s"]', u'rec["timing"]'):
    check(u"T 시간 기록 %s" % k, k in src)


# ---- I4 재검출 실패 진단 (판단 · 거리 · 결과 문자열은 그대로)
def make_ex(rows):
    ex = RE.Executor(ctx_of(FakeArm()), False)
    rep = []
    ex.report = lambda *a, **k: rep.append((a, k))
    ex.observe = lambda: rows
    ex.verify_gone = lambda *a: True
    return ex, rep


ex, rep = make_ex([row("cube", 290, 0), row("battery", 205, 5)])
res = ex._object(dict(id=4, name="cube", x=200.0, y=0.0, rep_s1=90.0), "left", {}, [])
d = (ex.state.get("diag") or [{}])[0]
check("I4-1 결과 문자열 그대로 (40 mm 안 못 찾음 -> 실패)", res.startswith(u"실패: cube 를 (200, 0) 근처 40 mm 안에서 찾지 못함"), res)
check("I4-2 진단: 같은 종류는 멀리 (SAME_CLASS_FAR, 90 mm), 다른 종류 근처 (battery 7 mm)",
      d.get("code") == "SAME_CLASS_FAR" and abs(d["nearest_same"]["dist_mm"] - 90) < 1 and d["nearest_other"]["label"] == "battery"
      and d["nearest_other"]["dist_mm"] < 8 and d["target_id"] == 4 and d["after_failed_grasp"] is False, d)
check("I4-3 진단 한 줄만 보고", sum(1 for a, k in rep if a and u"진단" in a[0]) == 1)
ex, rep = make_ex([row("battery", 205, 5)])
ex._object(dict(id=5, name="cube", x=200.0, y=0.0, rep_s1=90.0), "left", {}, [])
check("I4-4 같은 종류 없음 + 다른 종류 근처 -> OTHER_CLASS_NEAR", ex.state["diag"][0]["code"] == "OTHER_CLASS_NEAR", ex.state.get("diag"))
ex, rep = make_ex([])
ex._object(dict(id=6, name="cube", x=200.0, y=0.0, rep_s1=90.0), "left", {}, [])
check("I4-5 검출 없음 -> NO_DETECTION", ex.state["diag"][0]["code"] == "NO_DETECTION")
# 회전 대표 물체: LOOK 먼저 찾기 실패는 진단 기록 안 함 (정상 경로)
ex, rep = make_ex([row("battery", 230, 40)])
ex.rot_locate = lambda o, s1, by_id: ((None, "cube", row("cube", 173, -106)[2], 173.0, -106.0, {}), [])
ex._object(dict(id=7, name="cube", x=173.0, y=-106.0, rep_s1=70.0), "left", {}, [])
check("I4-6 회전 대표 물체의 LOOK 사전 찾기 실패는 진단 기록 없음 (과도한 기록 방지)", not ex.state.get("diag"), ex.state.get("diag"))
# 빈손 뒤 못 찾음 -> after_failed_grasp
ex, rep = make_ex([row("cube", 290, 0)])
ex._attempt = 1
ex._diag_obj = dict(id=8)
try:
    ex.locate("cube", (200.0, 0.0), ex.observe())
except RE.ExecAbort:
    pass
check("I4-7 앞선 빈손 시도 뒤 실패 표시", ex.state["diag"][0]["after_failed_grasp"] is True and ex.state["diag"][0]["prior_attempts"] == 1)
check("I4-8 물체별 시간 기록 코드 (tasks[].t_s)", u'["t_s"] = round(time.monotonic() - t_obj, 1)' in io.open("robot_executor.py", encoding="utf-8").read())

print("\n%s (실패 %d)" % ("통과" if not FAILS else "실패", len(FAILS)))
sys.exit(1 if FAILS else 0)
