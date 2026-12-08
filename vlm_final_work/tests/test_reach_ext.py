# -*- coding: utf-8 -*-
"""작업 영역 확장 대체 경로 시험 (모터 · 카메라 없음)
  cd ~/project/vlm_final_work && python3 tests/test_reach_ext.py"""
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "tests"))
os.chdir(HERE)
os.environ.pop("VLM_REACH_EXT", None)
os.environ["VLM_TCP_CORR"] = "0"
from _fixtures import FakeArm, ctx_of, row  # noqa: E402
import reach_ext as RXT  # noqa: E402
import robot_executor as RE  # noqa: E402

FAILS = []
RE.DIAG_LOG = None
RE.RECOVER_MOVED = False


def check(name, cond, info=""):
    print(("PASS " if cond else "FAIL ") + name + ("" if cond else "  " + str(info)[:400]))
    if not cond:
        FAILS.append(name)


def use(cfg):
    f = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)
    json.dump(cfg, f)
    f.close()
    RXT.CFG_FILE = f.name


ORIG = RXT.CFG_FILE
EXT = {"enabled": True, "workspace": {"x": [0, 320], "y": [-280, 280], "z": [5, 300]}}


def run(label, x, y, box="left"):
    arm = FakeArm(grip=100.0)
    ex = RE.Executor(ctx_of(arm), True)
    ex.observe = lambda: [row(label, x, y)]
    ex.verify_gone = lambda *a: True
    st = ex.run_steps([dict(object_id=0, box=box)], [dict(id=0, name=label, x=float(x), y=float(y), rep_s1=90.0)])
    return st, arm.sent


cfg0 = RXT.load_cfg(ORIG)
check("1 저장소 설정 형식 (workspace x 320 · y +-280, enabled 는 운영 선택)", cfg0.get("workspace", {}).get("x") == [0, 320]
      and isinstance(cfg0.get("enabled"), bool))
FAR = ("cube", 300, 0)                                          # 손가락 끝 x > 300: 기존 WORKSPACE 거부, IK 는 있음
NORMAL = ("cube", 210, 30)
use(dict(EXT, enabled=False))
st, sent = run(*FAR)
check("2 꺼짐: 먼 물체는 기존처럼 사전 점검 실패 (모터 명령 없음)", st["results"][0].startswith(u"실패: 사전 점검") and not sent, st["results"])
base_ok, base_sent = run(*NORMAL)
use(EXT)
st, sent = run(*FAR)
t = st["tasks"][-1]
check("3 켜짐: 먼 물체 -> 확장 경로 (점검 · 정수 명령 점검 통과) -> 성공", st["result"] == "ok" and t.get("reach") == u"확장 경로" and sent,
      (st["results"], t.get("reach")))
plan = st["plans"][-1]
check("4 실제로 보낸 명령 = 점검한 명령 (같은 확장 작업 영역)", [p for p in plan["sent"]] == [p for p in plan["planned"]][:len(plan["sent"])])
ok_int = RE.check_prims([90, 120, 0, 0, 90], [(kd, [int(round(v)) for v in s] if kd == "move" else s) for kd, s in plan["planned"]])[0]
check("5 확장 경로는 정수 서보 명령으로도 check_prims 통과", ok_int)
st2, sent2 = run(*NORMAL)
check("6 켜져 있어도 기존 영역 물체는 기존 경로 그대로 (같은 모터 명령)", sent2 == base_sent and st2["result"] == "ok"
      and st2["tasks"][-1].get("reach") is None)
st, sent = run("cube", 340, 0)
check("7 IK 해가 없는 곳은 켜도 거부 (모터 명령 없음)", st["results"][0].startswith(u"실패") and not sent, st["results"])
os.environ["VLM_REACH_EXT"] = "0"
st, sent = run(*FAR)
check("8 VLM_REACH_EXT=0 -> 즉시 기존 동작", st["results"][0].startswith(u"실패: 사전 점검") and not sent)
os.environ.pop("VLM_REACH_EXT")
use(dict(EXT, enabled=False))
st, sent = run(*FAR)
check("9 enabled false 로 바꾸면 재시작 없이 기존 동작", st["results"][0].startswith(u"실패: 사전 점검") and not sent)
use(dict(EXT, workspace={"x": [0, 300]}))
check("10 잘못된 설정 (축 누락) -> 꺼짐으로 처리", RXT.workspace() is None)
RXT.CFG_FILE = ORIG

print("\n%s (실패 %d)" % ("통과" if not FAILS else "실패", len(FAILS)))
sys.exit(1 if FAILS else 0)
