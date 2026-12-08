# -*- coding: utf-8 -*-
"""14주차 팀 기능을 웹 실행 흐름 (command_web -> robot_executor) 에 잇는 모듈

    클래스 이름   웹 · Gemini · validator 는 YOLO 이름 ("table tennis ball", "defective item:vita")
                  planner_rule (규칙 계획기) 은 팀 이름 ("pingpong", defect 필드) -> rule_scene 으로 변환
    계획 대체     Gemini (노트북 planner_server) 가 연결 · 시간 · 서버 오류면 planner_rule.make_plan (같은 id 로 계획)
    불량 세부     defect_rules_v2.subtype 으로 HM.label_of 를 바꿔 끼운다 (homography_move 파일은 그대로)
                  확실하지 않으면 "defective item:unknown" -> 파지값이 없어 실행기가 집지 않는다
    VLM 검사      run_command.inspect_rows (inspector.inspect + fuse) - 상태 · 불량을 묻는 명령에서만
    sim14         ~/project/sim14 결과 (RESULTS.md · 그림 · 로그) 조회, 규칙 계획 미리보기, 시뮬레이터 실행 (mujoco 가 있을 때)
"""
from __future__ import print_function

import io
import json
import os
import subprocess
import sys
import time

import homography_move as HM
import run_command as RC

HERE = os.path.dirname(os.path.abspath(__file__))
SIM_DIR = os.path.join(os.path.dirname(HERE), "sim14")
NAME = {"table tennis ball": "pingpong", "eraser": "eraser", "cube": "wood_cube", "battery": "battery",
        "Vita 500": "vita500", "paper cup": "paper_cup"}            # = real_robot.NAME
STATE_WORDS = (u"불량", u"정상", u"찌그러", u"뚜껑", u"라벨", u"얼룩", u"손상", u"상태", u"검사")


# ================================================================ 이름 변환 · 규칙 계획기
def rule_name(label):
    """YOLO 라벨 -> (팀 이름, defect). 'defective item:vita' -> ('vita500', 'vita'), 모호 · 모름 -> ('unknown', ...)"""
    if label.startswith("ambiguous:"):
        return "unknown", "none"
    if HM.is_defect(label):
        sub = label.split(":", 1)[1] if ":" in label else "unknown"
        return NAME.get(HM.DEFECT_PARENT.get(sub), "unknown"), sub
    return NAME.get(label, label), "none"


def rule_scene(objects):
    out = []
    for o in objects:
        name, defect = rule_name(o["name"])
        if o.get("quality") == "defective" and defect == "none":        # VLM 검사기가 불량으로 본 정상 클래스
            defect = o.get("defect_kind") or "defect"
        out.append(dict(id=o["id"], name=name, x=o["x"], y=o["y"], h=o.get("h", 0), defect=defect))
    return out


def rule_plan(command, objects):
    """planner_rule.make_plan (팀 규칙 계획기). 반환 (계획, 정보)"""
    import planner_rule
    t0 = time.time()
    plan = planner_rule.make_plan(command, rule_scene(objects))
    for st in plan.get("steps", []):
        st.setdefault("action", "place")
    return plan, {"source": "rule", "ms": round((time.time() - t0) * 1000)}


# ================================================================ 불량 세부 분류 v2
_ORIG_LABEL_OF = HM.label_of


def label_of_v2(d, img, H, info=None):
    """HM.label_of 대체: 불량품 하위 종류를 defect_rules_v2 로 (불확실하면 unknown). 실패하면 기존 규칙"""
    if not HM.is_defect(d.name):
        return d.name
    try:
        import defect_rules_v2 as DR2
        sub, f = DR2.subtype(img, d.box, H)
    except Exception as e:                                 # 영상 · 특징 계산 실패 -> 기존 규칙
        print("  [불량 v2] 실패 -> 기존 규칙: %s" % e)
        return _ORIG_LABEL_OF(d, img, H, info)
    if sub == "unknown":                                   # v2 가 확신 못 함 -> unknown 그대로 (2026-12-08: v1 이 억지로 고르면
        if info is not None:                               #   컵 -> 공 · 비타, 큐브 -> 공 오분류. 다른 시점 투표 · 파지 직전 Gemini 로 정함)
            info.update({k: v for k, v in f.items() if v is not None})
            info["sub"], info["rule"] = "unknown", "v2 불확실"
        return "%s:unknown" % d.name
    if info is not None:
        info.update({k: v for k, v in f.items() if v is not None})
        info["sub"], info["rule"] = sub, "v2"
    return "%s:%s" % (d.name, sub)


def install_defect_v2():
    HM.label_of = label_of_v2
    print("[불량 v2] defect_rules_v2 사용 (불확실 -> unknown: 시점 투표 · 파지 직전 Gemini)")


def unknown_subtype(label):
    return HM.is_defect(label) and label.endswith(":unknown")


# ================================================================ VLM 검사기
def wants_inspect(command):
    c = command or u""
    return any(w in c for w in STATE_WORDS)


# ================================================================ sim14 (시뮬레이터 · 미니 VLA)
SIM_FILES = ("RESULTS.md", "README.md")


def sim_has_runtime():
    try:
        out = subprocess.check_output([sys.executable, "-c", "import mujoco, numpy"], cwd=SIM_DIR,
                                      stderr=subprocess.STDOUT, timeout=20)
        return True, ""
    except Exception as e:
        return False, u"이 컴퓨터에 mujoco 없음 (Python %d.%d). 시뮬레이터는 mujoco · torch 가 있는 노트북에서 실행" % sys.version_info[:2]


def sim_info():
    files = {}
    for f in SIM_FILES:
        p = os.path.join(SIM_DIR, f)
        if os.path.exists(p):
            with io.open(p, encoding="utf-8") as fh:
                files[f] = fh.read()
    imgs = sorted(f for f in os.listdir(SIM_DIR) if f.endswith(".png")) if os.path.isdir(SIM_DIR) else []
    agent_log = []
    for p in (os.path.join(SIM_DIR, "agent_log.jsonl"), os.path.join(HERE, "agent_log.jsonl")):
        if os.path.exists(p):
            with io.open(p, encoding="utf-8") as fh:
                agent_log += [l.strip() for l in fh.readlines()[-40:] if l.strip()]
    ok, why = sim_has_runtime()
    tests = []
    p = os.path.join(SIM_DIR, "commands_test.json")
    if os.path.exists(p):
        with io.open(p, encoding="utf-8") as fh:
            try:
                tests = json.load(fh)
            except ValueError:
                tests = []
    return dict(dir=SIM_DIR, files=files, images=imgs, agent_log=agent_log[-40:], runtime=ok, runtime_note=why,
                tests=tests, laptop_cmds=[
                    "python vla_agent.py \"<명령>\" --scene pingpong,eraser,wood_cube --save run.png",
                    "python eval_commands.py --fail 0.3 --noise 4 --trials 50 --compare",
                    "python eval_policy.py --model mini_vla.pt --episodes 100",
                    "python play.py --agent \"<명령>\" --scene battery,battery,eraser,wood_cube"])


def sim_image(name):
    if not name.endswith(".png") or "/" in name or "\\" in name or ".." in name:
        return None
    p = os.path.join(SIM_DIR, name)
    if not os.path.exists(p):
        return None
    with open(p, "rb") as f:
        return f.read()


def sim_run(command, scene="pingpong,eraser,wood_cube,battery", timeout=120):
    """시뮬레이터 에이전트 1 회 (mujoco 가 있을 때만). 명령은 인자로만 넘기고 셸을 쓰지 않는다"""
    ok, why = sim_has_runtime()
    if not ok:
        return dict(ok=False, error=why)
    args = [sys.executable, "vla_agent.py", command, "--scene", scene]
    try:
        out = subprocess.check_output(args, cwd=SIM_DIR, stderr=subprocess.STDOUT, timeout=timeout)
        return dict(ok=True, output=out.decode("utf-8", "replace")[-6000:])
    except subprocess.CalledProcessError as e:
        return dict(ok=False, error=u"실행 오류", output=e.output.decode("utf-8", "replace")[-6000:])
    except subprocess.TimeoutExpired:
        return dict(ok=False, error=u"시간 초과 (%d초)" % timeout)
