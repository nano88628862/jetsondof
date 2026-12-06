# -*- coding: utf-8 -*-
"""모의 경진대회: 명령 목록(commands_test.json)을 시뮬레이터에서 여러 번 돌려 레벨별 점수를 낸다

    python eval_commands.py                                        # 이상적인 조건
    python eval_commands.py --fail 0.3 --noise 4 --trials 50       # 파지 실패 30 %, 위치 오차 4 mm
    python eval_commands.py --fail 0.3 --noise 4 --trials 50 --no-verify    # 확인 · 재시도 없이
    python eval_commands.py --fail 0.3 --noise 4 --trials 50 --compare      # 둘을 나란히

채점 (경진대회 규칙을 단순화):
    L3  명령별 성공 여부 (지목한 물체가 지목한 박스에 있고, 다른 물체는 그대로)       -> 0 또는 1
    L4  하위 작업 성공 비율 (기대한 물체 x 개수 중 맞게 놓인 비율, 엉뚱하게 옮긴 물체 하나마다 하나 감점)
    L5  되묻기 · 거부는 status 가 맞고 아무것도 옮기지 않았으면 1, 불량 분류는 L4 와 같은 비율
    명령당 3 분 (로봇 시계) 을 넘기면 0
commands_test.json 을 우리 팀의 시험 명령으로 바꾸고, 계획기를 13주차 코드로 바꾸면 그대로 팀의 평가 도구가 된다.
시뮬레이터의 수치일 뿐이다. 실물의 실패율과 오차를 직접 재서 --fail, --noise 에 넣어 본다.
"""
import argparse
import json
import os
import time

import numpy as np

from robot_api import SimRobot
from vla_agent import VLAAgent

HERE = os.path.dirname(os.path.abspath(__file__))
TIME_LIMIT = 180.0


def score(case, res, where, kinds_by_name):
    """한 번 실행의 점수 (0 ~ 1)"""
    if res.get("time", 0) > TIME_LIMIT:
        return 0.0
    moved = [n for n, w in where.items() if w != "table"]
    if "expect_status" in case:
        return float(res.get("status") == case["expect_status"] and not moved)
    if res.get("status") != "ok":
        return 0.0
    units, got = 0, 0
    used = set()
    for kind, box, cnt in case["expect"]:
        units += cnt
        hit = [n for n in moved if kinds_by_name[n] == kind and where[n] == box and n not in used][:cnt]
        used.update(hit)
        got += len(hit)
    wrong = len([n for n in moved if n not in used])
    if case["level"] == "L3":
        return float(got == units and wrong == 0)
    return max(0.0, (got - wrong) / float(units))


def run_suite(cases, trials, fail, noise, verify, seed0=0, planner=None):
    from planner_rule import make_plan
    planner = planner or make_plan
    by_level, per_case, times = {}, [], []
    sources, plan_ms = [], []
    for ci, case in enumerate(cases):
        s_list = []
        for t in range(trials):
            seed = seed0 + 1000 * ci + t
            robot = SimRobot(objects=case["scene"], seed=seed, fail=fail, noise=noise,
                             defects={n: "defect" for n in case.get("defect", [])})
            agent = VLAAgent(robot, planner=planner, verify=verify, log_path=None, quiet=True)
            res = agent.run(case["command"])
            info = getattr(agent, "plan_info", {})
            sources.append(info.get("source", "rule"))
            plan_ms.append(info.get("wall_ms", 0))
            s = score(case, res, robot.where(), robot.env.kind)
            s_list.append(s)
            times.append(res.get("time", 0.0))
        m = float(np.mean(s_list))
        per_case.append((case["level"], case["command"], m))
        by_level.setdefault(case["level"], []).append(m)
    run_suite.sources, run_suite.plan_ms = sources, plan_ms
    return {k: float(np.mean(v)) for k, v in sorted(by_level.items())}, per_case, times


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--commands", default=os.path.join(HERE, "commands_test.json"))
    ap.add_argument("--trials", type=int, default=10)
    ap.add_argument("--fail", type=float, default=0.0)
    ap.add_argument("--noise", type=float, default=0.0)
    ap.add_argument("--no-verify", action="store_true")
    ap.add_argument("--compare", action="store_true", help="확인 없음 / 확인 + 재시도 를 나란히")
    ap.add_argument("--planner-url", default=None, help="계획 서버 (제미나이). 없으면 규칙 계획기")
    a = ap.parse_args()
    planner = None
    if a.planner_url:
        from planner_client import RemotePlanner
        planner = RemotePlanner(a.planner_url)
        print("계획 서버:", planner.health())
    with open(a.commands, encoding="utf-8") as f:
        cases = json.load(f)
    t0 = time.time()
    modes = [("확인 없음", False), ("확인 + 재시도", True)] if a.compare else [("확인 없음" if a.no_verify else "확인 + 재시도", not a.no_verify)]
    results = []
    for label, verify in modes:
        lv, per_case, times = run_suite(cases, a.trials, a.fail, a.noise, verify, planner=planner)
        results.append((label, lv, per_case, times))
    from collections import Counter
    print("계획기 출처: %s,  계획 시간 평균 %.0f ms / 최대 %.0f ms"
          % (dict(Counter(run_suite.sources)), np.mean(run_suite.plan_ms), np.max(run_suite.plan_ms)))
    print("명령 %d 개 x %d 회, 파지 실패 %d %%, 위치 오차 %g mm  (계산 %.0f s)"
          % (len(cases), a.trials, a.fail * 100, a.noise, time.time() - t0))
    print("\n%-14s" % "" + "".join("%10s" % k for k in results[0][1]) + "   명령당 시간 평균 / 최대")
    for label, lv, _, times in results:
        print("%-14s" % label + "".join("%9.0f%%" % (100 * v) for v in lv.values())
              + "   %5.1f s / %5.1f s" % (np.mean(times), np.max(times)))
    print("\n명령별 (마지막 모드):")
    for level, cmd, m in results[-1][2]:
        print("  %s  %3.0f %%  %s" % (level, 100 * m, cmd))


if __name__ == "__main__":
    main()
