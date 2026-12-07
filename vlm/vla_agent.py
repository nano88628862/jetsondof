# -*- coding: utf-8 -*-
"""VLA 에이전트 (모듈형): 관측 -> 계획 -> 검증 -> 실행 -> 확인 -> 보고

    python vla_agent.py "탁구공을 오른쪽 박스에 넣어줘"
    python vla_agent.py "건전지 2개와 지우개 1개를 가운데 박스에 키트로 모으고, 원목 큐브는 왼쪽으로 옮겨" \
        --scene battery,battery,eraser,wood_cube --fail 0.3 --save run.png
    python vla_agent.py "불량품은 왼쪽, 정상품은 오른쪽으로 분류해" --scene pingpong,eraser,wood_cube --defect pingpong,eraser

    확인 실패 -> 다시 관측하고 다시 잡는다 (최대 2 회).  검증 오류 -> 이유를 붙여 한 번만 다시 계획
    단계마다 로그 한 줄 (agent_log.jsonl). 실패했을 때 어느 단계에서 틀렸는지 바로 보인다.
로봇은 robot_api.SimRobot (시뮬레이터) / real_robot.RealRobot (실물) 중 하나. 에이전트 코드는 같다.

실물 (Jetson, ~/project/vlm, Python 3.6.  카메라를 쓰는 다른 프로그램은 먼저 끌 것):
    python3 vla_agent.py "탁구공을 오른쪽에 넣어" --real --dry                 # 관측 + 계획만 (모터 없음)
    python3 vla_agent.py "탁구공을 오른쪽에 넣어" --real                       # 실제 구동 (확인 질문 없음)
    python3 vla_agent.py "..." --real --scan --planner-url http://<키 노트북 IP>:8100
    python3 vla_agent.py x --real --measure-hold                              # 물체별 그리퍼 문턱값 재기
"""
from __future__ import print_function

import argparse
import json
import math
import time

from planner_rule import make_plan as rule_plan, validate

MATCH_MM = 50.0              # 다시 관측했을 때 같은 물체로 보는 거리


def nearest(objects, target, tol=MATCH_MM):
    """새 관측에서 target 과 같은 종류 중 가장 가까운 것 (tol 안). 없으면 None"""
    best, bd = None, tol
    for o in objects:
        if o["name"] != target["name"]:
            continue
        dd = math.hypot(o["x"] - target["x"], o["y"] - target["y"])
        if dd < bd:
            best, bd = o, dd
    return best


class VLAAgent(object):
    def __init__(self, robot, planner=rule_plan, verify=True, max_retry=2, time_limit=180.0,
                 log_path="agent_log.jsonl", quiet=False):
        self.robot, self.planner = robot, planner
        self.verify, self.max_retry, self.time_limit = verify, max_retry, time_limit
        self.log_path, self.quiet = log_path, quiet
        self.trace = []

    def _log(self, event, **kw):
        t = self.robot.now() - self.t0
        self.trace.append(dict(t=round(t, 1), event=event, **kw))
        if not self.quiet:
            print("%6.1f s  %-11s %s" % (t, event, "  ".join("%s=%s" % kv for kv in kw.items())))
        if self.log_path:
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(dict(t=round(t, 2), event=event, command=self.command, **kw), ensure_ascii=False) + "\n")

    # ------------------------------------------------------------- 계획 + 검증
    def _check(self, plan, objects):
        """형식 · 의미 검사 + 이 로봇에 있는 박스만 (실물에는 가운데 박스가 없다)"""
        errs = validate(plan, objects)
        boxes = getattr(self.robot, "boxes", None)
        if boxes and isinstance(plan, dict) and plan.get("status") == "ok":
            errs += ["이 작업대에 없는 박스 %s (있는 박스: %s)" % (st.get("box"), ", ".join(sorted(boxes)))
                     for st in plan.get("steps", []) if st.get("box") not in boxes]
        return errs

    def plan(self, command, objects):
        t = time.time()
        plan = self.planner(command, objects)
        errs = self._check(plan, objects)
        src = getattr(self.planner, "last", {}) or {"source": "rule"}
        self.plan_info = dict(src, wall_ms=round((time.time() - t) * 1000))
        if hasattr(self.robot, "extra_s"):               # 계획에 걸린 실제 시간도 로봇 시계에 더한다 (3 분 제한)
            self.robot.extra_s += time.time() - t
        self._log("PLAN", status=plan.get("status"), steps=[(s["object_id"], s["box"]) for s in plan.get("steps", [])],
                  errors=errs, planner=src.get("source"), ms=self.plan_info["wall_ms"])
        if errs:                                          # 이유를 붙여 한 번만 다시 계획
            plan = self.planner(command + "\n(앞 계획의 오류: %s)" % "; ".join(errs), objects)
            errs = self._check(plan, objects)
            self._log("REPLAN", status=plan.get("status"), errors=errs)
        return plan, errs

    # ------------------------------------------------------------- 물체 하나
    def move_one(self, target, box):
        """물체 하나를 박스 하나로. 잡았는지 확인하고, 실패하면 다시 보고 다시 잡는다."""
        for attempt in range(1 + self.max_retry):
            if self.robot.now() - self.t0 > self.time_limit:
                self._log("TIMEOUT", name=target["name"])
                return "timeout"
            cur = nearest(self.robot.observe(), target)   # 옮길 때마다 다시 관측
            if cur is None:                               # 한 번 못 봤다고 바로 포기하지 않는다 (검출이 깜빡일 때)
                cur = nearest(self.robot.observe(), target)
            if cur is None:
                self._log("LOST", name=target["name"])
                return "lost"
            target = cur
            if not self.robot.pick(cur, box):              # 실물: 사전 점검 (집기 -> 이 박스에 놓기 전체 경로)
                self._log("UNREACHABLE", name=cur["name"], x=cur["x"], y=cur["y"],
                          reason=getattr(self.robot, "last_error", None))
                return "unreachable"
            if not self.verify or self.robot.holding():  # 확인: 정말 잡았는가 (읽기 실패는 SafetyStop)
                if self.robot.place(box) is False:        # 놓기 실패를 성공으로 보지 않는다
                    self._log("PLACE_FAILED", name=cur["name"], box=box, reason=getattr(self.robot, "last_error", None))
                    return "place_failed"
                self._log("PLACED", name=cur["name"], box=box, attempt=attempt + 1)
                return "ok"
            self.robot.release()
            self._log("RETRY", name=cur["name"], attempt=attempt + 1)
        return "grasp_failed"

    # ------------------------------------------------------------- 명령 하나
    def run(self, command):
        self.command, self.t0, self.trace = command, self.robot.now(), []
        objects = self.robot.observe()
        self._log("OBSERVE", objects=["%d:%s(%.0f,%.0f)%s" % (o["id"], o["name"], o["x"], o["y"],
                                                            "" if o.get("defect", "none") == "none" else "!불량")
                                      for o in objects])
        plan, errs = self.plan(command, objects)
        if errs:
            self._log("DONE", status="plan_error")
            return {"status": "plan_error", "errors": errs, "time": self.robot.now() - self.t0}
        if plan["status"] != "ok":                        # 되묻기 · 거부
            self._log("DONE", status=plan["status"], message=plan["message"])
            return {"status": plan["status"], "message": plan["message"], "time": self.robot.now() - self.t0}
        by_id = {o["id"]: o for o in objects}
        results = []
        for st in plan["steps"]:                          # 한 단계가 실패해도 다음 단계로 (L4 는 하위 작업 비율)
            try:
                results.append(self.move_one(by_id[st["object_id"]], st["box"]))
                if results[-1] == "place_failed":         # 물체를 든 채일 수 있음 -> 더 진행하지 않는다
                    self._log("DONE", results=results, status="safety_stop")
                    return {"status": "safety_stop", "reason": "놓기 실패", "done": results.count("ok"),
                            "total": len(plan["steps"]), "results": results, "time": round(self.robot.now() - self.t0, 1)}
            except Exception as e:                        # 실물 안전 중단 (LOOK 확인 실패 등): 더 진행하지 않는다
                if type(e).__name__ != "SafetyStop":
                    raise
                self._log("SAFETY_STOP", reason=str(e))
                results.append("safety_stop")
                self._log("DONE", results=results, status="safety_stop")
                return {"status": "safety_stop", "reason": str(e), "done": results.count("ok"),
                        "total": len(plan["steps"]), "results": results, "time": round(self.robot.now() - self.t0, 1)}
        self.robot.home()
        if self.verify and results:                       # 확인: 옮겼다고 한 물체가 작업대에서 사라졌는가
            left = self.robot.observe()
            for st, r in zip(plan["steps"], results):
                if r == "ok" and nearest(left, by_id[st["object_id"]], 25.0) is not None:
                    self._log("CHECK", name=by_id[st["object_id"]]["name"], result="아직 작업대에 있음")
        out = {"status": "ok", "done": results.count("ok"), "total": len(results), "results": results,
               "message": plan["message"], "time": round(self.robot.now() - self.t0, 1)}
        self._log("DONE", results=results, time="%.1f s" % out["time"])
        return out


def save_strip(frames, path):
    from PIL import Image, ImageDraw
    n = len(frames)
    W, H = 480, 360
    cols = min(n, 4)
    rows = (n + cols - 1) // cols
    canvas = Image.new("RGB", (W * cols, H * rows), "white")
    for i, (label, img) in enumerate(frames):
        im = Image.fromarray(img)
        ImageDraw.Draw(im).text((8, 8), label, fill=(0, 0, 0))
        canvas.paste(im, ((i % cols) * W, (i // cols) * H))
    canvas.save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command")
    ap.add_argument("--scene", default="pingpong,eraser,wood_cube,battery", help="물체 종류 (쉼표). 같은 종류를 여러 번 써도 된다")
    ap.add_argument("--defect", default="", help="불량으로 둘 물체 이름 (쉼표, 예: pingpong,battery_2)")
    ap.add_argument("--fail", type=float, default=0.0, help="파지 실패 확률")
    ap.add_argument("--noise", type=float, default=0.0, help="관측 위치 오차 (mm)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-verify", action="store_true", help="잡았는지 확인하지 않는다 (비교 실험)")
    ap.add_argument("--save", default=None, help="장면 그림 (png)")
    ap.add_argument("--planner-url", default=None,
                    help="계획 서버 (제미나이 키가 있는 노트북, 예: http://192.168.0.63:8100). 없거나 응답 없으면 규칙 계획기")
    ap.add_argument("--real", action="store_true", help="실물 로봇 (Jetson)")
    ap.add_argument("--dry", action="store_true", help="--real: 모터 명령 없이 관측 · 계획만")
    ap.add_argument("--scan", type=int, nargs="*", default=None, metavar="S1",
                    help="--real: 베이스를 돌려 여러 장 관측 (값 없이 쓰면 homography_move.SCAN_ANGLES)")
    ap.add_argument("--conf", type=float, default=0.5, help="--real: 검출 신뢰도 하한")
    ap.add_argument("--measure-hold", action="store_true",
                    help="--real: 보이는 물체를 하나씩 집어 그리퍼 읽은 값(빈손 / 잡음)을 재고 제자리에 둔다")
    a = ap.parse_args()
    if a.real:
        from real_robot import RealRobot
        scan = None
        if a.scan is not None:
            import homography_move as HM
            scan = a.scan or list(HM.SCAN_ANGLES)
        robot = RealRobot(dry=a.dry, conf=a.conf, scan=scan)
    else:
        from robot_api import SimRobot
        kinds = [k.strip() for k in a.scene.split(",") if k.strip()]
        defects = {n.strip(): "defect" for n in a.defect.split(",") if n.strip()}
        robot = SimRobot(objects=kinds, seed=a.seed, fail=a.fail, noise=a.noise, defects=defects, render=bool(a.save))
    try:
        if a.measure_hold:
            return measure_hold(robot, a)
        robot.snapshot("start")
        planner = rule_plan
        if a.planner_url:
            from planner_client import RemotePlanner
            planner = RemotePlanner(a.planner_url)
            print("계획 서버:", planner.health())
        agent = VLAAgent(robot, planner=planner, verify=not a.no_verify)
        t = time.time()
        res = agent.run(a.command)
        robot.snapshot("end")
        print("결과:", {k: v for k, v in res.items() if k != "results"})
        if not a.real:
            print("물체 위치:", robot.where(), " (계산 %.1f s)" % (time.time() - t))
        if a.save and not a.real:
            save_strip(robot.frames, a.save)
            print("저장", a.save)
    except KeyboardInterrupt:
        print("\n[중단] Ctrl+C. 물체를 들고 있을 수 있다. 손으로 받친 뒤:\n"
              "  python3 -c \"import dofbot_arm as a; a.gripper(a.GRIP_OPEN); a.move_pose(a.LOOK)\"")
    finally:
        if a.real:
            robot.close()


def measure_hold(robot, a):
    """그리퍼 문턱값 표 (강의 p.56): 빈손일 때와 잡았을 때의 서보 읽은 값을 물체별로"""
    if not a.real or a.dry:
        print("--measure-hold 는 --real (모터 사용) 에서만")
        return
    objs = robot.observe()
    print("물체 %d 개: %s" % (len(objs), [(o["id"], o["label"]) for o in objs]))
    table = []
    for i, o in enumerate(objs):
        cur = o if i == 0 else nearest(robot.observe(), o)   # 관측마다 id 가 바뀌므로 위치로 다시 찾는다
        if cur is None:
            print("  %s 를 다시 찾지 못함 -> 건너뜀" % o["label"])
            continue
        r = robot.measure_hold(cur)
        table.append(r)
        print("  %-24s 명령 %s  빈손 %s  잡음 %s" % (r["label"], r["grip_close"], r.get("empty"), r.get("held")))
    with open("hold_measure.jsonl", "a") as f:
        for r in table:
            f.write(json.dumps(dict(r, t=time.time()), ensure_ascii=False) + "\n")
    print("기록: hold_measure.jsonl.  문턱값(명령 - 빈손과 잡음의 가운데 차이)을 hold_thresholds.json 에 {\"라벨\": 값} 으로")


if __name__ == "__main__":
    # 진짜 VLM 으로 바꾸려면 위의
    #   from planner_rule import make_plan as rule_plan
    # 대신 13주차 코드를 쓰고 VLAAgent(robot, planner=make_plan) 으로 넘긴다
    #   from planner import make_plan
    main()
