# -*- coding: utf-8 -*-
"""결과 시뮬레이션을 화면으로 보기 (MuJoCo 3D 창 + 손목 카메라 창, 실제 속도)

    python play.py                                         # 미니 VLA: 무작위 명령을 계속 수행
    python play.py --text "탁구공을 왼쪽 박스에 넣어줘"      # 이 명령만 되풀이
    python play.py --agent "건전지 2개와 지우개 1개를 가운데 박스에 키트로 모으고, 원목 큐브는 왼쪽으로 옮겨" \
        --scene battery,battery,eraser,wood_cube --fail 0.3      # VLA 에이전트 (확인 · 재시도)
    --speed 2 : 2 배속.  3D 창: 마우스 왼쪽 끌기 = 회전, 오른쪽 = 이동, 휠 = 확대.  창을 닫으면 끝
"""
import argparse
import time

import cv2
import mujoco
import mujoco.viewer
import numpy as np

import lang
from sim_env import DT

WIN = "wrist camera (policy input 96x96)"


class Screen(object):
    def __init__(self, env, speed):
        self.env, self.speed = env, speed
        self.v = mujoco.viewer.launch_passive(env.m, env.d, show_left_ui=False, show_right_ui=False)
        self.v.cam.lookat[:] = [0.15, 0.0, 0.05]
        self.v.cam.distance, self.v.cam.azimuth, self.v.cam.elevation = 0.85, 200, -30
        self.text, self.status = "", ""
        self.t_last = time.time()
        env.on_step = self.tick

    def alive(self):
        return self.v.is_running()

    def tick(self):
        if not self.v.is_running():
            raise SystemExit
        self.v.sync()
        img = cv2.resize(self.env.wrist_image()[:, :, ::-1], (384, 384), interpolation=cv2.INTER_NEAREST)
        panel = np.full((470, 384, 3), 255, np.uint8)
        panel[:384] = img
        cv2.putText(panel, "t = %.1f s" % (self.env.t * DT), (8, 410), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
        cv2.putText(panel, self.status[:40], (8, 445), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 90, 200), 2)
        cv2.imshow(WIN, panel)
        cv2.waitKey(1)
        wait = DT / self.speed - (time.time() - self.t_last)
        if wait > 0:
            time.sleep(wait)
        self.t_last = time.time()

    def hold(self, seconds):
        t = time.time()
        while time.time() - t < seconds and self.v.is_running():
            self.v.sync()
            cv2.waitKey(30)


def play_policy(a):
    from eval_policy import OBJECTS, rollout
    from mini_vla import Policy
    from sim_env import DofbotSim
    policy = Policy(a.model)
    env = DofbotSim(objects=OBJECTS, seed=a.seed)
    scr = Screen(env, a.speed)
    rng = np.random.default_rng(a.seed)
    ok_n = 0
    for e in range(a.episodes):
        if not scr.alive():
            break
        env.reset(seed=a.seed + e)
        if a.text:
            text = a.text
            obj = next((k for k, ws in lang.NAMES.items() if any(w in text for w in ws)), OBJECTS[0])
            box = "left" if any(w in text for w in lang.BOXES["left"]) else "right"
        else:
            obj, box = OBJECTS[rng.integers(3)], ("left", "right")[rng.integers(2)]
            text = lang.make_text(obj, box, rng)
        print("\n[%d] 명령: %s" % (e + 1, text))
        scr.status = text
        scr.hold(1.0)
        ok, _, _ = rollout(env, policy, text, obj, box)
        ok_n += ok
        scr.status = ("성공" if ok else "실패") + " (%d / %d)" % (ok_n, e + 1)
        scr.status = ("OK" if ok else "FAIL") + "  %d / %d" % (ok_n, e + 1)
        print("    -> %s   누적 성공 %d / %d" % ("성공" if ok else "실패 (%s)" % env.where[obj], ok_n, e + 1))
        scr.hold(1.5)
    scr.hold(3.0)


def play_agent(a):
    from robot_api import SimRobot
    from vla_agent import VLAAgent
    kinds = [k.strip() for k in a.scene.split(",") if k.strip()]
    defects = {n.strip(): "defect" for n in a.defect.split(",") if n.strip()}
    robot = SimRobot(objects=kinds, seed=a.seed, fail=a.fail, noise=a.noise, defects=defects)
    scr = Screen(robot.env, a.speed)
    scr.status = "agent"
    scr.hold(1.5)
    agent = VLAAgent(robot, verify=not a.no_verify, log_path=None)
    res = agent.run(a.agent)
    scr.status = "DONE %s/%s" % (res.get("done", 0), res.get("total", 0)) if res["status"] == "ok" else res["status"].upper()
    print("결과:", {k: v for k, v in res.items() if k != "results"})
    print("물체 위치:", robot.where())
    while scr.alive():
        scr.hold(1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mini_vla.pt")
    ap.add_argument("--text", default=None, help="미니 VLA 에 줄 명령 (없으면 무작위)")
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--agent", default=None, help="에이전트 명령 (주면 에이전트 모드)")
    ap.add_argument("--scene", default="battery,battery,eraser,wood_cube")
    ap.add_argument("--defect", default="")
    ap.add_argument("--fail", type=float, default=0.0)
    ap.add_argument("--noise", type=float, default=0.0)
    ap.add_argument("--no-verify", action="store_true")
    ap.add_argument("--speed", type=float, default=1.0, help="재생 속도 (1 = 실제 속도)")
    ap.add_argument("--seed", type=int, default=20000)
    a = ap.parse_args()
    try:
        play_agent(a) if a.agent else play_policy(a)
    except SystemExit:
        pass
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
