# -*- coding: utf-8 -*-
"""로봇을 다섯 개의 함수로 감싼다: observe() · pick(obj) · holding() · place(box) · home()  (+ release())

SimRobot  : 운동학 시뮬레이터 (sim_env) 가 몸 역할. 파지 실패율 --fail, 위치 오차 --noise 를 일부러 넣을 수 있다
RealRobot : Jetson 실물 (dofbot_arm + 검출 + H.npy).  ※ 실물에서는 아직 확인하지 않은 틀이다

에이전트(vla_agent.py) 는 이 다섯 함수만 쓴다 -> 코드 한 글자도 바꾸지 않고 시뮬레이터와 실물을 오간다.
시간은 로봇의 시계(now)로 잰다: 시뮬레이터는 제어 주기 수 x 0.2 s (실제 걸리는 시간과 같은 단위).
"""
import math
import time

import numpy as np

import dofbot_kin as K
from sim_env import BOX, DONE, DROP_Z, DT, GRIP_CLOSE, GRIP_OPEN, LOOK, OBJ, DofbotSim

TRAVEL_Z = 150.0          # 옮길 때 손가락 끝 높이 (mm). 쥔 물체가 다른 물체를 치지 않게 높이 든다
OBSERVE_S = 1.0           # 관측 한 번 (촬영 + 검출) 에 드는 시간 (s, 실물 측정값으로 바꿀 것)
PLACE_STEP = 20.0         # 같은 박스에 여러 개를 놓을 때 놓는 자리를 이만큼씩 옮긴다 (mm)


def servo_for(x, y, z, pitch_min=90):
    q, _ = K.ik_search(x, y, z, pitches=range(180, pitch_min - 1, -5))
    return None if q is None else K.q_to_servo(q + [0.0])


class SimRobot(object):
    def __init__(self, objects=("pingpong", "eraser", "wood_cube"), seed=None, fail=0.0, noise=0.0,
                 defects=None, render=False, env=None):
        """objects: 물체 종류 목록.  defects: {이름: '불량 종류'} (불량 판정 시험용)
        fail: 파지 실패 확률 (0 ~ 1).  noise: 관측 위치 오차 표준편차 (mm)"""
        self.env = env or DofbotSim(objects=objects, seed=seed, render=False, visible=False)
        self.rng = np.random.default_rng(seed)
        self.fail, self.noise = fail, noise
        self.defects = dict(defects or {})
        self.render = render
        self.frames = []                     # render=True 면 사건마다 전경 그림을 남긴다
        self.placed = {b: 0 for b in BOX}
        self.extra_s = 0.0                   # 관측 등 움직임 밖의 시간

    # ------------------------------------------------------------- 시간 · 기록
    def now(self):
        return self.env.t * DT + self.extra_s

    def snapshot(self, label=""):
        if self.render:
            self.frames.append((label, self.env.view("hero", 480, 360)))

    # ------------------------------------------------------------- 움직임
    def _goto(self, servo5, grip, max_steps=40):
        goal = np.array(list(servo5) + [grip], float)
        for _ in range(max_steps):
            if np.abs(goal - self.env.servo).max() < 0.5:
                return True
            self.env.step(goal)
        return np.abs(goal - self.env.servo).max() < 0.5

    def _move(self, x, y, z, grip, pitch_min=90):
        s = servo_for(x, y, z, pitch_min)
        if s is None:
            return False
        return self._goto(s, grip)

    def home(self):
        self._goto(LOOK[:5], self.env.servo[5])

    # ------------------------------------------------------------- 다섯 함수
    def observe(self):
        """관측 자세로 가서 장면 목록을 돌려준다 (검출기 + 호모그래피 대역: 참값 + 위치 오차)"""
        self.home()
        self.extra_s += OBSERVE_S
        out = []
        for i, n in enumerate(self.env.names):
            if self.env.where[n] != "table":
                continue
            x, y, _ = self.env.pos[n]
            nx, ny = (self.rng.normal(0, self.noise, 2) if self.noise else (0.0, 0.0))
            kind = self.env.kind[n]
            out.append({"id": i, "name": kind, "key": n, "x": round(x + nx, 1), "y": round(y + ny, 1),
                        "h": OBJ[kind]["h"], "defect": self.defects.get(n, "none")})
        return out

    def pick(self, obj, box=None):
        """동작을 끝냈으면 True (잡았는지는 모른다 -> holding() 으로 확인). IK 가 닿지 않으면 False"""
        x, y = obj["x"], obj["y"]
        zg = OBJ[obj["name"]]["gz"]
        up, down = servo_for(x, y, zg + 60), servo_for(x, y, zg)
        if up is None or down is None:
            return False
        self.env.target = obj.get("key")
        self.env.block_grasp = bool(self.fail and self.rng.random() < self.fail)   # 일부러 놓치기
        ok = (self._goto(up, GRIP_OPEN) and self._goto(down, GRIP_OPEN) and self._goto(down, GRIP_CLOSE)
              and self._goto(up, GRIP_CLOSE))
        self.env.block_grasp = False
        self.snapshot("pick %s" % obj["name"])
        return ok

    def holding(self):
        """실물: 그리퍼 서보의 실제 각도를 읽어 명령한 값까지 닫히지 못했으면 물체를 문 것.
        시뮬레이터: 쥔 물체가 있으면 그리퍼가 물체 폭에서 멈춘 것으로 본다"""
        return self.env.held is not None

    def release(self):
        """그 자리에서 열고 관측 자세로 (놓친 뒤 다시 잡기 전에)"""
        self._goto(self.env.servo[:5], GRIP_OPEN)
        self.home()

    def place(self, box):
        """박스 위로 높이 들고 가서 놓고 관측 자세로. 같은 박스에 놓을수록 자리를 조금씩 옮긴다"""
        bx, by = BOX[box]
        k = self.placed[box]
        off = [(0, 0), (0, PLACE_STEP), (0, -PLACE_STEP), (PLACE_STEP, 0), (-PLACE_STEP, 0)][k % 5]
        tx, ty = bx + off[0], by + off[1]
        x, y, _ = self.env.tcp()
        zt = TRAVEL_Z                        # 양 끝에서 모두 닿는 가장 높은 이동 높이 (가운데 박스는 멀어서 낮아진다)
        while zt > DROP_Z and (servo_for(x, y, zt, 110) is None or servo_for(tx, ty, zt, 110) is None):
            zt -= 5.0
        ok = self._move(x, y, zt, GRIP_CLOSE, 110) and self._move(tx, ty, zt, GRIP_CLOSE, 110) \
            and self._move(tx, ty, DROP_Z, GRIP_CLOSE)
        self._goto(self.env.servo[:5], GRIP_OPEN)
        self.placed[box] += 1
        self.snapshot("place -> %s" % box)
        self.home()
        return ok

    def where(self):
        """채점용: 물체마다 지금 있는 곳 (table / left / right / center / floor)"""
        return dict(self.env.where)


class RealRobot(object):
    """Jetson 실물 (Python 3.6).  ※ 실물에서 확인하지 않은 틀: 한 함수씩 시험하며 채운다.
    좌표 · 높이 · 박스 자리는 12주차 homography_move.py 의 값과 같게 맞춘다"""

    def __init__(self, homography="H.npy"):
        import dofbot_arm as arm             # 12주차
        import homography_move as HM         # 검출 + 픽셀 -> 베이스 좌표 (pix2base)
        import vision as Vi
        self.arm, self.HM, self.Vi = arm, HM, Vi
        self.H = HM.load_h(homography)
        self.cam = HM.look_cam(arm)
        self.det = Vi.make_detector("yolo", 0.5)
        self.cap = Vi.open_camera(0)
        self.t0 = time.time()

    def now(self):
        return time.time() - self.t0

    def home(self):
        self.arm.move_pose(self.arm.LOOK)

    def observe(self):
        self.home()
        img = self.Vi.fresh_frame(self.cap, 5)
        out = []
        for i, d in enumerate(self.det.detect(img)):
            label = self.HM.label_of(d, img, self.H)
            p = self.HM.params_for(label, self.HM.argparse.Namespace(store={}, **{"cli_" + k: None for k in self.HM.PARAM_KEYS}))
            x, y = self.HM.to_base(self.H, d.center[0], d.center[1], p["h"] / 2.0, self.cam)
            out.append({"id": i, "name": d.name, "label": label, "x": x, "y": y, "h": p["h"],
                        "conf": float(d.conf), "defect": label.split(":")[1] if ":" in label else "none"})
        return out

    def pick(self, obj, box=None):
        z = max(8.0, obj["h"] / 2.0)
        return self.arm.pick(obj["x"], obj["y"], z, grip=self.arm.GRIP_CLOSE, lift=60)

    def holding(self):
        # 물체를 물면 명령한 각도까지 닫히지 못한다. 문턱값(8)은 물체마다 직접 재서 정한다
        ang = self.arm._arm.Arm_serial_servo_read(6)
        return ang is not None and ang < self.arm.GRIP_CLOSE - 8

    def release(self):
        self.arm.gripper(self.arm.GRIP_OPEN)
        self.home()

    def place(self, box):
        bx, by = BOX[box]
        return self.arm.place(bx, by, DROP_Z)


if __name__ == "__main__":
    r = SimRobot(objects=("battery", "battery", "eraser", "wood_cube"), seed=0)
    objs = r.observe()
    print("관측:", [(o["id"], o["name"], o["x"], o["y"]) for o in objs])
    print("pick", r.pick(objs[0]), "holding", r.holding())
    print("place", r.place("center"), "where", r.where(), "시간 %.1f s" % r.now())
