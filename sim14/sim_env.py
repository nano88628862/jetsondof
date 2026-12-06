# -*- coding: utf-8 -*-
"""DOFBOT 운동학 시뮬레이터 (14주차) - 미니 VLA 와 VLA 에이전트의 연습장

12주차 DOFBOT 단순화 모델(dofbot_simple.xml)에 물체와 박스 3 개를 놓고, 서보 명령으로 팔을 움직인다.
힘 · 충돌은 계산하지 않는다 (운동학 모델). 약속:
    제어 주기 0.2 초, 서보 속도 60 deg/s (한 주기 12 도), 그리퍼 한 주기 40 도
    그리퍼를 닫을 때 손가락 끝(tcp)에서 14 mm 안의 물체가 잡힌다. 열면 그 자리 아래로 놓인다
    물체는 mocap 몸체라 미끄러짐 · 밀림이 없다 (실물은 반드시 더 어렵다)

    from sim_env import DofbotSim
    env = DofbotSim(seed=0)
    obs = env.reset()            # 물체를 무작위로 놓는다
    obs["image"]                 # (96, 96, 3) 손목 카메라
    obs["state"]                 # 서보 각 6 개 (deg)
    obs = env.step(servo6)       # 다음 서보 목표 6 개

python sim_env.py  ->  scene.png (전경 + 손목 카메라) 를 만든다
"""
import math
import os

import mujoco
import numpy as np

import dofbot_kin as K

HERE = os.path.dirname(os.path.abspath(__file__))
XML = os.path.join(HERE, "dofbot_simple.xml")

DT = 0.2                                     # 제어 주기 (s)
MAX_STEP = np.array([12, 12, 12, 12, 12, 40], float)   # 한 주기 최대 변화 (deg)
S_LO = np.array([0, 0, 0, 0, 0, 0], float)
S_HI = np.array([180, 180, 180, 180, 270, 180], float)
GRIP_OPEN, GRIP_CLOSE = 30.0, 135.0
GRASP_AT, RELEASE_AT = 100.0, 60.0           # 그리퍼가 이 값을 넘어 닫힐 때 잡기, 내려가면 놓기
GRASP_TOL = 14.0                             # 잡히는 거리 (mm)
LOOK = [90, 120, 0, 0, 90, GRIP_OPEN]        # 관측 자세 (실물 dofbot_arm.LOOK 과 같은 값)
DONE = [90, 90, 90, 90, 90, GRIP_OPEN]       # 완료 자세 (모든 서보 90 도)
IMG = 96
# 손목 카메라 (실물 값: Jetson ~/project/vlm/view_planner.py 의 Jetson 실측값). 링크 길이는 dofbot_kin.py (Jetson 과 같은 파일)
CAM_ALONG = 66.85            # 손목(4번 축) -> 렌즈, 그리퍼 방향 거리 (mm)
CAM_NORMAL = 45.0            # 그리퍼 축 -> 렌즈, 손등 방향 거리 (mm)
CAM_VFOV = 25.5              # 세로 화각 (deg) = 실물 640x480 의 가운데 480x480 을 96x96 으로 줄인 것.
                             # 2026-12-06 실측 H.npy (12-03 캘리브레이션)에 맞춘 값: 바닥 격자 49 점 평균 오차 5 mm.
                             # (view_planner.py 의 HFOV 62 / VFOV 48 은 실물과 다르다. 실물 가로 화각은 약 33 도)

# 박스 (중심 x, y mm). 왼쪽 · 오른쪽은 실물 BOX_LEFT / BOX_RIGHT 와 같은 자리
BOX = {"left": (30.0, 215.0), "right": (30.0, -215.0), "center": (330.0, 0.0)}
BOX_RGBA = {"left": [0.15, 0.39, 0.92, 1], "right": [0.94, 0.35, 0.16, 1], "center": [0.05, 0.55, 0.36, 1]}
BOX_HALF = 50.0                              # 박스 바깥 반폭 (mm)
DROP_Z = 95.0                                # 박스 위에서 놓는 손가락 끝 높이 (mm)

# 물체: 높이 h, 쥐는 높이 gz (손가락 끝), 바닥에서 본 반지름 rad (mm), 형상 (바닥 z = 0 기준, m)
OBJ = {
    "pingpong": dict(h=40, gz=20, rad=20, geoms=[("sphere", [0.02], [0, 0, 0.02], [0.98, 0.55, 0.10, 1])]),
    "eraser": dict(h=12, gz=8, rad=24, geoms=[("box", [0.022, 0.011, 0.006], [0, 0, 0.006], [0.25, 0.45, 0.85, 1])]),
    "wood_cube": dict(h=30, gz=15, rad=21, geoms=[("box", [0.015, 0.015, 0.015], [0, 0, 0.015], [0.82, 0.66, 0.42, 1])]),
    "battery": dict(h=14, gz=8, rad=26, geoms=[
        ("cylinder", [0.007, 0.022], [0, 0, 0.007], [0.15, 0.15, 0.17, 1], [90, 0, 0]),
        ("cylinder", [0.0072, 0.004], [0, 0.024, 0.007], [0.85, 0.65, 0.15, 1], [90, 0, 0])]),
    "vita500": dict(h=123, gz=60, rad=17, geoms=[
        ("cylinder", [0.0165, 0.045], [0, 0, 0.046], [0.42, 0.22, 0.08, 1]),
        ("cylinder", [0.0168, 0.02], [0, 0, 0.046], [0.98, 0.85, 0.15, 1]),
        ("cylinder", [0.011, 0.012], [0, 0, 0.103], [0.42, 0.22, 0.08, 1]),
        ("cylinder", [0.0125, 0.006], [0, 0, 0.117], [0.95, 0.78, 0.10, 1])]),
    "paper_cup": dict(h=56, gz=30, rad=24, geoms=None),          # 속이 빈 컵: 아래 cup_geoms() 로 채운다
}
def _qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return [w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2]


def cup_geoms(h=0.056, r_bot=0.019, r_top=0.024, wall=0.0006, n=28):
    """실물 종이컵처럼: 바닥만 막히고 위가 열린 속이 빈 컵. 위로 갈수록 조금 넓어지고, 위에 말린 테두리,
    흰 바탕에 초록 세로 줄무늬. MuJoCo 에는 속이 빈 원통이 없어 얇은 벽 조각 n 개를 둥글게 세운다"""
    white, green = [0.96, 0.96, 0.94, 1], [0.10, 0.42, 0.25, 1]
    tilt = math.atan2(r_top - r_bot, h)                      # 벽이 바깥으로 기운 각
    slant = math.hypot(h, r_top - r_bot)
    r_mid = (r_bot + r_top) / 2
    qy = [math.cos(tilt / 2), 0, math.sin(tilt / 2), 0]      # 벽 조각을 바깥으로 기울이기 (y 축)
    out = [("cylinder", [r_bot, 0.0008], [0, 0, 0.0008], white)]          # 막힌 바닥
    for i in range(n):
        th = 2 * math.pi * i / n
        qz = [math.cos(th / 2), 0, 0, math.sin(th / 2)]       # 둘레 방향으로 돌리기 (z 축)
        q = _qmul(qz, qy)
        half_w = math.pi * r_mid / n * 1.08                   # 이웃 조각과 살짝 겹쳐 틈이 안 보이게
        color = green if i % 4 == 0 else white
        out.append(("box", [wall, half_w, slant / 2], [r_mid * math.cos(th), r_mid * math.sin(th), h / 2], color, q))
        rim_w = math.pi * r_top / n * 1.1                     # 위쪽 말린 테두리 (조금 두껍게)
        out.append(("box", [0.0014, rim_w, 0.0014], [(r_top + 0.0006) * math.cos(th), (r_top + 0.0006) * math.sin(th),
                                                     h - 0.0014], white, qz))
    return out


OBJ["paper_cup"]["geoms"] = cup_geoms()
YAW_OBJ = ("eraser", "battery")              # 무작위로 돌려 놓는 물체
AREA_X, AREA_Y = (150.0, 250.0), (-110.0, 110.0)     # 물체를 놓는 영역 (mm, 매트 위)
MIN_GAP = 62.0                               # 물체 중심 사이 최소 거리 (mm)
MIN_GAP_VIEW = 50.0                          # visible 배치일 때 (카메라 화면이 약 115 x 110 mm 로 좁아 62 는 너무 빽빽하다)
_REMOVE = ("vita500", "wood_cube", "pingpong", "battery", "eraser", "paper_cup")
_MODELS = {}


def names_for(kinds):
    """['battery', 'battery', 'eraser'] -> ['battery', 'battery_2', 'eraser'] (같은 종류는 번호를 붙인다)"""
    out, seen = [], {}
    for k in kinds:
        seen[k] = seen.get(k, 0) + 1
        out.append(k if seen[k] == 1 else "%s_%d" % (k, seen[k]))
    return out


def apply_robot(spec):
    """모델 치수를 실물 값으로 맞춘다: 링크 길이는 dofbot_kin (H, L2, L3, L4), 카메라는 CAM_ALONG · CAM_NORMAL · CAM_VFOV.
    12주차 dofbot_simple.xml 은 URDF 기준 값(H 107.5, L2 = L3 82.85, L4 193.85, 카메라 73 / 40 mm, 화각 62)이라 실물과 다르다"""
    H, L2, L3, L4 = K.H / 1000, K.L2 / 1000, K.L3 / 1000, K.L4 / 1000
    z1 = spec.body("link1").pos[2]
    spec.body("link2").pos = [0, 0, H - z1]                  # 베이스 -> 어깨 축 = H
    spec.body("link3").pos = [0, 0, L2]
    spec.body("link4").pos = [0, 0, L3]
    for b, L in (("link2", L2), ("link3", L3)):              # 링크 옆판 길이도 맞춘다 (보이는 모양)
        for g in spec.body(b).geoms:
            if abs(g.size[2] - 0.041425) < 1e-6:
                g.size = [g.size[0], g.size[1], L / 2]
                g.pos = [g.pos[0], g.pos[1], L / 2]
    tip = L4 - spec.body("link5").pos[2]                     # 손목 축 -> 손가락 끝 = L4
    spec.site("tcp").pos = [0, 0, tip]
    spec.body("tcpframe").pos = [0, 0, tip]
    for name, sgn in (("finger_l", 1), ("finger_r", -1)):    # 손가락 끝(몸체 + 92 mm)이 tcp 에 오게. 그리퍼를 넓게
        spec.body(name).pos = [0, sgn * 0.035, tip - 0.092]
        spec.joint(name).range = [0, 0.032]
    cam = spec.camera("wrist")                               # 손목 카메라: 4 번 축에서 그리퍼 방향 / 손등 방향
    old = np.array(cam.pos, float)
    new = np.array([-CAM_NORMAL / 1000, 0, CAM_ALONG / 1000])
    cam.pos, cam.fovy = new, CAM_VFOV
    spec.site("cam_site").pos = new
    spec.body("camframe").pos = new
    for g in spec.body("link4").geoms:                       # 카메라 받침 모양도 같이 옮긴다
        if g.pos[0] < -0.02:
            g.pos = np.array(g.pos, float) + (new - old)


def build_model(kinds):
    key = tuple(kinds)
    if key in _MODELS:
        return _MODELS[key]
    spec = mujoco.MjSpec.from_file(XML)
    apply_robot(spec)
    spec.option.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)   # 운동학 모델: 접촉 계산 안 함
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 640, 480   # 12주차 값(2400)은 렌더가 느리다
    spec.visual.quality.shadowsize, spec.visual.quality.offsamples = 512, 0
    for n in _REMOVE:                        # 12주차 고정 물체를 지우고 이 장면의 물체를 새로 놓는다
        spec.delete(spec.body(n))
    spec.body("link5").geoms[1].size = [0.010, 0.040, 0.004]
    bx, by = BOX["center"]
    b = spec.worldbody.add_body(name="box_center", pos=[bx / 1000, by / 1000, 0])
    for size, pos in (([0.05, 0.05, 0.002], [0, 0, 0.002]), ([0.002, 0.05, 0.02], [0.05, 0, 0.02]),
                      ([0.002, 0.05, 0.02], [-0.05, 0, 0.02]), ([0.05, 0.002, 0.02], [0, 0.05, 0.02]),
                      ([0.05, 0.002, 0.02], [0, -0.05, 0.02])):
        b.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=size, pos=pos, rgba=BOX_RGBA["center"])
    for name, kind in zip(names_for(kinds), kinds):
        ob = spec.worldbody.add_body(name=name, mocap=True, pos=[0.2, 0, 0])
        for g in OBJ[kind]["geoms"]:
            gtype = {"sphere": mujoco.mjtGeom.mjGEOM_SPHERE, "box": mujoco.mjtGeom.mjGEOM_BOX,
                     "cylinder": mujoco.mjtGeom.mjGEOM_CYLINDER}[g[0]]
            size = list(g[1]) + [0] * (3 - len(g[1]))
            quat = [1, 0, 0, 0]
            if len(g) > 4 and len(g[4]) == 4:    # 쿼터니언 그대로 (종이컵 벽 조각)
                quat = list(g[4])
            elif len(g) > 4:                     # x 축으로 g[4][0] 도 눕힘 (건전지)
                quat = [math.cos(math.radians(g[4][0]) / 2), math.sin(math.radians(g[4][0]) / 2), 0, 0]
            ob.add_geom(type=gtype, size=size, pos=g[2], rgba=g[3], quat=quat)
    m = spec.compile()
    _MODELS[key] = m
    return m


def _yaw_quat(deg):
    h = math.radians(deg) / 2
    return np.array([math.cos(h), 0, 0, math.sin(h)])


def reachable(x, y, z):
    q, _ = K.ik_search(x, y, z)
    return q is not None


def in_box(x, y):
    """(x, y) mm 가 어느 박스 안인가 (안쪽 45 mm). 없으면 None"""
    for name, (bx, by) in BOX.items():
        if abs(x - bx) < BOX_HALF - 5 and abs(y - by) < BOX_HALF - 5:
            return name
    return None


class DofbotSim(object):
    def __init__(self, objects=("pingpong", "eraser", "wood_cube"), seed=None, img=IMG, render=True, visible=True):
        """visible=True: 관측 자세(LOOK)의 손목 카메라에 물체가 모두 보이는 곳에만 놓는다 (미니 VLA 는 영상으로 물체를 찾아야 한다).
        실물 카메라가 LOOK 에서 보는 바닥은 x 160 ~ 274, y 약 -55 ~ 55 mm 뿐이다. 에이전트(SimRobot) 는 False"""
        self.visible = visible
        self.kinds = list(objects)
        self.names = names_for(self.kinds)
        self.kind = dict(zip(self.names, self.kinds))
        self.m = build_model(self.kinds)
        self.d = mujoco.MjData(self.m)
        self._sync_kinematics()
        self.rng = np.random.default_rng(seed)
        self.img, self.render_obs = img, render
        self._wrist = None
        self._views = {}
        self.block_grasp = False             # True 면 닫아도 잡히지 않는다 (파지 실패 흉내)
        self.on_step = None                  # 주기마다 부를 함수 (실시간 화면용)
        self.reset()

    # ------------------------------------------------------------- 내부
    def _sync_kinematics(self):
        """모델 치수가 dofbot_kin (실물 값) 과 같은지 확인 -> 전문가의 IK 가 시뮬레이터와 정확히 맞는다"""
        pos = lambda b: self.m.body(b).pos
        model = {"H": (pos("link1")[2] + pos("link2")[2]) * 1000, "L2": pos("link3")[2] * 1000,
                 "L3": pos("link4")[2] * 1000, "L4": (pos("link5")[2] + self.m.site("tcp").pos[2]) * 1000}
        bad = {k: (round(v, 2), getattr(K, k)) for k, v in model.items() if abs(v - getattr(K, k)) > 0.01}
        if bad:
            raise RuntimeError("모델 치수가 dofbot_kin 과 다름 (모델, kin): %s" % bad)

    def _mocap(self, name):
        return self.m.body(name).mocapid[0]

    def _apply(self):
        q = K.servo_to_q(self.servo[:5])
        self.d.qpos[:5] = np.radians(q)
        u = float(np.clip((self.servo[5] - GRIP_OPEN) / (GRIP_CLOSE - GRIP_OPEN), 0, 1))
        slide = 0.032 * u
        if self.held is not None:            # 쥔 물체 폭에서 멈춘다 (손가락이 물체를 뚫지 않게)
            slide = min(slide, max(0.0, 0.032 - OBJ[self.kind[self.held]]["rad"] / 1000 + 0.004))
        self.d.qpos[5:7] = slide
        mujoco.mj_kinematics(self.m, self.d)
        if self.held is not None:
            R = self.d.site("tcp").xmat.reshape(3, 3)
            i = self._mocap(self.held)
            self.d.mocap_pos[i] = self.tcp_m() + R @ self._grip_off
            q = np.zeros(4)
            mujoco.mju_mat2Quat(q, (R @ self._grip_rot).ravel())
            self.d.mocap_quat[i] = q
        mujoco.mj_forward(self.m, self.d)

    def tcp_m(self):
        return self.d.site("tcp").xpos.copy()

    def tcp(self):
        """손가락 끝 위치 (mm)"""
        return self.tcp_m() * 1000

    def _grasp_point(self, name):
        x, y, z = self.d.mocap_pos[self._mocap(name)] * 1000
        return np.array([x, y, z + OBJ[self.kind[name]]["gz"]])

    def _try_grasp(self):
        if self.block_grasp:
            return
        tcp = self.tcp()
        best, bd = None, GRASP_TOL
        for n in self.names:
            if self.where[n] != "table":
                continue
            dist = np.linalg.norm(self._grasp_point(n) - tcp)
            if dist < bd:
                best, bd = n, dist
        if best is None:
            return
        R = self.d.site("tcp").xmat.reshape(3, 3)
        i = self._mocap(best)
        self._grip_off = R.T @ (self.d.mocap_pos[i] - self.tcp_m())
        Ro = np.zeros(9)
        mujoco.mju_quat2Mat(Ro, self.d.mocap_quat[i])
        self._grip_rot = R.T @ Ro.reshape(3, 3)
        self.held = best
        self.where[best] = "held"

    def _release(self):
        n, self.held = self.held, None
        i = self._mocap(n)
        x, y = self.d.mocap_pos[i][:2] * 1000
        box = in_box(x, y)
        inside_area = -60 <= x <= 400 and abs(y) <= 300
        self.where[n] = box or ("table" if inside_area else "floor")
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, self.d.mocap_quat[i])
        R = R.reshape(3, 3)
        yaw = math.degrees(math.atan2(R[1, 0], R[0, 0]))
        self.d.mocap_pos[i] = [x / 1000, y / 1000, 0.004 if box else 0.0]   # 바로 아래 바닥(박스 바닥)에 선다
        self.d.mocap_quat[i] = _yaw_quat(yaw)

    def _check_touch(self):
        """손가락 끝이 다른 물체 몸통 안으로 들어가면 '건드림' 으로 기록 (밀림은 계산하지 않는다)"""
        tx, ty, tz = self.tcp()
        for n in self.names:
            if self.where[n] != "table" or n == self.held:
                continue
            x, y, _ = self.d.mocap_pos[self._mocap(n)] * 1000
            o = OBJ[self.kind[n]]
            if math.hypot(tx - x, ty - y) < o["rad"] + 6 and tz < o["h"] + 4:
                if self.target is None or n != self.target:
                    self.touched.add(n)

    # ------------------------------------------------------------- 공개 API
    def in_look_view(self, x, y, z, margin=0.8):
        """점 (x, y, z) mm 이 LOOK 자세 손목 카메라 화면의 가운데 margin 비율 안에 보이는가"""
        if not hasattr(self, "_look_cam"):
            keep = self.servo.copy() if hasattr(self, "servo") else None
            self.servo, self.held = np.array(LOOK, float), None
            self._apply()
            cid = self.m.camera("wrist").id
            self._look_cam = (self.d.cam_xpos[cid].copy(), self.d.cam_xmat[cid].reshape(3, 3).copy(),
                              math.tan(math.radians(self.m.cam_fovy[cid]) / 2))
            if keep is not None:
                self.servo = keep
        p, R, t = self._look_cam
        c = R.T @ (np.array([x, y, z]) / 1000 - p)           # 카메라 좌표 (앞이 -z)
        if c[2] >= 0:
            return False
        return abs(c[0] / -c[2]) < margin * t and abs(c[1] / -c[2]) < margin * t

    def layout(self):
        """작업 매트 위 무작위 배치 (중심 간격 MIN_GAP 이상, 잡는 자세 · 들어 올린 자세 모두 IK 가 닿는 곳,
        visible 이면 LOOK 에서 손목 카메라에 보이는 곳)"""
        gap = MIN_GAP_VIEW if self.visible else MIN_GAP
        for _ in range(2000):
            pts = []
            for n in self.names:
                gz = OBJ[self.kind[n]]["gz"]
                for _ in range(200):
                    x, y = self.rng.uniform(*AREA_X), self.rng.uniform(*AREA_Y)
                    if self.visible and not self.in_look_view(x, y, OBJ[self.kind[n]]["h"] / 2.0):
                        continue
                    if all(math.hypot(x - px, y - py) >= gap for px, py in pts) \
                            and reachable(x, y, gz) and reachable(x, y, gz + 60):
                        pts.append((x, y))
                        break
                else:
                    break
            if len(pts) == len(self.names):
                return pts
        raise RuntimeError("물체를 놓을 자리를 찾지 못함 (물체가 너무 많다)")

    def reset(self, seed=None, positions=None, servo=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        mujoco.mj_resetData(self.m, self.d)
        self.servo = np.array(servo if servo is not None else LOOK, float)
        self.held, self.t, self.target = None, 0, None
        self.touched = set()
        self.where = {n: "table" for n in self.names}
        pts = positions or self.layout()
        for n, (x, y) in zip(self.names, pts):
            i = self._mocap(n)
            self.d.mocap_pos[i] = [x / 1000, y / 1000, 0]
            yaw = self.rng.uniform(-90, 90) if self.kind[n] in YAW_OBJ else 0.0
            self.d.mocap_quat[i] = _yaw_quat(yaw)
        self._apply()
        return self.observe()

    @property
    def pos(self):
        """물체 바닥 중심 (x, y, z) mm"""
        return {n: tuple(self.d.mocap_pos[self._mocap(n)] * 1000) for n in self.names}

    def z_grasp(self, name):
        return float(OBJ[self.kind[name]]["gz"])

    def step(self, servo6):
        """서보 목표 6 개 -> 속도 제한을 지켜 한 주기 (0.2 s) 움직인다"""
        goal = np.clip(np.asarray(servo6, float), S_LO, S_HI)
        prev = self.servo[5]
        self.servo = self.servo + np.clip(goal - self.servo, -MAX_STEP, MAX_STEP)
        if self.held is None and prev < GRASP_AT <= self.servo[5]:
            self._apply()
            self._try_grasp()
        elif self.held is not None and self.servo[5] <= RELEASE_AT:
            self._release()
        self._apply()
        self._check_touch()
        self.t += 1
        if self.on_step is not None:          # 화면 보기 (play.py): 주기마다 다시 그린다
            self.on_step()
        return self.observe() if self.render_obs else {"state": self.servo.copy()}

    def wrist_image(self):
        if self._wrist is None:
            self._wrist = mujoco.Renderer(self.m, self.img, self.img)
        self._wrist.update_scene(self.d, camera="wrist")
        return self._wrist.render().copy()

    def observe(self):
        return {"image": self.wrist_image() if self.render_obs else None, "state": self.servo.copy()}

    def view(self, camera="hero", w=480, h=360):
        """전경 (hero / side / top) 렌더"""
        key = (w, h)
        if key not in self._views:
            self._views[key] = mujoco.Renderer(self.m, h, w)
        r = self._views[key]
        r.update_scene(self.d, camera=camera)
        return r.render().copy()

    def close(self):
        for r in [self._wrist] + list(self._views.values()):
            if r is not None:
                r.close()
        self._wrist, self._views = None, {}


if __name__ == "__main__":
    from PIL import Image
    env = DofbotSim(objects=("pingpong", "eraser", "wood_cube"), seed=0)
    hero = env.view("hero", 640, 480)
    wrist = np.array(Image.fromarray(env.wrist_image()).resize((480, 480), Image.NEAREST))
    canvas = np.full((480, 640 + 480, 3), 255, np.uint8)
    canvas[:, :640], canvas[:, 640:] = hero, wrist
    Image.fromarray(canvas).save(os.path.join(HERE, "scene.png"))
    print("scene.png 저장 (왼쪽 전경, 오른쪽 손목 카메라 96x96 확대)")
    print("물체 위치 (mm):", {n: tuple(round(v) for v in p[:2]) for n, p in env.pos.items()})
    print("박스:", BOX, " LOOK:", LOOK)
