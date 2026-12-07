# -*- coding: utf-8 -*-
"""비구동 테스트 공용 Mock: 가짜 팔 (모터 명령 기록만, 장치 없음), ctx, 관측 행"""
import os
import sys
import types

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import dofbot_kin as K  # noqa: E402
import homography_move as HM  # noqa: E402
import view_planner as V  # noqa: E402

LOOK = [90.0, 120.0, 0.0, 0.0, 90.0]
H = np.load(os.path.join(HERE, "H.npy"))
cam = tuple(float(v) for v in V.chain(K.servo_to_q(LOOK))["cam"])
a = types.SimpleNamespace(**{"cli_" + k: None for k in HM.PARAM_KEYS})
a.store, _ = HM.load_params(HM.PARAMS_FILE)


class FakeDev(object):
    """서보 읽기만 흉내 (모터 없음)"""
    def __init__(self, pose, grip=100.0):
        self.pose, self.grip = list(pose), grip

    def Arm_serial_servo_read(self, i):
        return self.grip if i == 6 else self.pose[i - 1]


class FakeArm(object):
    """dofbot_arm 대신: move_pose / gripper 를 기록만 (실제 장치 없음)"""
    LOOK = LOOK
    WORKSPACE = dict(x=(0, 300), y=(-260, 260), z=(5, 300))
    MARGIN = 3.0
    GRIP_OPEN, GRIP_CLOSE = 30, 135

    def __init__(self, grip=100.0):
        self._arm = FakeDev(LOOK, grip)
        self.sent = []

    def move_pose(self, s, t_ms=None):
        self.sent.append(("move", [float(v) for v in s[:5]]))
        self._arm.pose = [float(v) for v in s[:5]]

    def gripper(self, g):
        self.sent.append(("grip", float(g)))


def ctx_of(arm):
    return dict(arm=arm, a=a, H=H, cam=cam, cap=types.SimpleNamespace(get=lambda k: 640 if k == 3 else 480),
                boxes={"left": tuple(HM.BOX_LEFT), "right": tuple(HM.BOX_RIGHT)})


def row(label, x, y, info=None):
    D = types.SimpleNamespace(box=[300, 150, 380, 230], conf=0.9, name=label)
    return (D, label, HM.params_for(label, a), float(x), float(y), dict(info or {}, stable=True, intact=True,
                                                                        class_status="confirmed", final_base=label))


