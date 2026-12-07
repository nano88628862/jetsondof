# -*- coding: utf-8 -*-
"""(선택, PC) MuJoCo 에서 DOFBOT 단순화 모델을 움직여 직접 짠 FK 와 비교 (실습 E)

    pip install mujoco numpy          # Python 3.9 이상의 노트북 PC
    python sim_check.py               # 숫자 비교
    python -m mujoco.viewer --mjcf dofbot_simple.xml    # 3D 로 보기
"""
import numpy as np
import mujoco
import dofbot_kin as K

m = mujoco.MjModel.from_xml_path("dofbot_simple.xml")
d = mujoco.MjData(m)

servo = [120, 60, 60, 60, 90]
q = K.servo_to_q(servo)                     # 강의 약속의 관절각 (deg)

# 1) 기구학만: 관절각을 직접 넣고 위치 계산
d.qpos[:5] = np.radians(q)
mujoco.mj_forward(m, d)
print("FK 코드      :", np.round(K.fk(q)[:3], 1))
print("MuJoCo 기구학:", np.round(d.site("tcp").xpos * 1000, 1))

# 2) 물리 포함: 수직 자세에서 출발해 위치 제어기로 3초 동안 이동
mujoco.mj_resetData(m, d)
d.ctrl[:5] = np.radians(q)
for _ in range(int(3.0 / m.opt.timestep)):
    mujoco.mj_step(m, d)
print("MuJoCo 물리  :", np.round(d.site("tcp").xpos * 1000, 1), " 관절각", np.round(np.degrees(d.qpos[:5]), 1))
