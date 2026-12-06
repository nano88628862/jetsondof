# -*- coding: utf-8 -*-
"""정책 클라이언트 (Jetson, Python 3.6): 두 번 읽고(영상 · 각도), 한 번 묻고, 걸러서, 쓴다. 0.2 초마다

    # PC 한 대에서 통신 구조부터 확인 (터미널 두 개)
    python policy_server.py --model mini_vla.pt --port 8000
    python policy_client.py --sim --text "탁구공을 왼쪽 박스에 넣어줘"

    # 실물 (Jetson). ※ 실물에서는 아직 확인하지 않았다: 팔을 공중에 띄운 자세에서, 한 손을 전원 스위치에 두고,
    #   --speed 0.5 (속도 제한 절반) 로 먼저 시험한다
    python3 policy_client.py --url http://<노트북 IP>:8000/act --text "탁구공을 왼쪽 박스에 넣어줘" --speed 0.5

안전 필터 (정책을 믿지 않는다는 전제): 값 검사(NaN) · 서보 범위 · 속도 제한(한 주기 12 도, 그리퍼 40 도)
    · 작업 영역 (FK 로 미리 계산한 끝점이 바닥 5 mm 아래면 정지) · 서버가 2 초 안에 답하지 않으면 정지
"""
import argparse
import base64
import io
import json
import time

try:
    from urllib.request import Request, urlopen
except ImportError:                              # pragma: no cover
    from urllib2 import Request, urlopen

import numpy as np

import dofbot_kin as K

DT = 0.2
S_LO = np.array([0, 0, 0, 0, 0, 0], float)
S_HI = np.array([180, 180, 180, 180, 270, 180], float)
MAX_STEP = np.array([12, 12, 12, 12, 12, 40], float)
Z_MIN = 5.0


def safe_action(action, current, speed=1.0):
    """안전 필터. 통과한 서보 목표를 돌려주고, 위험하면 None."""
    a = np.asarray(action, float)
    if a.shape != (6,) or not np.all(np.isfinite(a)):
        return None
    a = np.clip(a, S_LO, S_HI)                                              # 1) 서보 가동 범위
    a = current + np.clip(a - current, -MAX_STEP * speed, MAX_STEP * speed)  # 2) 속도 제한
    x, y, z, _ = K.fk(K.servo_to_q(a[:5]))                                  # 3) 작업 영역
    if z < Z_MIN or not (-50 <= x <= 330) or abs(y) > 280:
        return None
    return a


def ask(url, jpeg, state, text, timeout=2.0):
    body = json.dumps({"image": base64.b64encode(jpeg).decode(), "state": [float(v) for v in state],
                       "text": text}).encode("utf-8")
    try:
        r = urlopen(Request(url, body, {"Content-Type": "application/json"}), timeout=timeout)
        return np.asarray(json.loads(r.read().decode("utf-8"))["actions"], float)
    except Exception as e:
        print("[정지] 서버 응답 없음:", e)
        return None


class SimBody(object):
    """--sim: Jetson 대신 시뮬레이터가 몸 역할 (서버 · 전처리 · 안전 필터를 실물 전에 모두 지나가 본다)"""

    def __init__(self, seed=0):
        from sim_env import DofbotSim
        self.env = DofbotSim(seed=seed)

    def read(self):
        from PIL import Image
        buf = io.BytesIO()
        Image.fromarray(self.env.wrist_image()).save(buf, "JPEG", quality=90)
        return buf.getvalue(), self.env.servo.copy()

    def write(self, a):
        self.env.step(a)


class RealBody(object):
    """Jetson 실물: 손목 카메라 640 x 480 JPEG + Arm_Lib 서보 읽기 / 쓰기. ※ 실물 미확인"""

    def __init__(self, camera=0):
        import cv2
        from Arm_Lib import Arm_Device
        self.cv2, self.arm = cv2, Arm_Device()
        self.cap = cv2.VideoCapture(camera)
        self.last = [90, 120, 0, 0, 90, 30]

    def read(self):
        for _ in range(2):                           # 버퍼에 남은 옛 프레임 버리기
            self.cap.read()
        ok, frame = self.cap.read()
        if not ok:
            raise RuntimeError("카메라 프레임 없음")
        jpeg = self.cv2.imencode(".jpg", frame)[1].tobytes()       # OpenCV 는 BGR 그대로 JPEG 로 (서버가 RGB 로 읽는다)
        s = [self.arm.Arm_serial_servo_read(i + 1) for i in range(6)]
        self.last = [self.last[i] if v is None else v for i, v in enumerate(s)]
        return jpeg, np.array(self.last, float)

    def write(self, a):
        a = [int(round(v)) for v in a]
        self.arm.Arm_serial_servo_write6(a[0], a[1], a[2], a[3], a[4], a[5], int(DT * 1000))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000/act")
    ap.add_argument("--text", required=True)
    ap.add_argument("--sim", action="store_true")
    ap.add_argument("--max-steps", type=int, default=70)
    ap.add_argument("--n-exec", type=int, default=4)
    ap.add_argument("--speed", type=float, default=1.0, help="속도 제한 배율 (실물 첫 시험은 0.5)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    body = SimBody(a.seed) if a.sim else RealBody()
    for t in range(0, a.max_steps, a.n_exec):
        jpeg, state = body.read()                    # 영상 + 서보 각
        actions = ask(a.url, jpeg, state, a.text)    # 응답 없으면 정지
        if actions is None:
            return
        for act in actions[:a.n_exec]:
            t0 = time.time()
            act = safe_action(act, state, a.speed)
            if act is None:
                print("[정지] 안전 필터가 막음")
                return
            body.write(act)
            state = act
            if not a.sim:
                time.sleep(max(0.0, DT - (time.time() - t0)))
    print("끝. 마지막 서보:", np.round(state, 1))
    if a.sim:
        print("물체 위치:", body.env.where)


if __name__ == "__main__":
    main()
