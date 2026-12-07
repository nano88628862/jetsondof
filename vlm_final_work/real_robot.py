# -*- coding: utf-8 -*-
"""실물 로봇 (Jetson, Python 3.6) - vla_agent.py 의 다섯 함수 + robot_executor 의 사전 점검

    observe()        : LOOK 확인 -> 두 번 관측 -> 두 관측에서 10 mm 안으로 같고 화면 가장자리에 걸리지 않은 물체만
    pick(obj, box)   : [사전 점검] 기록 전용 팔(ArmProxy)로 집기 -> 놓기 전체 서보 순서를 먼저 만들어
                       서보 범위 · IK · 구간별 작업대 높이 · 베이스 기둥 검사 (robot_executor.check_prims).
                       통과하면 실제로: 그리퍼 열기 -> 이동 높이로 물체 위 -> 내려가 쥐기 -> 이동 높이로 들기
    holding()        : 그리퍼 서보(6 번) 실제 각도 < 물체별 문턱 이면 잡음 (hold_thresholds.json)
    release()        : 빈손이면 그리퍼 열고 LOOK
    place(box)       : 높이를 지킨 채 박스 위 -> 내려 놓기 -> 올라가 LOOK -> LOOK 도착 확인
    home()           : LOOK + 도착 확인 (3 도 넘게 벗어나면 중단)

에이전트(vla_agent.py)가 잡기 확인 · 재시도 · 계획 · 3 분 제한을, 이 파일이 실행 전 안전 점검을 맡는다.
팀 파일(homography_move · dofbot_arm · robot_executor · run_command)은 고치지 않고 함수만 가져다 쓴다.
dry=True 면 모터 명령 없이 관측 · 계획 · 사전 점검까지만 (holding 은 True 로 본다).
"""
from __future__ import print_function

import json
import os
import time

import numpy as np

import homography_move as HM
import robot_executor as RE
import run_command as RC

HERE = os.path.dirname(os.path.abspath(__file__))
NAME = {"table tennis ball": "pingpong", "eraser": "eraser", "cube": "wood_cube", "battery": "battery",
        "Vita 500": "vita500", "paper cup": "paper_cup"}                    # YOLO 이름 -> 계획기 이름
HOLD_FILE = os.path.join(HERE, "hold_thresholds.json")                    # {"라벨": 여유(도)}
HOLD_MARGIN = 8.0                     # 재지 않은 물체: 명령한 닫힘 각보다 이만큼 덜 닫혔으면 잡음
SETTLE_S = 0.6                        # LOOK 으로 돌아온 뒤 관측 전 대기 (2026-12-06: 바로 찍으면 없는 물체가 보였다)


class SafetyStop(Exception):
    """LOOK 확인 실패 등 더 진행하면 안 되는 상태 (에이전트가 명령을 멈춘다)"""


def hm_args(dry, conf, scan):
    a = RC.hm_args(go=not dry, yes=True, conf=conf)          # run_command 와 같은 설정
    a.scan = scan
    return a


def plan_name(label):
    """'defective item:vita' -> ('vita500', 'vita'),  'battery' -> ('battery', 'none')"""
    if HM.is_defect(label):
        sub = label.split(":", 1)[1] if ":" in label else "unknown"
        return NAME.get(HM.DEFECT_PARENT.get(sub), "unknown"), sub
    return NAME.get(label, label), "none"


class RealRobot(object):
    def __init__(self, dry=False, conf=0.5, scan=None, homography="H.npy"):
        import dofbot_arm as arm
        import vision as Vi
        self.arm, self.Vi, self.dry = arm, Vi, dry
        self.a = hm_args(dry, conf, scan)
        # 관측은 팔을 움직이지 않는다. 단 --scan 은 베이스를 돌려야 하므로 실제 구동일 때만 움직임을 허용
        # (homography_move.observe 는 dry 면 scan 을 건너뛰고 한 장만 찍는다)
        self.a_obs = hm_args(dry or not scan, conf, scan)
        self.H = HM.load_h(homography)
        self.cam = HM.look_cam(arm)
        self.det, self.classes = HM.make_det(self.a)
        self.cap = Vi.open_camera(0)
        self.frame_wh = (int(self.cap.get(3) or 640), int(self.cap.get(4) or 480))
        self.boxes = {"left": tuple(HM.BOX_LEFT), "right": tuple(HM.BOX_RIGHT)}   # 실물에는 가운데 박스가 없다
        self.rows, self.t0, self._pick, self.last_error = {}, time.time(), None, None
        self.thresholds = {}
        if os.path.exists(HOLD_FILE):
            with open(HOLD_FILE) as f:
                self.thresholds = json.load(f)

    # ------------------------------------------------------------- 공통
    def now(self):
        return time.time() - self.t0

    def snapshot(self, label=""):
        pass

    def where(self):
        return {}

    def close(self):
        self.cap.release()
        self.det.close()

    def pose(self):
        """(LOOK 과의 최대 차이, 현재 서보 5 개) 또는 None (읽기 실패)"""
        return RC.pose_error(self.arm)

    def ensure_look(self):
        pe = self.pose()
        if pe is None:
            if not self.dry:
                raise SafetyStop("서보 자세 읽기 실패 -> 실제 구동 차단")
            return
        if pe[0] > RE.LOOK_TOL:
            raise SafetyStop("팔이 LOOK %s 이 아님 (현재 %s, %.0f도 차이)" % (self.arm.LOOK, pe[1], pe[0]))

    def home(self):
        if not self.dry:
            moved = self.pose() is None or self.pose()[0] > 0.5
            self.arm.move_pose(self.arm.LOOK)
            if moved:
                time.sleep(SETTLE_S)                # 흔들림이 멎고 움직이던 때의 프레임이 버퍼에서 빠질 때까지
        self.ensure_look()

    # ------------------------------------------------------------- 관측
    def _edge(self, d):
        x1, y1, x2, y2 = d.box[:4]
        w, h = self.frame_wh
        return x1 <= RE.EDGE_PX or y1 <= RE.EDGE_PX or x2 >= w - 1 - RE.EDGE_PX or y2 >= h - 1 - RE.EDGE_PX

    def _look_once(self):
        return HM.observe(self.arm, self.cap, self.det, self.classes, self.H, self.cam, self.a_obs) or []

    def observe(self):
        """두 번 관측해 같은 자리(10 mm)에 있고 화면 가장자리에 걸리지 않은 물체만 (robot_executor.locate 와 같은 기준).
        --scan 이면 여러 각도를 합친 결과라 가장자리 검사는 하지 않는다 (scan 이 가장자리에 안 걸린 쪽을 고른다)"""
        self.home()
        ctx = dict(arm=self.arm, cap=self.cap, det=self.det, classes=self.classes, H=self.H, cam=self.cam, a=self.a)
        rows2 = RE.vote_observe(ctx, self.a_obs, shots=1 if self.a_obs.scan else None)   # 웹과 같은 3 장 투표 (scan 은 1 회)
        if rows2 is None:
            raise RuntimeError("카메라 프레임을 얻지 못함 -> 관측 실패 (물체 없음으로 보지 않음)")
        self.rows, out, dropped = {}, [], []
        self.all_rows = list(rows2)                     # 집기 후보에서 빠진 물체도 이동 높이 계산에는 넣는다
        for r in rows2:
            d, label, p, x, y, info = r
            base = RC.base_name(label)
            if not (info or {}).get("stable", True):
                dropped.append("%s (%.0f, %.0f) 3회 관측 위치 차이 %.0f mm" % (label, x, y, info.get("spread", 0)))
                continue
            if not self.a.scan and self._edge(d):              # 잘림은 참고만 (위치를 정할 수 있으면 후보로 둔다)
                print("    [관측] 참고: %s (%.0f, %.0f) 화면 가장자리" % (label, x, y))
            i = len(out)
            name, defect = plan_name(label)
            self.rows[i] = r
            out.append({"id": i, "name": name, "label": label, "x": round(float(x), 1), "y": round(float(y), 1),
                        "h": float(p["h"]), "defect": defect, "conf": round(float(d.conf), 2)})
        if dropped:
            print("    [관측] 제외 (위치 불확실): " + "; ".join(dropped))
        return out

    # ------------------------------------------------------------- 집기 · 놓기 (같은 순서를 사전 점검 팔과 실제 팔에 쓴다)
    def _seq_pick(self, arm, k):
        return RE.seq_pick(arm, k)                   # 웹 실행기와 같은 순서 (robot_executor 공용)

    def _seq_pick_old(self, arm, k):
        p, pref = k["p"], k["pref"]
        zl = k["tz"] + p["lift"]
        arm.gripper(int(p["grip_open"]))
        if not (HM.move_tip(arm, k["tx"], k["ty"], k["zt"], pref, HM.TRAVEL_PITCH_MIN)
                and HM.move_tip(arm, k["tx"], k["ty"], zl, pref) and HM.move_tip(arm, k["tx"], k["ty"], k["tz"], pref)):
            return False
        arm.gripper(int(p["grip_close"]))
        return HM.move_tip(arm, k["tx"], k["ty"], zl, pref) and \
            HM.move_tip(arm, k["tx"], k["ty"], k["zt"], pref, HM.TRAVEL_PITCH_MIN)

    def _seq_place(self, arm, k, box):
        return RE.seq_place(arm, dict(k, place=self.boxes[box]))   # 웹 실행기와 같은 순서

    def _seq_place_old(self, arm, k, box):
        p, pref, zt = k["p"], k["pref"], k["zt"]
        bx, by = self.boxes[box]
        for wx, wy in HM.arc_points(k["tx"], k["ty"], bx, by):          # 높이를 지킨 채 박스 위로
            if not HM.move_tip(arm, wx, wy, zt, pref, HM.TRAVEL_PITCH_MIN):
                return False
        if not HM.move_tip(arm, bx, by, min(zt, max(p["place_z"], HM.TIP_Z_MIN)), pref, HM.TRAVEL_PITCH_MIN):
            return False
        arm.gripper(int(p["grip_open"]))
        HM.move_tip(arm, bx, by, zt, pref, HM.TRAVEL_PITCH_MIN)
        arm.move_pose(arm.LOOK)
        return True

    def pick(self, obj, box=None):
        """사전 점검 통과 + 동작 완료면 True (잡았는지는 holding 으로). 실패 이유는 last_error"""
        self.last_error = None
        r = self.rows.get(obj["id"])
        if r is None:
            self.last_error = "관측 목록에 없는 id"
            return False
        if box is not None and box not in self.boxes:
            self.last_error = "실물에 없는 박스 %s" % box
            return False
        d, label, p, x, y, info = r
        pl = HM.plan_pick(self.arm, x, y, p)
        if pl is None:
            self.last_error = "집는 자세 IK 없음 (%.0f, %.0f)" % (x, y)
            return False
        tx, ty, tz, text = pl
        others = [rr[2]["h"] for rr in getattr(self, "all_rows", self.rows.values())   # 가장자리 · 불확실 물체 포함
                  if np.hypot(rr[3] - x, rr[4] - y) > RE.DONE_MM]
        targets = [self.boxes[box]] if box else list(self.boxes.values())
        zt, ttext = min((HM.plan_travel(self.arm, tx, ty, tz, p, xy, max(others or [0.0])) for xy in targets),
                        key=lambda v: v[0])
        k = dict(tx=tx, ty=ty, tz=tz, zt=zt, p=p, label=label, x=x, y=y,
                 pref=HM.find_pitch(self.arm, tx, ty, tz) or 180)
        print("    pick %s: %s | %s" % (label, text, ttext))

        # ---- 사전 점검: 모터 없이 집기 -> 놓기 전체 순서를 만들어 검사 (robot_executor 와 같은 기준)
        pe = self.pose()
        start = pe[1] if pe else self.arm.LOOK
        for b in ([box] if box else sorted(self.boxes)):
            sim = RE.ArmProxy(self.arm, False, start=start)
            if not (self._seq_pick(sim, k) and self._seq_place(sim, k, b)):
                self.last_error = "사전 점검: 경로 중 갈 수 없는 지점 (IK · 작업 영역, 박스 %s)" % b
                return False
            ok, why = RE.check_prims(start, sim.prims)
            if not ok:
                self.last_error = "사전 점검 실패 (박스 %s): %s" % (b, why)
                return False
        print("    사전 점검 통과 (모터 명령 %d 개)" % len(sim.prims))
        self._pick = k
        if self.dry:
            return True
        if not self._seq_pick(self.arm, k):
            self.last_error = "실행 중 이동 거부 (IK)"
            self.home()
            return False
        return True

    def read_grip(self):
        dev = getattr(self.arm, "_arm", None)
        if dev is None:
            return None
        for _ in range(3):                          # 가끔 None 이 온다
            try:
                v = dev.Arm_serial_servo_read(6)
            except Exception:
                v = None
            if v is not None:
                return float(v)
            time.sleep(0.05)
        return None

    def holding(self):
        """그리퍼가 명령한 닫힘 각까지 닫히지 못했으면 물체를 문 것 (robot_executor.check_hold 공용).
        읽지 못하면 성공으로 보지 않고 SafetyStop (물체를 든 채일 수 있음)"""
        if self.dry or self._pick is None:
            return True
        held, txt = RE.check_hold(self.arm, self._pick)
        print("    holding: " + txt)
        if held is None:
            raise SafetyStop("파지 확인 불가 (%s) - 물체를 든 채일 수 있음" % txt)
        return held

    def holding_old(self):
        if self.dry or self._pick is None:
            return True
        time.sleep(0.2)
        ang = self.read_grip()
        close = float(self._pick["p"]["grip_close"])
        base = self._pick["label"].split(":")[0]
        margin = float(self.thresholds.get(self._pick["label"], self.thresholds.get(base, HOLD_MARGIN)))
        held = ang is None or ang < close - margin
        print("    holding: 그리퍼 읽은 값 %s (명령 %.0f, 문턱 %.1f) -> %s"
              % ("없음" if ang is None else "%.0f" % ang, close, close - margin, "잡음" if held else "빈손"))
        return held

    def release(self):
        if not self.dry:
            self.arm.gripper(int(self._pick["p"]["grip_open"]) if self._pick else self.arm.GRIP_OPEN)
        self.home()

    def place(self, box):
        if box not in self.boxes:
            self.last_error = "실물에 없는 박스 %s" % box
            self.release()
            return False
        if self.dry or self._pick is None:
            return True
        ok = self._seq_place(self.arm, self._pick, box)
        if not ok:
            self.last_error = "놓기 중 이동 거부 (IK)"
            self.arm.move_pose(self.arm.LOOK)
        self.ensure_look()                          # 실행 뒤 LOOK 복귀 확인 (robot_executor 와 같은 기준)
        return ok

    # ------------------------------------------------------------- 문턱값 재기
    def measure_hold(self, obj):
        """물체 하나를 집어 그리퍼 읽은 값을 잰 뒤 그 자리에 다시 내려놓는다 (빈손 값도 함께)"""
        p = self.rows[obj["id"]][2]
        out = {"label": obj["label"], "grip_close": p["grip_close"]}
        self.arm.gripper(int(p["grip_close"]))
        time.sleep(0.6)
        out["empty"] = self.read_grip()
        self.arm.gripper(int(p["grip_open"]))
        if self.pick(obj, sorted(self.boxes)[0]):
            time.sleep(0.2)
            out["held"] = self.read_grip()
            k = self._pick
            HM.move_tip(self.arm, k["tx"], k["ty"], k["tz"] + 5, k["pref"])      # 제자리에 내려놓기
            self.arm.gripper(int(p["grip_open"]))
            HM.move_tip(self.arm, k["tx"], k["ty"], k["zt"], k["pref"], HM.TRAVEL_PITCH_MIN)
        else:
            out["error"] = self.last_error
        self.home()
        return out
