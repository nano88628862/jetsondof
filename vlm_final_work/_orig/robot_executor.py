# -*- coding: utf-8 -*-
"""공통 실제 구동 실행기 - L2 고정 분류 / L3 · L4 자연어 계획이 같은 실행기를 쓴다.

기존 기능만 재사용한다 (수정 없음):
    관측 · ROI      run_command.observe_roi  (HM.observe: YOLO + H.npy + 불량 하위 종류)
    파지 계획 · IK  homography_move.plan_pick / do_pick_place / tip_servo  (grasp_params.json 클래스별 값)
    모터 출구       dofbot_arm.move_pose / gripper -> _send (서보 범위 검사)
    경로 검사       view_planner._arm_points (작업대 높이 · 베이스 기둥), dofbot_kin 서보 범위

안전 흐름 (물체 하나마다, 첫 번째 물체부터)
    1. 자세 읽기 -> 실패하면 실제 구동 차단. LOOK 에서 3 도 넘게 벗어나 있으면 중단 (H.npy 좌표가 틀림)
    2. 최신 좌표 재검출: 두 번 관측해 같은 종류 · 가장 가까운 물체로 다시 맞춘다.
       못 찾음 / 같은 종류 후보가 비슷한 거리에 둘 / 화면 가장자리에 걸림 / 두 관측의 위치 차이 > 10 mm -> 중단
    3. 사전 점검: do_pick_place 를 '기록 전용 팔' (ArmProxy motion=False) 로 먼저 돌려 실제와 똑같은 서보 순서를 얻고
       서보 범위 · 작업 영역(IK) · 구간별 작업대 높이 · 베이스 기둥을 검사. 하나라도 실패하면 모터 명령 없이 중단
    4. (실제 구동일 때만) 같은 함수를 실제 팔로 실행. 정지 요청은 다음 모터 명령 전에 받아 LOOK 복귀만 허용
    5. 다시 자세 확인 (LOOK 복귀) + 재관측으로 물체가 원래 자리에서 사라졌는지 확인 (못 옮겼으면 중단)

작업 도중 Y/N 입력은 없다 (최종 평가 모드). 실제 구동 여부는 실행 전에 한 번 정한다.

터미널 (Jetson, ~/project/vlm.  카메라를 쓰는 다른 프로그램은 먼저 끌 것):
    python3 robot_executor.py --l2            # L2 모의 실행 (모터 없음, 기본)
    python3 robot_executor.py --l2 --go       # L2 실제 구동 (팔이 LOOK 에 있어야 함, 확인 질문 없음)
"""
from __future__ import print_function

import argparse
import copy
import json
import os
import sys
import threading
import time

import numpy as np

import dofbot_kin as K
import homography_move as HM
import run_command as RC
import view_planner as V

LOOK_TOL = 3.0          # LOOK 과의 최대 차이 (도). run_command 와 같은 기준
STABLE_MM = 10.0        # 두 번 관측한 같은 물체의 위치 차이 상한
AMBIG_MM = 10.0         # 같은 종류 두 후보의 거리 차가 이보다 작으면 어느 것인지 불확실
EDGE_PX = 3             # bbox 가 화면 가장자리 이만큼 안이면 일부만 보인 것 (중심이 틀림)
DONE_MM = 20.0          # 옮긴 뒤 원래 자리 이 거리 안에 같은 종류가 있으면 '못 옮김'
GRASP_Z_SLACK = 3.0     # 집는 구간(수직 하강 · 상승)은 작업대 하한을 HM.TIP_Z_MIN - 이 값으로 (그 밖은 V.Z_MIN)
SEG_STEPS = 20
L2_RIGHT = ("Vita 500", "paper cup")        # L2: 비타500 · 종이컵 -> 오른쪽, 나머지 정상 부품 -> 왼쪽, 불량품은 대상 아님
L2_MAX_ITEMS = 12


class StopRequested(Exception):
    """사용자 정지 요청 (모터 명령 사이에서 받는다)"""


class ExecAbort(Exception):
    """안전 중단 (이유 문자열)"""


class EdgeCut(ExecAbort):
    """LOOK 에서 심하게 잘림 (귀퉁이 / 추정 중심 오차 큼). sides = 닿은 화면 변 -> 그쪽 회전 자세로 추가 관측 가능"""
    def __init__(self, msg, sides):
        ExecAbort.__init__(self, msg)
        self.sides = sides


# ================================================================ 팔 대리 객체
class ArmProxy(object):
    """기존 HM 함수에 dofbot_arm 대신 넘긴다. HM 이 쓰는 것만 제공 (LOOK, WORKSPACE, MARGIN, move_pose, gripper).
    motion=False : 모터 명령 없이 서보 순서만 기록 (사전 점검 · Dry-run)
    motion=True  : 실제 dofbot_arm 으로 전달 (안전 계층 _send 그대로). stop 이 켜지면 LOOK 복귀 외 명령을 막는다"""

    def __init__(self, arm, motion, stop=None, on_prim=None, start=None):
        self._real, self.motion, self.stop, self.on_prim = arm, motion, stop, on_prim
        self.LOOK = list(arm.LOOK)
        self.WORKSPACE, self.MARGIN = arm.WORKSPACE, arm.MARGIN
        self.GRIP_OPEN, self.GRIP_CLOSE = arm.GRIP_OPEN, arm.GRIP_CLOSE
        self._arm = getattr(arm, "_arm", None)
        self.prims = []
        self.cur = [float(v) for v in (start or arm.LOOK)][:5]

    def _is_look(self, s):
        return max(abs(float(a) - float(b)) for a, b in zip(s, self.LOOK)) < 0.5

    def move_pose(self, servo5, t_ms=None):
        s = [float(v) for v in list(servo5)[:5]]
        if self.stop is not None and self.stop.is_set() and not self._is_look(s):
            raise StopRequested()
        self.prims.append(("move", s))
        if self.on_prim:
            self.on_prim("move", s, self)
        if self.motion:
            self._real.move_pose(s, t_ms)
        self.cur = s

    def gripper(self, angle):
        if self.stop is not None and self.stop.is_set():
            raise StopRequested()
        self.prims.append(("grip", float(angle)))
        if self.on_prim:
            self.on_prim("grip", float(angle), self)
        if self.motion:
            self._real.gripper(angle)

    def move_xyz(self, *a, **k):              # HM.do_pick_place 경로에서는 쓰지 않는다 (쓰면 바로 알 수 있게)
        raise RuntimeError("ArmProxy: move_xyz 는 지원하지 않음")


# ================================================================ 경로 검사
def pose_in_limits(s):
    """dofbot_arm._send 와 같은 서보 범위 (여유 없음: LOOK 의 서보 3 = 0 이 경계값).
    IK 로 만든 자세는 tip_servo 가 이미 MARGIN 3 도 안쪽만 고른다"""
    for i, v in enumerate(s[:5]):
        if not (K.SERVO_MIN[i] <= v <= K.SERVO_MAX[i]):
            return False, "서보 %d 범위 밖 (%.0f)" % (i + 1, v)
    return True, ""


def segment_ok(s0, s1, z_min):
    """서보 공간 직선 보간 구간의 팔 점들이 작업대 높이 · 베이스 기둥을 침범하지 않는지 (view_planner.check_pose 와 같은 기준)"""
    a, b = np.asarray(s0[:5], float), np.asarray(s1[:5], float)
    for t in np.linspace(0.0, 1.0, SEG_STEPS):
        P = V._arm_points(K.servo_to_q(list(a + t * (b - a))))
        if np.any(P[:, 2] < z_min):
            return False, "작업대 높이 (팔 최저 %.0f mm < %.0f)" % (float(P[:, 2].min()), z_min)
        if np.any((P[:, 2] < K.H - 5.0) & (np.hypot(P[:, 0], P[:, 1]) < V.BASE_R)):
            return False, "베이스 기둥 침범"
    return True, ""


def check_prims(start, prims):
    """do_pick_place 서보 순서 검사. 이동 순서: [시작, 이동높이, 들기높이, 쥐기, 들기높이, ...]
    쥐기 자세로 내려가고 올라오는 두 구간만 작업대 하한을 TIP_Z_MIN - 여유로 (같은 x, y 수직 이동)"""
    moves = [list(start)[:5]] + [s for k, s in prims if k == "move"]
    for i, s in enumerate(moves[1:], 1):
        ok, why = pose_in_limits(s)
        if not ok:
            return False, "%d번 자세: %s" % (i, why)
    low = HM.TIP_Z_MIN - GRASP_Z_SLACK
    for i in range(len(moves) - 1):
        zmin = low if i in (2, 3) else V.Z_MIN
        ok, why = segment_ok(moves[i], moves[i + 1], zmin)
        if not ok:
            return False, "%d->%d 구간: %s" % (i, i + 1, why)
    return True, ""


def l2_box(label):
    """L2 고정 규칙. 불량품은 L2 대상이 아님 (None)"""
    if HM.is_defect(label):
        return None
    return "right" if RC.base_name(label) in L2_RIGHT else "left"


# ================================================================ 집기 · 놓기 순서 (웹 실행기 · real_robot · vla_agent 공용)
HERE = os.path.dirname(os.path.abspath(__file__))
HOLD_FILE = os.path.join(HERE, "hold_thresholds.json")   # {"라벨": 여유(도)} - real_robot --measure-hold 로 잰 값
HOLD_MARGIN = 8.0                                         # 재지 않은 물체: 명령한 닫힘 각보다 이만큼 덜 닫혔으면 잡음
MAX_RETRY = 2                                             # 빈손이면 다시 관측해 다시 잡는 횟수 (vla_agent 와 같음)


class SafetyAbort(ExecAbort):
    """더 진행하면 안 되는 상태 (자세 읽기 실패 · LOOK 확인 실패 · 그리퍼 읽기 실패 · 놓기 실패 · 동작 중 IK 거부)"""


REDETECT_SHOTS = 2      # 파지 직전 · 결과 확인 · LOOK 장면: 같은 자세에서 두 번 관측 (투표 · 위치 안정성)


def vote_observe(ctx, a_obs, shots=None):
    """LOOK 에서 연속 관측 (기본 REDETECT_SHOTS = 2 장, 회전 없음) -> multi_view.vote_groups 로 물체마다 하나.
    반환 rows (d, 최종 라벨, 파라미터, x 중앙값, y 중앙값, info{votes, mean_conf, n_shots, spread, stable, intact, edge})"""
    import multi_view as MV
    n = shots or REDETECT_SHOTS
    all_shots = []
    for _ in range(n):
        rows = RC.observe_roi(ctx["arm"], ctx["cap"], ctx["det"], ctx["classes"], ctx["H"], ctx["cam"], a_obs) or []
        all_shots.append([dict(box=[float(b) for b in r[0].box[:4]], label=r[1], name=r[1], base=RC.base_name(r[1]),
                               conf=float(r[0].conf), x=float(r[3]), y=float(r[4]), h=float(r[2]["h"]),
                               edge=int((r[5] or {}).get("edge", 0)), row=r) for r in rows])
    out = []
    for v in MV.vote_groups(all_shots):
        d, _lab, _p, _x, _y, info = v["row"]
        info = dict(info or {}, votes=v["votes"], mean_conf=v["mean_conf"], n_shots=v["n_shots"], shots=v["shots"],
                    spread=v["spread"], stable=v["stable"], intact=v["intact"], edge=v["edge"])
        out.append((d, v["label"], HM.params_for(v["label"], ctx["a"]), v["x"], v["y"], info))
    return out


def votes_text(info):
    v = (info or {}).get("votes") or {}
    return u" · ".join("%s %d" % kv for kv in sorted(v.items(), key=lambda kv: -kv[1]))


def plan_motion(arm, row, rows, place_xy):
    """row (d, label, p, x, y, info) -> (동작 계획 dict, None) 또는 (None, 이유).  place_xy: 놓을 곳 또는 None (들고 멈춤)"""
    d, label, p, x, y, info = row
    pl = HM.plan_pick(arm, x, y, p)
    if pl is None:
        return None, u"집는 자세 IK 없음 (%.0f, %.0f)" % (x, y)
    tx, ty, tz, text = pl
    others = [r[2]["h"] for r in rows if np.hypot(r[3] - x, r[4] - y) > DONE_MM]   # 대상 자신 제외, 잘린 물체 포함
    zt, ttext = HM.plan_travel(arm, tx, ty, tz, p, place_xy, max(others or [0.0]))
    return dict(tx=tx, ty=ty, tz=tz, zt=zt, p=p, label=label, x=float(x), y=float(y), place=place_xy,
                pref=HM.find_pitch(arm, tx, ty, tz) or 180, text=u"%s | %s" % (text, ttext)), None


def seq_pick(arm, k):
    """그리퍼 열기 -> 이동 높이로 물체 위 -> 들기 높이 -> 쥐는 높이 -> 쥐기 -> 들기 -> 이동 높이 (HM.do_pick_place 앞부분)"""
    p, pref = k["p"], k["pref"]
    zl = k["tz"] + p["lift"]
    arm.gripper(int(p["grip_open"]))
    if not (HM.move_tip(arm, k["tx"], k["ty"], k["zt"], pref, HM.TRAVEL_PITCH_MIN)
            and HM.move_tip(arm, k["tx"], k["ty"], zl, pref) and HM.move_tip(arm, k["tx"], k["ty"], k["tz"], pref)):
        return False
    arm.gripper(int(p["grip_close"]))
    return HM.move_tip(arm, k["tx"], k["ty"], zl, pref) and \
        HM.move_tip(arm, k["tx"], k["ty"], k["zt"], pref, HM.TRAVEL_PITCH_MIN)


def seq_place(arm, k):
    """높이를 지킨 채 박스 위 -> 내려 놓기 -> 그리퍼 열기 -> 올라가 LOOK (HM.do_pick_place 뒷부분)"""
    p, pref, zt = k["p"], k["pref"], k["zt"]
    bx, by = k["place"]
    for wx, wy in HM.arc_points(k["tx"], k["ty"], bx, by):
        if not HM.move_tip(arm, wx, wy, zt, pref, HM.TRAVEL_PITCH_MIN):
            return False
    if not HM.move_tip(arm, bx, by, min(zt, max(p["place_z"], HM.TIP_Z_MIN)), pref, HM.TRAVEL_PITCH_MIN):
        return False
    arm.gripper(int(p["grip_open"]))
    HM.move_tip(arm, bx, by, zt, pref, HM.TRAVEL_PITCH_MIN)
    arm.move_pose(arm.LOOK)
    return True


def read_grip(arm):
    dev = getattr(arm, "_arm", None)
    if dev is None:
        return None
    for _ in range(3):                                   # 가끔 None 이 온다
        try:
            v = dev.Arm_serial_servo_read(6)
        except Exception:
            v = None
        if v is not None:
            return float(v)
        time.sleep(0.05)
    return None


def check_hold(arm, k):
    """그리퍼 서보 (6 번) 가 명령한 닫힘 각까지 닫히지 못했으면 물체를 문 것.
    반환 (True 잡음 / False 빈손 / None 읽기 실패, 설명). 읽기 실패를 잡음으로 보지 않는다"""
    time.sleep(0.2)
    th = {}
    if os.path.exists(HOLD_FILE):
        try:
            with open(HOLD_FILE) as f:
                th = json.load(f)
        except ValueError:
            th = {}
    ang = read_grip(arm)
    close = float(k["p"]["grip_close"])
    base = k["label"].split(":")[0]
    v = th.get(k["label"], th.get(base, HOLD_MARGIN))
    if isinstance(v, str) and v.lower() == "skip":     # 종이컵처럼 눌리는 물체: 쥐어도 그리퍼가 거의 끝까지 닫힌다
        return True, u"그리퍼 %s (명령 %.0f) -> 확인 생략 (눌리는 물체: 놓은 뒤 재관측으로 확인)" % (
            "-" if ang is None else "%.0f" % ang, float(k["p"]["grip_close"]))
    margin = float(v)
    if ang is None:
        return None, u"그리퍼 서보 읽기 실패"
    held = ang < close - margin
    return held, u"그리퍼 %.0f (명령 %.0f, 문턱 %.1f) -> %s" % (ang, close, close - margin, u"잡음" if held else u"빈손")


# ================================================================ 실행기
class Executor(object):
    """웹 · 터미널 공용 단일 실행 흐름.  물체 하나마다
        최신 좌표 (LOOK 두 번 관측, 회전 관측 대상 · LOOK 에서 심하게 잘린 물체는 그 회전 자세에서 두 번 관측 -> LOOK 복귀)
        -> 사전 점검 (기록 전용 팔로 집기 · 놓기 전체 서보 순서: 서보 범위 · IK · 작업대 · 베이스)
        -> 집기 -> 그리퍼 서보로 잡았는지 확인 (빈손: 놓고 다시 관측해 최대 MAX_RETRY 회 재시도, 읽기 실패: 안전 중단)
        -> 놓기 (실패: 안전 중단) -> LOOK 확인 -> 원래 자리가 비었는지 확인
    ctx: arm(모듈), cap, det, classes, H, cam, a(hm_args), boxes{이름: (x, y)}
    motion: True 면 실제 구동.  sweep_ok: 웹 '회전 경로 확인' (베이스 회전 사각지대).  report(state): 진행 상태 (웹)"""

    def __init__(self, ctx, motion, stop=None, report=None, level="-", sweep_ok=False, max_retry=MAX_RETRY, **_old):
        self.c = ctx
        self.motion = bool(motion)
        self.sweep_ok = bool(sweep_ok)
        self.max_retry = int(max_retry)
        self.stop = stop or threading.Event()
        self._report = report
        self.a_obs = copy.copy(ctx["a"])
        self.a_obs.dry = True                       # 관측은 절대 팔을 움직이지 않는다 (LOOK 은 실행기가 확인)
        self.a_obs.scan = None
        w = ctx["cap"].get(3) or 640
        h = ctx["cap"].get(4) or 480
        self.frame_wh = (int(w), int(h))
        self.state = {"mode": "go" if self.motion else "dry", "level": level, "phase": u"준비", "tasks": [],
                      "result": None, "reason": None}

    # ---------------------------------------------------------------- 표시
    def report(self, phase=None, **task_update):
        if phase:
            self.state["phase"] = phase
            print(u"  [실행] %s" % phase)
        if task_update and self.state["tasks"]:
            self.state["tasks"][-1].update(task_update)
        if self._report:
            self._report(copy.deepcopy(self.state))

    def new_task(self, **kw):
        t = dict(i=len(self.state["tasks"]) + 1, state=u"대기", detail="")
        t.update(kw)
        self.state["tasks"].append(t)
        self.report()

    def check_stop(self):
        if self.stop.is_set():
            raise StopRequested()

    # ---------------------------------------------------------------- 자세 · 관측
    def read_pose(self):
        pe = RC.pose_error(self.c["arm"])
        if pe is None:
            if self.motion:
                raise SafetyAbort(u"서보 자세 읽기 실패 -> 실제 구동 차단")
            return None
        return pe

    def ensure_look(self):
        pe = self.read_pose()
        if pe is not None and pe[0] > LOOK_TOL:
            raise SafetyAbort(u"팔이 LOOK %s 이 아님 (현재 %s, %.0f도 차이)" % (self.c["arm"].LOOK, pe[1], pe[0]))
        return pe

    def observe(self):
        """LOOK 두 번 관측 (vote_observe). L2 ~ L5 · 파지 직전 · 결과 확인 모두 이것"""
        return vote_observe(self.c, self.a_obs)

    def edge(self, d):
        x1, y1, x2, y2 = d.box[:4]
        w, h = self.frame_wh
        return x1 <= EDGE_PX or y1 <= EDGE_PX or x2 >= w - 1 - EDGE_PX or y2 >= h - 1 - EDGE_PX

    def edge_note(self, box, label, h, where):
        """화면 가장자리 잘림은 참고 정보 (차단하지 않음). 반환 (닿은 변, 심한 잘림 여부)"""
        import multi_view as MV
        sides, est, severe = MV.edge_info(box, self.c["H"], self.c["cam"], label, float(h))
        if sides:
            txt = u"%s %s 화면 %s 변 잘림%s" % (where, label, "/".join(sides),
                                           (u" (추정 중심 오차 %.0f mm)" % est) if est is not None else u"")
            self.report(u"참고: " + txt)
            if self.state["tasks"]:
                self.state["tasks"][-1]["warn"] = txt
        return sides, severe

    def locate(self, name, hint, rows):
        """LOOK 최신 좌표 (3 장 투표 결과). 같은 물체 = 최종 클래스가 같거나 그 클래스에 표가 있는 것 중 hint 에 가장 가까운 것.
        클래스 이중 검출은 차단하지 않는다. 위치를 정할 수 없을 때 (못 찾음 · 같은 종류 둘 · 불안정) 만 ExecAbort.
        반환 (확정 클래스 + 최신 위치 row, 닿은 변, 심한 잘림)"""
        base = RC.base_name(name)
        c1 = sorted([(float(np.hypot(r[3] - hint[0], r[4] - hint[1])), i) for i, r in enumerate(rows)
                     if RC.base_name(r[1]) == base or base in ((r[5] or {}).get("votes") or {})])
        if not c1 or c1[0][0] > RC.REMATCH_MM:
            raise ExecAbort(u"%s 를 (%.0f, %.0f) 근처 %.0f mm 안에서 찾지 못함" % (name, hint[0], hint[1], RC.REMATCH_MM))
        if len(c1) > 1 and c1[1][0] - c1[0][0] < AMBIG_MM:
            raise ExecAbort(u"같은 종류 물체 두 개가 비슷한 거리 (%.0f / %.0f mm) -> 대상 불확실" % (c1[0][0], c1[1][0]))
        r = rows[c1[0][1]]
        info = r[5] or {}
        if not info.get("stable", True):
            raise ExecAbort(u"%s 위치 불안정 (재검출 위치 차이 %.0f mm)" % (r[1], info.get("spread", 0)))
        sides, severe = self.edge_note(r[0].box, r[1], r[2]["h"], u"LOOK") if not info.get("intact", True) else ([], False)
        if info.get("votes") and len(info["votes"]) > 1:
            self.report(u"참고: 클래스 투표 %s -> %s (계획 클래스 %s 사용)" % (votes_text(info), r[1], name))
        row = (r[0], name, HM.params_for(name, self.c["a"]), r[3], r[4], info)     # 확정 클래스 + 최신 위치
        return row, sides, severe

    def locate_rot(self, o, label, v):
        """회전 자세 3 장 투표 관측에서 대상 확정. 클래스 이중 검출 · 잘림은 참고, 못 찾음 · 같은 종류 둘 · 불안정만 중단"""
        c1 = sorted([(float(np.hypot(d["x"] - o["x"], d["y"] - o["y"])), i) for i, d in enumerate(v["dets"])
                     if d["base"] == label or label in (d.get("votes") or {})])
        if not c1 or c1[0][0] > RC.REMATCH_MM:
            raise ExecAbort(u"%s 를 %s 에서 (%.0f, %.0f) 근처 %.0f mm 안에 못 찾음" % (label, v["name"], o["x"], o["y"], RC.REMATCH_MM))
        if len(c1) > 1 and c1[1][0] - c1[0][0] < AMBIG_MM:
            raise ExecAbort(u"같은 종류 물체 두 개가 비슷한 거리 -> 대상 불확실 (%s)" % v["name"])
        d = v["dets"][c1[0][1]]
        if not d["stable"]:
            raise ExecAbort(u"%s 위치 불안정 (%s 3회 관측 차이 %.0f mm)" % (label, v["name"], d.get("spread", 0)))
        if d["edge"]:
            self.report(u"참고: %s %s 화면 %s 변 잘림" % (v["name"], label, "/".join(d.get("edge_sides") or [])))
        if len(d.get("votes") or {}) > 1:
            self.report(u"참고: %s 클래스 투표 %s" % (v["name"], votes_text(d)))
        return d

    def _known(self, by_id, exclude=None):
        return [dict(x=q["x"], y=q["y"], h=q.get("h") or 0.0, name=q["name"]) for q in (by_id or {}).values()
                if q is not exclude and "x" in q]

    def rot_locate(self, o, s1, by_id):
        """회전 자세 s1 에서 두 번 재검출 -> 최신 로봇 좌표 -> LOOK 복귀. 반환 (row, rows)"""
        import multi_view as MV
        label = RC.base_name(o["name"])
        p = HM.params_for(o["name"] if ":" in o["name"] else label, self.c["a"])
        if not self.motion:                                    # Dry-run: 회전하지 않으므로 통합 좌표로 사전 점검
            self.report(u"Dry-run: %s 회전 재검출은 실제 구동에서. 통합 좌표 사용" % MV.view_name(s1))
            return (None, o["name"], p, float(o["x"]), float(o["y"]), {}), []
        if not self.sweep_ok:
            raise ExecAbort(u"%s 로 회전해야 함 -> 웹 '회전 경로 확인' 필요 (베이스 회전 사각지대)" % MV.view_name(s1))
        rows0 = self.observe()
        known = self._known(by_id, o) + [dict(x=r[3], y=r[4], h=r[2]["h"], name=r[1]) for r in rows0]
        look_poly = MV.footprint(self.c["H"], self.c["cam"], MV.LOOK_S1)
        side_poly = MV.footprint(self.c["H"], self.c["cam"], s1)
        sc = MV.Scanner(self.c, True, self.stop, lambda text, **kw: self.report(text), sweep_ok=True)
        try:
            self.report(u"%s 로 회전 (최신 좌표 재검출)" % MV.view_name(s1), state=u"회전")
            sc.goto(s1, known, [look_poly])
            self.check_stop()
            v2 = sc.capture(s1, shots=REDETECT_SHOTS)               # 그 회전 자세에서 두 번 재검출
            try:
                d = self.locate_rot(o, label, v2)
            finally:
                sc.goto(MV.LOOK_S1, known, [look_poly, side_poly])      # 찾았든 못 찾았든 LOOK 으로 돌아온다
        except MV.ScanStop:
            raise StopRequested()                                    # 지금 자세에서 멈춤 (강제 LOOK 복귀 안 함)
        except MV.ScanAbort as e:
            raise SafetyAbort(u"회전 관측 중단: %s" % e)
        self.ensure_look()
        rows = rows0 + [(None, q["name"], {"h": q["h"]}, q["x"], q["y"], {}) for q in v2["dets"]]
        self.report(u"%s 재검출 (%.0f, %.0f) -> LOOK" % (MV.view_name(s1), d["x"], d["y"]), state=u"재검출 OK",
                    xy=[round(d["x"]), round(d["y"])], label=o["name"], view=MV.view_name(s1), votes=votes_text(d))
        return (None, o["name"], HM.params_for(o["name"], self.c["a"]), float(d["x"]), float(d["y"]), d), rows

    def relocate(self, o, by_id):
        """최신 좌표 확보. 회전 관측 대상은 그 자세에서, LOOK 대상은 LOOK 에서 (심하게 잘렸고 회전할 수 있으면 잘린 쪽에서 다시).
        반환 (row, 주변 rows, 사용한 서보 1 각도)"""
        s1 = float(o.get("rep_s1") or 90.0)
        if abs(s1 - 90.0) > 0.5:
            row, rows = self.rot_locate(o, s1, by_id)
            return row, rows, s1
        self.ensure_look()
        self.report(u"최신 좌표 재검출 (%s)" % o["name"], state=u"재검출")
        rows2 = self.observe()                                     # 3 장 투표
        self.check_stop()
        row, sides, severe = self.locate(o["name"], (o["x"], o["y"]), rows2)
        lr = [s for s in sides if s in ("left", "right")]
        if severe and len(lr) == 1 and self.motion and self.sweep_ok:
            s1b = 110.0 if lr[0] == "left" else 70.0               # 화면 왼쪽 = 로봇 왼쪽 (+y) -> 베이스 110
            try:
                row2, rows_b = self.rot_locate(dict(o, x=row[3], y=row[4]), s1b, by_id)
                return row2, rows_b, s1b
            except ExecAbort as e:
                if isinstance(e, SafetyAbort):
                    raise
                self.report(u"추가 관측 실패 -> LOOK 좌표로 진행: %s" % e)
        self.report(state=u"재검출 OK", xy=[round(row[3]), round(row[4])], label=row[1], votes=votes_text(row[5]))
        return row, rows2, 90.0

    def verify_gone(self, row, s1, by_id):
        """놓은 뒤: 원래 자리에 같은 종류가 남아 있는지 (True 비었음 / False 남아 있음 / None 확인 못 함)"""
        import multi_view as MV
        label, x, y = row[1], row[3], row[4]
        if abs(s1 - 90.0) <= 0.5:
            dets = [(k, r[3], r[4]) for r in self.observe() for k in ([r[1]] + list(((r[5] or {}).get("votes") or {}).keys()))]
        else:
            look_poly = MV.footprint(self.c["H"], self.c["cam"], MV.LOOK_S1)
            sc = MV.Scanner(self.c, True, self.stop, lambda text, **kw: self.report(text), sweep_ok=self.sweep_ok)
            try:
                sc.goto(s1, self._known(by_id), [look_poly])
                v = sc.capture(s1)
                sc.goto(MV.LOOK_S1, self._known(by_id), [look_poly])
            except (MV.ScanStop, MV.ScanAbort) as e:
                self.report(u"결과 확인용 회전 못 함: %s" % e)
                return None
            dets = [(k, q["x"], q["y"]) for q in v["dets"] for k in ([q["name"]] + list((q.get("votes") or {}).keys()))]
        return not [1 for n, qx, qy in dets if RC.base_name(n) == RC.base_name(label)
                    and np.hypot(qx - x, qy - y) <= DONE_MM]

    # ---------------------------------------------------------------- 물체 하나 (관측 -> 점검 -> 집기 -> 확인 -> 놓기)
    def grasp(self, o, box, by_id, done):
        """반환 (집은 위치 x, y). 물체 단위 실패는 ExecAbort, 안전 문제는 SafetyAbort"""
        arm = self.c["arm"]
        place_xy = None if box in (None, "none") else tuple(self.c["boxes"][box])
        for attempt in range(1 + self.max_retry):
            self.check_stop()
            self.ensure_look()
            row, rows, s1 = self.relocate(o, by_id)
            if any(np.hypot(row[3] - dx, row[4] - dy) <= DONE_MM for dx, dy in done):
                raise ExecAbort(u"%s (%.0f, %.0f) 는 이번 작업에서 이미 처리한 위치 -> 중복 작업 방지" % (row[1], row[3], row[4]))
            k, err = plan_motion(arm, row, rows, place_xy)
            if k is None:
                raise ExecAbort(err)
            pe = self.read_pose()
            start = pe[1] if pe else arm.LOOK
            self.report(u"사전 점검 (IK · 서보 범위 · 경로)", state=u"점검", detail=k["text"], attempt=attempt + 1)
            sim = ArmProxy(arm, False, start=start)
            ok = seq_pick(sim, k) and (seq_place(sim, k) if place_xy else (sim.move_pose(arm.LOOK) or True))
            if not ok:
                raise ExecAbort(u"사전 점검: 경로 중 갈 수 없는 지점 (IK · 작업 영역 거부)")
            ok, why = check_prims(start, sim.prims)
            if not ok:
                raise ExecAbort(u"사전 점검 실패: " + why)
            if not self.motion:
                self.report(u"Dry-run: 사전 점검 통과 (모터 명령 %d개 계산, 보내지 않음)" % len(sim.prims),
                            state=u"dry 통과", prims=len(sim.prims))
                return (row[3], row[4])
            self.check_stop()
            real = ArmProxy(arm, True, stop=self.stop, start=start)
            self.report(u"집기 %s (%d/%d)" % (row[1], attempt + 1, 1 + self.max_retry), state=u"집기")
            if not seq_pick(real, k):
                real.move_pose(arm.LOOK)
                raise SafetyAbort(u"집기 중 이동 거부 (IK) -> LOOK 복귀")
            held, txt = check_hold(arm, k)
            self.report(u"파지 확인: " + txt, hold=txt)
            if held is None:                                       # 읽기 실패를 성공으로 보지 않는다
                raise SafetyAbort(u"파지 확인 불가 (%s) -> 멈춤. 물체를 들고 있을 수 있음: 손으로 받친 뒤 그리퍼 열기" % txt)
            if not held:
                self.report(u"빈손 -> 그리퍼 열고 LOOK, 다시 관측", state=u"재시도")
                real.gripper(int(k["p"]["grip_open"]))
                real.move_pose(arm.LOOK)
                time.sleep(0.6)
                o = dict(o, x=row[3], y=row[4])
                continue
            if place_xy is None:                                   # hold: 쥔 채 LOOK
                real.move_pose(arm.LOOK)
                self.ensure_look()
                self.report(u"들고 정지 (LOOK)", state=u"들고 정지")
                return (row[3], row[4])
            self.report(u"놓기 -> %s" % box, state=u"놓기")
            if not seq_place(real, k):
                real.move_pose(arm.LOOK)
                raise SafetyAbort(u"놓기 실패 (박스 쪽 IK 거부) -> 물체를 든 채일 수 있음")
            self.ensure_look()
            time.sleep(0.6)
            gone = self.verify_gone(row, s1, by_id)
            if gone is None:
                self.report(u"%s -> %s 놓음 (원래 자리 확인 못 함)" % (row[1], box), state=u"완료(확인 못 함)")
                return (row[3], row[4])
            if gone:
                self.report(u"%s -> %s 완료" % (row[1], box), state=u"완료")
                return (row[3], row[4])
            self.report(u"원래 자리에 %s 가 그대로 -> 다시 시도" % row[1], state=u"재시도")
            o = dict(o, x=row[3], y=row[4])
        raise ExecAbort(u"%s 파지 %d회 실패" % (o["name"], 1 + self.max_retry))

    def _object(self, o, box, by_id, done):
        """한 물체 처리. 반환 결과 문자열 (ok / 실패 이유). 안전 문제 · 정지는 예외로 올린다"""
        import vla_bridge as VB
        if o.get("graspable") is False:
            why = u"; ".join(o.get("block") or [u"파지 불가"])
            self.report(u"건너뜀: %s" % why, state=u"차단", detail=why)
            return u"차단: " + why
        if VB.unknown_subtype(o["name"]):
            self.report(u"건너뜀: 불량 세부 종류 불명 (파지값 없음)", state=u"차단")
            return u"차단: 불량 세부 종류 불명"
        try:
            xy = self.grasp(o, box, by_id, done)
            done.append(xy)
            return u"ok"
        except SafetyAbort:
            raise
        except ExecAbort as e:
            self.report(u"실패: %s -> 다음 단계" % e, state=u"실패", detail=str(e))
            return u"실패: %s" % e

    # ---------------------------------------------------------------- L3 / L4 / L5 : 검증된 계획의 단계
    def run_steps(self, steps, objects):
        """steps: validator 를 통과한 계획. objects: 계획에 쓴 장면 (id -> 이름, x, y, rep_s1, graspable, block)"""
        by_id = {o["id"]: o for o in objects}
        return self._run(lambda: self._steps(steps, by_id))

    def _steps(self, steps, by_id):
        done, results = [], []
        for st in steps:
            o = by_id[st["object_id"]]
            box = "none" if st.get("action", "place") == "hold" else st["box"]
            self.new_task(target=o["name"], box=box, plan_xy=[o["x"], o["y"]])
            results.append(self._object(o, box, by_id, done))
        self.state["results"] = results
        n = results.count(u"ok")
        return u"계획 %d단계 중 %d개 %s" % (len(steps), n, u"완료" if self.motion else u"모의 통과")

    # ---------------------------------------------------------------- L2 : 고정 분류
    def run_l2(self, max_items=L2_MAX_ITEMS, scene=None):
        """scene: 다중 관측 통합 목록 (없으면 LOOK 두 번 관측으로 만든다). 비타500 · 종이컵 -> 오른쪽, 나머지 정상 -> 왼쪽"""
        return self._run(lambda: self._l2(max_items, scene))

    def _l2(self, max_items, scene=None):
        if scene is None:
            self.ensure_look()
            scene = []
            for r in self.observe():                                # LOOK 두 번 관측
                info = r[5] or {}
                st = info.get("stable", True)
                scene.append(dict(id=len(scene), name=r[1], x=float(r[3]), y=float(r[4]), h=float(r[2]["h"]),
                                  conf=float((info.get("mean_conf") or {}).get(RC.base_name(r[1]), r[0].conf)),
                                  votes=info.get("votes"), rep_s1=90.0, graspable=st,
                                  block=[] if st else [u"위치 불안정 (재검출 위치 차이 %.0f mm)" % info.get("spread", 0)]))
        by_id = {o["id"]: o for o in scene}
        done, results = [], []
        for o in sorted(scene, key=lambda o: -float(o.get("conf") or 0)):
            box = l2_box(o["name"]) if not o["name"].startswith("ambiguous:") else None
            if box is None:
                self.new_task(target=o["name"], box="-", plan_xy=[round(o["x"]), round(o["y"])], state=u"대상 아님",
                              detail=u"불량품 · 모호 (L2 고정 규칙 대상 아님)")
                continue
            if len([r for r in results if r == u"ok"]) >= max_items:
                break
            self.check_stop()
            self.new_task(target=o["name"], box=box, plan_xy=[round(o["x"]), round(o["y"])])
            results.append(self._object(o, box, by_id, done))
        self.state["results"] = results
        return u"L2 %d개 중 %d개 %s" % (len(results), results.count(u"ok"), u"옮김" if self.motion else u"모의 통과")

    # ---------------------------------------------------------------- 공통
    def _run(self, body):
        try:
            msg = body()
            res = self.state.get("results") or []
            self.state.update(result="ok" if all(r == u"ok" for r in res) else "partial",
                              reason=None if all(r == u"ok" for r in res) else u"; ".join(r for r in res if r != u"ok"))
            self.report(msg)
        except StopRequested:
            self.state.update(result="stopped", reason=u"사용자 정지 (지금 자세에서 멈춤)")
            self.report(u"정지됨", **({"state": u"정지"} if self.state["tasks"] else {}))
        except ExecAbort as e:
            self.state.update(result="aborted", reason=str(e))
            self.report(u"안전 중단: %s" % e, **({"state": u"중단"} if self.state["tasks"] else {}))
        return self.state


# ================================================================ 터미널 (L2)
def main():
    ap = argparse.ArgumentParser(description="L2 고정 분류 (공통 실행기). 기본은 모의 실행")
    ap.add_argument("--l2", action="store_true", required=True)
    ap.add_argument("--go", action="store_true", help="실제 구동 (팔이 LOOK 에 있어야 함, 도중 확인 질문 없음)")
    ap.add_argument("--conf", type=float, default=0.5)
    ap.add_argument("--no-roi", action="store_true")
    ap.add_argument("--max", type=int, default=L2_MAX_ITEMS)
    a0 = ap.parse_args()
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    import dofbot_arm as arm
    import vision as Vi
    RC.setup_roi(a0.no_roi, arm.LOOK)
    a = RC.hm_args(False, True, a0.conf)
    det, classes = HM.make_det(a)
    cap = Vi.open_camera(0)
    try:
        ctx = dict(arm=arm, cap=cap, det=det, classes=classes, H=HM.load_h("H.npy"), cam=HM.look_cam(arm), a=a,
                   boxes={"left": tuple(HM.BOX_LEFT), "right": tuple(HM.BOX_RIGHT)})
        st = Executor(ctx, a0.go, level="L2").run_l2(a0.max)
        print(u"결과: %s %s" % (st["result"], st["reason"] or ""))
    except KeyboardInterrupt:
        print(u"\n[중단] Ctrl+C. 물체를 들고 있으면 손으로 받친 뒤: python3 -c \"import dofbot_arm as a; a.gripper(a.GRIP_OPEN)\"")
    finally:
        cap.release()
        det.close()


if __name__ == "__main__":
    main()
