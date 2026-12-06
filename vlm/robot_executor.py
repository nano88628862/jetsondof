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


# ================================================================ 실행기
class Executor(object):
    """ctx: arm(모듈), cap, det, classes, H, cam, a(hm_args), boxes{이름: (x, y)}
    motion: True 면 실제 구동. report(state) 는 진행 상태가 바뀔 때마다 불린다 (웹 표시)"""

    def __init__(self, ctx, motion, stop=None, report=None, level="-", rot_trial=False, sweep_ok=False):
        self.c = ctx
        self.motion = bool(motion)
        self.rot_trial = bool(rot_trial)          # 웹 '회전 좌표 파지 시험' (검증 통과 자세 · 클래스 · 단일 물체만)
        self.sweep_ok = bool(sweep_ok)            # 웹 '회전 경로 확인' (베이스 회전 사각지대)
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
                raise ExecAbort(u"서보 자세 읽기 실패 -> 실제 구동 차단")
            return None
        return pe

    def ensure_look(self):
        pe = self.read_pose()
        if pe is not None and pe[0] > LOOK_TOL:
            raise ExecAbort(u"팔이 LOOK %s 이 아님 (현재 %s, %.0f도 차이)" % (self.c["arm"].LOOK, pe[1], pe[0]))
        return pe

    def observe(self):
        c = self.c
        return RC.observe_roi(c["arm"], c["cap"], c["det"], c["classes"], c["H"], c["cam"], self.a_obs) or []

    def edge(self, d):
        x1, y1, x2, y2 = d.box[:4]
        w, h = self.frame_wh
        return x1 <= EDGE_PX or y1 <= EDGE_PX or x2 >= w - 1 - EDGE_PX or y2 >= h - 1 - EDGE_PX

    def locate(self, name, hint, rows1, rows2):
        """최신 좌표 재검출: 같은 종류 · hint 에 가장 가까운 것. 불확실하면 ExecAbort"""
        base = RC.base_name(name)
        c1 = sorted([(float(np.hypot(r[3] - hint[0], r[4] - hint[1])), i) for i, r in enumerate(rows1)
                     if RC.base_name(r[1]) == base])
        if not c1 or c1[0][0] > RC.REMATCH_MM:
            raise ExecAbort(u"%s 를 (%.0f, %.0f) 근처 %.0f mm 안에서 찾지 못함" % (name, hint[0], hint[1], RC.REMATCH_MM))
        if len(c1) > 1 and c1[1][0] - c1[0][0] < AMBIG_MM:
            raise ExecAbort(u"같은 종류 후보 두 개가 비슷한 거리 (%.0f / %.0f mm) -> 대상 불확실" % (c1[0][0], c1[1][0]))
        r1 = rows1[c1[0][1]]
        if self.edge(r1[0]):
            raise ExecAbort(u"%s 가 화면 가장자리에 걸림 -> 위치 불확실" % r1[1])
        c2 = sorted([(float(np.hypot(r[3] - r1[3], r[4] - r1[4])), i) for i, r in enumerate(rows2)
                     if RC.base_name(r[1]) == base])
        if not c2 or c2[0][0] > STABLE_MM:
            raise ExecAbort(u"%s 위치가 두 관측에서 %s -> 불확실" % (
                r1[1], (u"%.0f mm 차이" % c2[0][0]) if c2 else u"두 번째 관측에 없음"))
        return rows2[c2[0][1]]

    # ---------------------------------------------------------------- 물체 하나
    def pick_place(self, row, rows, box_name, verify=None):
        """verify(label, x, y) -> True(옮겨짐) 를 주면 결과 확인을 LOOK 재관측 대신 그 함수로 (회전 관측 대상)"""
        arm = self.c["arm"]
        d, label, p, x, y, info = row
        place = None if box_name in (None, "none") else tuple(self.c["boxes"][box_name])
        pl = HM.plan_pick(arm, x, y, p)
        if pl is None:
            raise ExecAbort(u"집는 자세 IK 없음 (%.0f, %.0f)" % (x, y))
        tx, ty, tz, text = pl
        self.check_stop()
        others =[r for r in rows if np.hypot(r[3] - x, r[4] - y) > DONE_MM]     # 대상 자신 (다른 관측 포함) 제외
        clear_h = max([r[2]["h"] for r in others] or [0.0])
        pe = self.read_pose()
        start = pe[1] if pe else arm.LOOK
        self.report(u"사전 점검 (IK · 서보 범위 · 경로)", state=u"점검", detail=text)
        sim = ArmProxy(arm, False, start=start)
        if not HM.do_pick_place(sim, tx, ty, tz, p, place, clear_h):
            raise ExecAbort(u"사전 점검: 경로 중 갈 수 없는 지점 (IK · 작업 영역 거부)")
        ok, why = check_prims(start, sim.prims)
        if not ok:
            raise ExecAbort(u"사전 점검 실패: " + why)
        n_moves = sum(1 for k, _ in sim.prims if k == "move")
        if not self.motion:
            self.report(u"Dry-run: 사전 점검 통과 (모터 명령 %d개 계산, 보내지 않음)" % len(sim.prims),
                        state=u"dry 통과", prims=len(sim.prims))
            return True
        self.check_stop()
        phase = {"closed": False, "n": 0}

        def on_prim(kind, val, px):
            phase["n"] += 1
            if kind == "grip":
                if not phase["closed"] and val >= p["grip_close"] - 1:
                    phase["closed"] = True
                    self.report(u"쥐기 (그리퍼 %g)" % val, state=u"쥐기")
                elif phase["closed"]:
                    self.report(u"놓기 (그리퍼 %g)" % val, state=u"놓기")
                else:
                    self.report(u"그리퍼 열기 (%g)" % val, state=u"접근")
            else:
                st = (u"LOOK 복귀" if px._is_look(val) else (u"이동 (쥔 채)" if phase["closed"] else u"접근"))
                self.report(u"%s  %d/%d" % (st, phase["n"], len(sim.prims)), state=st)

        real = ArmProxy(arm, True, stop=self.stop, on_prim=on_prim, start=start)
        if not HM.do_pick_place(real, tx, ty, tz, p, place, clear_h):
            raise ExecAbort(u"실행 중 이동 거부 (IK) -> LOOK 복귀")
        pe = self.read_pose()                                    # 실제 구동: 읽기 실패면 ExecAbort
        if pe[0] > LOOK_TOL:
            raise ExecAbort(u"실행 뒤 LOOK 복귀 확인 실패 (%s, %.0f도)" % (pe[1], pe[0]))
        if place is None:
            self.report(u"들고 정지 (LOOK)", state=u"들고 정지")
            return True
        self.report(u"결과 확인 (재관측)")
        if verify is not None:
            if not verify(label, x, y):
                raise ExecAbort(u"%s 가 원래 자리에 그대로 있음 (회전 관측 확인) -> 집기 실패 추정" % label)
        else:
            after = self.observe()
            left = [r for r in after if RC.base_name(r[1]) == RC.base_name(label)
                    and np.hypot(r[3] - x, r[4] - y) <= DONE_MM]
            if left:
                raise ExecAbort(u"%s 가 원래 자리에 그대로 있음 -> 집기 실패 추정" % label)
        self.report(u"%s -> %s 완료" % (label, box_name), state=u"완료")
        return True

    # ---------------------------------------------------------------- 회전 관측 대상 (시험 모드)
    def rot_allowed(self, o, steps, st):
        """회전 관측 좌표 대상을 집어도 되는지 -> (허용, 이유). 모든 조건을 만족해야 허용:
        차단 사유가 '회전 관측 좌표' 하나뿐 (잘림 · 모호 · 불안정 없음) / 웹 '회전 좌표 파지 시험' 켬 /
        rot_grasp_validation.json 에 그 자세 · 클래스가 통과로 기록됨 / 단일 물체 place / (실제 구동이면) 회전 경로 확인"""
        import multi_view as MV
        block = o.get("block") or []
        if not block or not all(u"회전 관측 좌표" in b for b in block):
            return False, u""
        if not self.rot_trial:
            return False, u"웹 '회전 좌표 파지 시험' 꺼짐"
        if o.get("rep_s1") is None:
            return False, u"관측 자세 정보 없음"
        ok, txt = MV.rot_view_status(o["rep_s1"], RC.base_name(o["name"]))
        if not ok:
            return False, txt
        if len(steps) > MV.ROT_TRIAL_MAX_STEPS:
            return False, u"시험 모드는 물체 하나만 (계획 %d단계)" % len(steps)
        if st.get("action", "place") != "place":
            return False, u"시험 모드는 place 만 (hold 안 됨)"
        if self.motion and not self.sweep_ok:
            return False, u"'회전 경로 확인' 필요"
        return True, txt

    def locate_rot(self, o, label, v1, v2):
        """회전 자세 두 번 관측 (각 2 프레임) 에서 대상 확정. LOOK 의 locate 와 같은 기준 (못 찾음 · 모호 · 잘림 · 불안정 -> 중단)"""
        import multi_view as MV

        def cands(v, x0, y0):
            c = [(float(np.hypot(d["x"] - x0, d["y"] - y0)), i) for i, d in enumerate(v["dets"]) if d["base"] == label]
            return sorted(c)
        c1 = cands(v1, o["x"], o["y"])
        if not c1 or c1[0][0] > RC.REMATCH_MM:
            raise ExecAbort(u"%s 를 %s 에서 (%.0f, %.0f) 근처 %.0f mm 안에 못 찾음" % (label, v1["name"], o["x"], o["y"], RC.REMATCH_MM))
        if len(c1) > 1 and c1[1][0] - c1[0][0] < AMBIG_MM:
            raise ExecAbort(u"같은 종류 후보 두 개가 비슷한 거리 -> 대상 불확실 (%s)" % v1["name"])
        d1 = v1["dets"][c1[0][1]]
        if d1["edge"]:
            raise ExecAbort(u"%s 가 %s 화면 가장자리에 걸림 -> 위치 불확실" % (label, v1["name"]))
        if not d1["stable"]:
            raise ExecAbort(u"%s 첫 관측 두 프레임 위치 불안정" % label)
        if any(e["base"] != label and MV._iou(e["box"], d1["box"]) >= MV.DUP_IOU for e in v1["dets"]):
            raise ExecAbort(u"%s 와 같은 상자에 다른 클래스 검출 -> 클래스 모호" % label)
        c2 = cands(v2, d1["x"], d1["y"])
        if not c2 or c2[0][0] > STABLE_MM:
            raise ExecAbort(u"%s 위치가 두 번째 관측에서 %s -> 불확실" % (
                label, (u"%.0f mm 차이" % c2[0][0]) if c2 else u"안 보임"))
        d2 = v2["dets"][c2[0][1]]
        if d2["edge"] or not d2["stable"]:
            raise ExecAbort(u"%s 두 번째 관측에서 잘림 / 불안정" % label)
        return d2

    def _rot_step(self, o, box, by_id):
        """회전 관측 대상: 그 회전 자세로 가서 2 회 재검출 -> 최신 로봇 좌표 -> LOOK 복귀 -> 기존 사전 점검 · 파지 (pick_place)
        -> 그 회전 자세에서 원래 자리가 비었는지 확인 -> LOOK.  반환 집은 위치 (x, y)"""
        import multi_view as MV
        s1 = float(o["rep_s1"])
        vname = MV.view_name(s1)
        label = RC.base_name(o["name"])
        p = HM.params_for(label, self.c["a"])
        self.ensure_look()
        rows0 = self.observe()                                 # LOOK 에서 보이는 다른 물체 (이동 높이 · 경로용)
        known = [dict(x=q["x"], y=q["y"], h=q.get("h") or 0.0, name=q["name"]) for q in by_id.values()
                 if q is not o and "x" in q]
        known += [dict(x=r[3], y=r[4], h=r[2]["h"], name=r[1]) for r in rows0]
        if not self.motion:
            self.report(u"Dry-run: %s 회전 재검출은 실제 구동에서만. 통합 좌표로 사전 점검" % vname, state=u"점검")
            row = (None, label, p, float(o["x"]), float(o["y"]), {})
            self.pick_place(row, rows0, box)
            return (row[3], row[4])
        look_poly = MV.footprint(self.c["H"], self.c["cam"], MV.LOOK_S1)
        side_poly = MV.footprint(self.c["H"], self.c["cam"], s1)
        sc = MV.Scanner(self.c, True, self.stop, lambda text, **kw: self.report(text), sweep_ok=self.sweep_ok)
        try:
            self.report(u"%s 로 회전 (최신 좌표 재검출)" % vname, state=u"회전")
            sc.goto(s1, known, [look_poly])
            self.check_stop()
            v1 = sc.capture(s1)
            v2 = sc.capture(s1)
            d = self.locate_rot(o, label, v1, v2)
            self.report(u"%s 재검출 (%.0f, %.0f) -> LOOK 복귀" % (vname, d["x"], d["y"]), state=u"재검출 OK",
                        xy=[round(d["x"]), round(d["y"])], label=label)
            sc.goto(MV.LOOK_S1, known, [look_poly, side_poly])
        except MV.ScanStop:
            raise StopRequested()                              # 지금 자세에서 멈춤 (강제 LOOK 복귀 안 함)
        except MV.ScanAbort as e:
            raise ExecAbort(u"회전 재검출 중단: %s" % e)
        self.ensure_look()
        rows_v = [(None, q["name"], {"h": q["h"]}, q["x"], q["y"], {}) for q in v2["dets"]]
        row = (None, label, p, float(d["x"]), float(d["y"]), {})

        def verify(lbl, x, y):
            try:
                sc.goto(s1, known, [look_poly])
                v = sc.capture(s1)
                sc.goto(MV.LOOK_S1, known, [look_poly, side_poly])
            except (MV.ScanStop, MV.ScanAbort) as e:
                raise ExecAbort(u"결과 확인용 회전 실패: %s" % e)
            return not [q for q in v["dets"] if q["base"] == RC.base_name(lbl) and np.hypot(q["x"] - x, q["y"] - y) <= DONE_MM]
        self.pick_place(row, rows0 + rows_v, box, verify=verify)
        return (row[3], row[4])

    # ---------------------------------------------------------------- L3 / L4 : 검증된 계획의 단계
    def run_steps(self, steps, objects):
        """steps: validator 를 통과한 계획의 steps. objects: 계획에 쓴 장면 (id -> 이름, x, y)"""
        by_id = {o["id"]: o for o in objects}
        return self._run(lambda: self._steps(steps, by_id))

    def _steps(self, steps, by_id):
        done = []                                              # 이번 작업에서 이미 처리한 위치 (중복 작업 방지)
        for st in steps:
            o = by_id[st["object_id"]]
            box = "none" if st.get("action", "place") == "hold" else st["box"]
            self.new_task(target=o["name"], box=box, plan_xy=[o["x"], o["y"]])
            if o.get("graspable") is False:                    # 다중 관측 장면: 회전 좌표 · 잘림 · 모호 -> 파지 금지
                ok_rot, why_rot = self.rot_allowed(o, steps, st)
                if not ok_rot:
                    raise ExecAbort(u"파지 차단 (%s): %s%s" % (o["name"], "; ".join(o.get("block") or [u"파지 불가"]),
                                                          (u" | " + why_rot) if why_rot else u""))
                self.check_stop()
                xy = self._rot_step(o, box, by_id)
                done.append(xy)
                continue
            self.check_stop()
            self.ensure_look()
            self.report(u"최신 좌표 재검출 (%s)" % o["name"], state=u"재검출")
            rows1, rows2 = self.observe(), self.observe()
            self.check_stop()                                  # 정지 요청이 안전 중단 판정보다 먼저
            row = self.locate(o["name"], (o["x"], o["y"]), rows1, rows2)
            if any(np.hypot(row[3] - dx, row[4] - dy) <= DONE_MM for dx, dy in done):
                raise ExecAbort(u"%s (%.0f, %.0f) 는 이번 작업에서 이미 처리한 위치 -> 중복 작업 방지" % (row[1], row[3], row[4]))
            self.report(state=u"재검출 OK", xy=[round(row[3]), round(row[4])], label=row[1])
            self.pick_place(row, rows2, box)
            done.append((row[3], row[4]))
        return u"계획 %d단계 %s" % (len(steps), u"완료" if self.motion else u"모의 통과")

    # ---------------------------------------------------------------- L2 : 고정 분류
    def run_l2(self, max_items=L2_MAX_ITEMS, scene=None):
        """scene: 다중 관측 통합 목록 (multi_view.fuse). 주면 파지 불가 물체는 '차단' 으로 표시하고 건너뛴다
        (LOOK 에서 잘린 물체도 중단 대신 건너뜀). 없으면 기존 LOOK 동작 그대로"""
        return self._run(lambda: self._l2(max_items, scene))

    def _l2(self, max_items, scene=None):
        done, moved = [], 0                                     # done: 모의에서 이미 처리한 위치 (물체가 그대로이므로)
        blocked = []
        if scene is not None:
            for o in scene:
                why = list(o.get("block") or [])
                if not why and l2_box(o["name"]) is None:
                    why = [u"L2 대상 아님 (불량품 · 모호)"]
                if why:
                    blocked.append((o["x"], o["y"]))
                    self.new_task(target=o["name"], box=l2_box(o["name"]) if not o.get("ambiguous") else "-",
                                  plan_xy=[round(o["x"]), round(o["y"])], state=u"차단", detail="; ".join(why))
        while moved < max_items:
            self.check_stop()
            self.ensure_look()
            self.report(u"관측 (L2 대상 찾기)")
            rows1 = self.observe()
            cands, skipped = [], []
            for r in rows1:
                if any(np.hypot(r[3] - dx, r[4] - dy) <= DONE_MM for dx, dy in done):
                    continue
                if scene is not None and (self.edge(r[0]) or
                                          any(np.hypot(r[3] - bx, r[4] - by) <= DONE_MM for bx, by in blocked)):
                    continue                                   # 다중 관측 모드: 차단 · 잘린 물체는 건너뜀
                (cands if l2_box(r[1]) else skipped).append(r)
            if skipped and not moved:
                print(u"  [L2] 대상 아님 (불량품): %s" % ", ".join("%s (%.0f, %.0f)" % (r[1], r[3], r[4]) for r in skipped))
            if not cands:
                break
            r = cands[0]                                       # observe 순서 = conf 높은 순
            box = l2_box(r[1])
            self.new_task(target=r[1], box=box, plan_xy=[round(r[3]), round(r[4])])
            self.report(u"최신 좌표 재검출 (%s)" % r[1], state=u"재검출")
            rows2 = self.observe()
            self.check_stop()                                  # 정지 요청이 안전 중단 판정보다 먼저
            row = self.locate(r[1], (r[3], r[4]), rows1, rows2)
            self.report(state=u"재검출 OK", xy=[round(row[3]), round(row[4])], label=row[1])
            self.pick_place(row, rows1, box)
            done.append((row[3], row[4]))
            moved += 1
        return u"L2 %d개 %s%s" % (moved, u"옮김" if self.motion else u"모의 통과",
                                 u" (상한 %d 도달)" % max_items if moved >= max_items else u", 남은 대상 없음")

    # ---------------------------------------------------------------- 공통
    def _run(self, body):
        try:
            msg = body()
            self.state.update(result="ok", reason=None)
            self.report(msg)
        except StopRequested:
            self.state.update(result="stopped", reason=u"사용자 정지 (LOOK 복귀까지만 허용)")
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
