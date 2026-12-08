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
import io
import json
import os
import sys
import threading
import time

import numpy as np

import dofbot_kin as K
import homography_move as HM
import collision_guard as CG
import reach_ext as RXT
import vita_fix as VF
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


class TimeLimit(StopRequested):
    """명령 시간 제한: 다음 물체 · 다음 동작을 시작하지 않고 멈춘다 (쥔 물체를 강제로 놓거나 강제 복귀하지 않음)"""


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

    def __init__(self, arm, motion, stop=None, on_prim=None, start=None, expect=None, workspace=None):
        self._real, self.motion, self.stop, self.on_prim = arm, motion, stop, on_prim
        self.expect = None if expect is None else list(expect)   # 사전 점검한 순서: 실제 명령이 벗어나면 보내기 전에 중단
        self.LOOK = list(arm.LOOK)
        self.WORKSPACE, self.MARGIN = (workspace or arm.WORKSPACE), arm.MARGIN   # workspace: 확장 대체 경로 (reach_ext) 에서만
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
        self._expect_next("move", s)
        self.prims.append(("move", s))
        if self.on_prim:
            self.on_prim("move", s, self)
        if self.motion:
            try:
                self._real.move_pose(s, t_ms)
            except Exception as e:                       # 안전 계층 (_send) 거부 · 통신 오류: 더 보내지 않고 안전 중단
                raise SafetyAbort(u"모터 명령 실패 (%s: %s) -> 현재 자세에서 정지" % (type(e).__name__, e))
        self.cur = s

    def gripper(self, angle):
        if self.stop is not None and self.stop.is_set():
            raise StopRequested()
        self._expect_next("grip", float(angle))
        self.prims.append(("grip", float(angle)))
        if self.on_prim:
            self.on_prim("grip", float(angle), self)
        if self.motion:
            try:
                self._real.gripper(angle)
            except Exception as e:
                raise SafetyAbort(u"그리퍼 명령 실패 (%s: %s) -> 현재 자세에서 정지" % (type(e).__name__, e))

    def _expect_next(self, kind, v):
        if self.expect is None:
            return
        i = len(self.prims)
        if i >= len(self.expect):
            raise SafetyAbort(u"계획에 없는 모터 명령 (%s %s) -> 보내지 않고 중단" % (kind, v))
        k2, v2 = self.expect[i]
        same = k2 == kind and (abs(float(v2) - float(v)) < 0.01 if kind == "grip"
                               else max(abs(float(p) - float(q)) for p, q in zip(v2, v)) < 0.01)
        if not same:
            raise SafetyAbort(u"사전 점검한 순서와 다른 모터 명령 (%d번: 계획 %s %s / 실제 %s %s) -> 보내지 않고 중단"
                              % (i, k2, v2, kind, v))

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
    for t in np.linspace(0.0, 1.0, max(SEG_STEPS, CG.seg_steps(a, b))):
        P = V._arm_points(K.servo_to_q(list(a + t * (b - a))))
        if np.any(P[:, 2] < z_min):
            return False, "작업대 높이 (팔 최저 %.0f mm < %.0f)" % (float(P[:, 2].min()), z_min)
        if np.any((P[:, 2] < K.H - 5.0) & (np.hypot(P[:, 0], P[:, 1]) < V.BASE_R)):
            return False, "베이스 기둥 침범"
    return True, ""


def check_prims(start, prims, offset=0):
    """do_pick_place 서보 순서 검사. 이동 순서: [시작, 이동높이, 들기높이, 쥐기, 들기높이, ...]
    쥐기 자세로 내려가고 올라오는 두 구간만 작업대 하한을 TIP_Z_MIN - 여유로 (같은 x, y 수직 이동)
    offset: 앞에 넣은 충돌 회피 경유점 수 (collision_guard via_pick). 쥐기 구간 위치가 그만큼 뒤로 밀린다"""
    moves = [list(start)[:5]] + [s for k, s in prims if k == "move"]
    for i, s in enumerate(moves[1:], 1):
        ok, why = pose_in_limits(s)
        if not ok:
            return False, "%d번 자세: %s" % (i, why)
    low = HM.TIP_Z_MIN - GRASP_Z_SLACK
    for i in range(len(moves) - 1):
        zmin = low if i in (2 + offset, 3 + offset) else V.Z_MIN
        ok, why = segment_ok(moves[i], moves[i + 1], zmin)
        if not ok:
            return False, "%d->%d 구간: %s" % (i, i + 1, why)
    return True, ""


def path_ok(start, prims, obs, held=None, guard=True):
    """복귀 · 복구 경로 검사: 서보 범위 · 구간별 작업대 높이 · 베이스 기둥 (segment_ok) + (guard 일 때만) 장애물 충돌 (collision_guard)"""
    moves = [list(start)[:5]] + [s for kind, s in prims if kind == "move"]
    for i in range(len(moves) - 1):
        ok, why = pose_in_limits(moves[i + 1])
        if not ok:
            return False, why
        ok, why = segment_ok(moves[i], moves[i + 1], V.Z_MIN)
        if not ok:
            return False, u"%d->%d 구간: %s" % (i, i + 1, why)
    if not guard:
        return True, u""
    ok, why, _m = CG.check_collision(start, prims, obs or [], held)
    return ok, why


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
DIAG_LOG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "log", "redetect_fail.jsonl")   # 재검출 실패 진단 (I4). None = 기록 안 함 (시험)
JOB_TIME_LIMIT = 180.0                                    # 명령 하나 시간 제한 (s, 대회 규칙)
OBJECT_BUDGET_S = 45.0                                    # 물체 하나 예상 소요 (가정값: 재검출 · 점검 · 집기 · 놓기 · 확인).
                                                          #   남은 시간이 이보다 적으면 새 물체를 시작하지 않는다 (실측 필요)
# 경로 방식: legacy = 운영본에서 실제 구동으로 검증된 기존 경로 하나 (IK · 서보 범위 · 작업대 높이 · 베이스 기둥 · 이동 높이 검사 유지,
#   장애물 충돌 회피 collision_guard 를 쓰지 않음) / guard = collision_guard 후보 경로 · 장애물 차단 (연구용, 실제 구동 미검증)
#   exec_config.json "PATH_MODE" 또는 환경 변수 VLM_PATH_MODE (우선)
PATH_MODE = "legacy"
PATH_MODES = ("legacy", "guard")
# C2 이동된 물체 복구 (2026-12-08, R6 복구 시험): 파지 전 재검출에서 목표를 못 찾았을 때만, 물체당 1 회.
#   exec_config.json "RECOVER_MOVED" (true / false) 또는 환경 변수 VLM_RECOVER_MOVED=1 / 0 (우선). 없으면 꺼짐
RECOVER_MOVED = False
EXEC_CFG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "exec_config.json")


def load_exec_cfg(path=EXEC_CFG):
    """조정 가능한 판정 기준 (미실측 값) 을 exec_config.json 으로 덮어쓰기. 반환 적용한 값"""
    try:
        with open(path) as f:
            cfg = json.load(f)
    except (IOError, OSError, ValueError):
        return {}
    used = {}
    for k in ("JOB_TIME_LIMIT", "OBJECT_BUDGET_S", "MAX_RETRY"):
        if k in cfg:
            globals()[k] = used[k] = (int(cfg[k]) if k == "MAX_RETRY" else float(cfg[k]))
    rm = os.environ.get("VLM_RECOVER_MOVED")
    if rm in ("0", "1") or "RECOVER_MOVED" in cfg:
        globals()["RECOVER_MOVED"] = used["RECOVER_MOVED"] = (rm == "1") if rm in ("0", "1") else bool(cfg["RECOVER_MOVED"])
    mode = os.environ.get("VLM_PATH_MODE") or cfg.get("PATH_MODE")
    if mode is not None:
        if mode not in PATH_MODES:                                 # 오타 -> 조용히 guard/legacy 를 고르지 않고 멈춘다
            raise ValueError(u"PATH_MODE 값 오류: %r (legacy 또는 guard)" % (mode,))
        globals()["PATH_MODE"] = used["PATH_MODE"] = mode
    return used


EXEC_CFG_USED = load_exec_cfg()                           # Executor 기본 인자보다 먼저 (클래스 정의 전)


class PathBlocked(ExecAbort):
    """충돌 회피: 안전한 경로 후보 없음 (모터 명령 없이 그 물체를 건너뜀)"""


class ClassHold(ExecAbort):
    """파지 전 판단 보류: 클래스 · 좌표를 다른 자세의 온전한 검출로 재확인하지 못함 (모터 명령 없이 건너뜀)"""


class SensorError(ExecAbort):
    """관측 장치 오류 (카메라 프레임 · 검출기 실패). '물체가 없음' 이나 '작업 실패' 와 구분해 보고한다"""


class SafetyAbort(ExecAbort):
    """더 진행하면 안 되는 상태 (자세 읽기 실패 · LOOK 확인 실패 · 그리퍼 읽기 실패 · 놓기 실패 · 동작 중 IK 거부)"""


class NotFound(ExecAbort):
    """파지 전 재검출: 목표를 계획 좌표 40 mm 안에서 못 찾음 (모호 · 불안정 · 안전 · 시간 · 센서 오류와 구분, C2 복구 판별용).
    hold=True 는 회전 시점 재검출 (기존 처리 '보류'), False 는 LOOK (기존 처리 '실패'). 결과 문자열은 기존과 같다"""
    def __init__(self, msg, hold=False):
        ExecAbort.__init__(self, msg)
        self.hold = hold


REDETECT_SHOTS = 2      # 파지 직전 · 결과 확인 · LOOK 장면: 같은 자세에서 두 번 관측 (투표 · 위치 안정성)


def vote_observe(ctx, a_obs, shots=None):
    """LOOK 에서 연속 관측 (기본 REDETECT_SHOTS = 2 장, 회전 없음) -> multi_view.vote_groups 로 물체마다 하나.
    반환 rows (d, 최종 라벨, 파라미터, x 중앙값, y 중앙값, info{votes, mean_conf, n_shots, spread, stable, intact, edge}).
    카메라 프레임을 한 장도 못 얻으면 None (센서 실패). 물체 없음 [] 과 구분한다 (빈 결과를 원래 자리 비었음 으로 오판하지 않게)"""
    import multi_view as MV
    n = shots or REDETECT_SHOTS
    all_shots = []
    for _ in range(n):
        rows = RC.observe_roi(ctx["arm"], ctx["cap"], ctx["det"], ctx["classes"], ctx["H"], ctx["cam"], a_obs)
        if rows is None:                                       # 프레임 없음 (카메라 끊김 등) -> 이 장은 투표에서 뺀다
            continue
        shot = []
        for r in rows:
            e = int((r[5] or {}).get("edge", 0))
            sides, _est, severe = MV.edge_info(r[0].box, ctx["H"], ctx["cam"], r[1], float(r[2]["h"])) if e else ([], 0.0, False)
            shot.append(dict(box=[float(b) for b in r[0].box[:4]], label=r[1], name=r[1], base=RC.base_name(r[1]),
                             conf=float(r[0].conf), x=float(r[3]), y=float(r[4]), h=float(r[2]["h"]),
                             edge=e, edge_sides=sides, edge_severe=severe, row=r))
        all_shots.append(shot)
    if not all_shots:
        return None
    out = []
    for v in MV.vote_groups(all_shots):
        d, _lab, _p, _x, _y, info = v["row"]
        info = dict(info or {}, votes=v["votes"], mean_conf=v["mean_conf"], n_shots=v["n_shots"], shots=v["shots"],
                    spread=v["spread"], stable=v["stable"], intact=v["intact"], edge=v["edge"],
                    class_status=v.get("class_status"), class_scores=v.get("class_scores"),
                    class_reason=v.get("class_reason"), final_base=v["base"], cut=v.get("cut", 0))
        out.append((d, v["label"], HM.params_for(v["label"], ctx["a"]), v["x"], v["y"], info))
    return out


def MV_view(s1):
    import multi_view as MV
    return MV.view_name(float(s1 or 90.0))


def votes_text(info):
    v = (info or {}).get("votes") or {}
    return u" · ".join("%s %d" % kv for kv in sorted(v.items(), key=lambda kv: -kv[1]))


def plan_motion(arm, row, rows, place_xy, tcp=True):
    """row (d, label, p, x, y, info) -> (동작 계획 dict, None) 또는 (None, 이유).  place_xy: 놓을 곳 또는 None (들고 멈춤)"""
    d, label, p, x, y, info = row
    pl = HM.plan_pick(arm, x, y, p)
    if pl is None:
        return None, u"집는 자세 IK 없음 (%.0f, %.0f)" % (x, y)
    tx, ty, tz, text = pl
    import tcp_correction as TC                                   # TCP 위치 보정 (기본 꺼짐, 파지 높이 실물 검증 라벨만)
    dx, dy, dz, ctext = TC.correction(label, tx, ty, tz, obj_xy=(float(x), float(y))) if tcp else (0.0, 0.0, 0.0, u"")
    corr = None
    if dx or dy or dz:                                            # 보정한 목표로 이동 높이 · 자세 · 안전 점검을 모두 다시 계산
        corr = dict(dx=dx, dy=dy, dz=dz, nominal=[round(tx, 1), round(ty, 1), round(tz, 1)], text=ctext)
        tx, ty, tz = tx + dx, ty + dy, tz + dz
        text = u"%s | %s" % (text, ctext)
    others = [r[2]["h"] for r in rows if np.hypot(r[3] - x, r[4] - y) > DONE_MM]   # 대상 자신 제외, 잘린 물체 포함
    zt, ttext = HM.plan_travel(arm, tx, ty, tz, p, place_xy, max(others or [0.0]))
    return dict(tx=tx, ty=ty, tz=tz, zt=zt, p=p, label=label, x=float(x), y=float(y), place=place_xy,
                pref=HM.find_pitch(arm, tx, ty, tz) or 180, text=u"%s | %s" % (text, ttext), tcp_corr=corr), None


def legacy_precheck(arm, k, start, place_xy, ws=None, int_check=False):
    """legacy 실행기 사전 점검 (tools/reach_map 도 이것을 쓴다): 기록 전용 팔로 seq_pick (+ seq_place 또는 LOOK 복귀) ->
    check_prims (집기 하강 · 상승만 TIP_Z_MIN - 여유, 그 밖 V.Z_MIN). int_check 또는 TCP 보정이면 정수 서보 명령으로 한 번 더.
    ws: 확장 대체 경로의 손가락 끝 상자. 반환 (prims, None) 또는 (None, 이유)"""
    sim = ArmProxy(arm, False, start=start, workspace=ws)
    ok = seq_pick(sim, k) and (seq_place(sim, k) if place_xy else (go_look(sim, k) or True))
    if not ok:
        return None, u"사전 점검: 경로 중 갈 수 없는 지점 (IK · 작업 영역 거부)"
    prims = sim.prims
    ok, why = check_prims(start, prims)
    if not ok:
        return None, u"사전 점검 실패: " + why
    if int_check or k.get("tcp_corr"):
        ok, why = check_prims(start, [(kd, [int(round(t)) for t in v] if kd == "move" else v) for kd, v in prims])
        if not ok:
            return None, u"사전 점검 실패 (%s · 정수 서보 명령): %s" % (u"TCP 보정" if k.get("tcp_corr") else u"확장 경로", why)
    return prims, None


def seq_pick(arm, k):
    """그리퍼 열기 -> 이동 높이로 물체 위 -> 들기 높이 -> 쥐는 높이 -> 쥐기 -> 들기 -> 이동 높이 (HM.do_pick_place 앞부분)"""
    p, pref = k["p"], k["pref"]
    zl = k["tz"] + p["lift"]
    arm.gripper(int(p["grip_open"]))
    for wx, wy, wz in k.get("via_pick") or []:                 # 충돌 회피 경유점 (collision_guard, 없으면 기존과 같음)
        if not HM.move_tip(arm, wx, wy, wz, pref, HM.TRAVEL_PITCH_MIN):
            return False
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
    via = k.get("via_place")
    for wx, wy in (via if via is not None else HM.arc_points(k["tx"], k["ty"], bx, by)):
        if not HM.move_tip(arm, wx, wy, zt, pref, HM.TRAVEL_PITCH_MIN):
            return False
    if not HM.move_tip(arm, bx, by, min(zt, max(p["place_z"], HM.TIP_Z_MIN)), pref, HM.TRAVEL_PITCH_MIN):
        return False
    arm.gripper(int(p["grip_open"]))
    if not HM.move_tip(arm, bx, by, zt, pref, HM.TRAVEL_PITCH_MIN):   # 놓은 뒤 상승 실패 -> 이 경로 불가 (무시하지 않음)
        return False
    return go_look(arm, k)


def go_look(arm, k):
    """(충돌 회피 복귀 경유점 ->) LOOK. 경유점 IK 실패 -> False (검사하지 않은 LOOK 직행 금지). 성공 True"""
    for wx, wy, wz in k.get("via_return") or []:
        if not HM.move_tip(arm, wx, wy, wz, k["pref"], HM.TRAVEL_PITCH_MIN):
            return False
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

    def __init__(self, ctx, motion, stop=None, report=None, level="-", sweep_ok=False, max_retry=MAX_RETRY,
                 deadline=None, object_budget_s=OBJECT_BUDGET_S, clock=None, path_mode=None, **_old):
        self.c = ctx
        self.path_mode = path_mode or PATH_MODE            # 실행 시점 모듈 값 (시험에서 RE.PATH_MODE 로 바꿀 수 있음)
        if self.path_mode not in PATH_MODES:
            raise ValueError(u"path_mode 값 오류: %r" % (self.path_mode,))
        self.clock = clock or time.time                   # 시험에서는 가상 시계
        self.deadline = deadline                          # 절대 시각 (clock 기준). None = 제한 없음
        self.object_budget_s = float(object_budget_s)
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
                      "result": None, "reason": None, "plans": [], "returns": [], "path_mode": self.path_mode}
        self._recovered = set()                           # C2: 이동 복구를 이미 시도한 물체 id (물체당 1 회)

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
        if self.deadline is not None and self.clock() > self.deadline:
            raise TimeLimit(u"명령 시간 제한 초과 -> 다음 동작을 시작하지 않음")

    def need_time(self, what=u"다음 물체"):
        """새 물체를 시작할 시간이 남았는지 (남은 시간 < 물체 예산이면 TimeLimit, 모터 명령 전)"""
        self.check_stop()
        if self.deadline is not None:
            left = self.deadline - self.clock()
            if left < self.object_budget_s:
                raise TimeLimit(u"남은 시간 %.0f s < 물체 하나 예산 %.0f s -> %s 시작 안 함" % (left, self.object_budget_s, what))

    def safe_return(self, real, k, obs, what, held=None):
        """복구용 복귀 (빈손 재시도 · 동작 거부 뒤): 현재 자세 -> (경유점) -> LOOK 경로를 먼저 검사하고 통과할 때만 보낸다.
        통과 못 하면 SafetyAbort (현재 자세에서 정지). 쥔 물체가 있으면 held 로 함께 검사"""
        start = list(real.cur)
        tried = []
        for kk in (k, dict(k, via_return=[])):
            sim = ArmProxy(self.c["arm"], False, start=start)
            if not go_look(sim, kk):
                tried.append(u"경유점 IK 거부")
                continue
            ok, why = path_ok(start, sim.prims, obs, held, guard=self.path_mode == "guard")
            tried.append(why or u"통과")
            if ok:
                self.state["returns"].append(dict(what=what, ok=True, via=bool(kk.get("via_return")), why=u"통과"))
                real.expect = None
                for kind, v in sim.prims:
                    real.move_pose(v) if kind == "move" else real.gripper(v)
                return True
        self.state["returns"].append(dict(what=what, ok=False, why=u"; ".join(tried)))
        raise SafetyAbort(u"%s: 안전한 복귀 경로 없음 (%s) -> 현재 자세에서 정지" % (what, u"; ".join(tried)))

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
        """LOOK 두 번 관측 (vote_observe). L2 ~ L5 · 파지 직전 · 결과 확인 모두 이것.
        카메라 · 검출기 오류는 SensorError (물체 없음 · 작업 실패와 구분)"""
        try:
            rows = vote_observe(self.c, self.a_obs)
        except (StopRequested, ExecAbort):
            raise
        except Exception as e:
            raise SensorError(u"관측 실패 (%s: %s)" % (type(e).__name__, e))
        if rows is None:
            raise SensorError(u"관측 결과 없음 (카메라 프레임 · 검출기 확인)")
        return rows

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

    def locate(self, name, hint, rows, diag=True, fix=True):
        """LOOK 최신 좌표 (3 장 투표 결과). 같은 물체 = 최종 클래스가 같거나 그 클래스에 표가 있는 것 중 hint 에 가장 가까운 것.
        클래스 이중 검출은 차단하지 않는다. 위치를 정할 수 없을 때 (못 찾음 · 같은 종류 둘 · 불안정) 만 ExecAbort.
        반환 (확정 클래스 + 최신 위치 row, 닿은 변, 심한 잘림)"""
        base = RC.base_name(name)
        c1 = sorted([(float(np.hypot(r[3] - hint[0], r[4] - hint[1])), i) for i, r in enumerate(rows)
                     if RC.base_name(r[1]) == base or base in ((r[5] or {}).get("votes") or {})])
        if not c1 or c1[0][0] > RC.REMATCH_MM:
            if diag:
                self._redetect_diag(name, hint, u"LOOK", [
                    (RC.base_name(r[1]), r[1], r[3], r[4], float(r[0].conf) if r[0] is not None else None,
                     (not (r[5] or {}).get("intact", True)) or (r[0] is not None and self.edge(r[0])),
                     list(((r[5] or {}).get("votes") or {}).keys())) for r in rows])
            raise NotFound(u"%s 를 (%.0f, %.0f) 근처 %.0f mm 안에서 찾지 못함" % (name, hint[0], hint[1], RC.REMATCH_MM))
        if len(c1) > 1 and c1[1][0] - c1[0][0] < AMBIG_MM:
            raise ExecAbort(u"같은 종류 물체 두 개가 비슷한 거리 (%.0f / %.0f mm) -> 대상 불확실" % (c1[0][0], c1[1][0]))
        r = rows[c1[0][1]]
        info = r[5] or {}
        if not info.get("stable", True):
            raise ExecAbort(u"%s 위치 불안정 (재검출 위치 차이 %.0f mm)" % (r[1], info.get("spread", 0)))
        sides, severe = self.edge_note(r[0].box, r[1], r[2]["h"], u"LOOK") if not info.get("intact", True) else ([], False)
        if info.get("votes") and len(info["votes"]) > 1:
            self.report(u"참고: 클래스 투표 %s -> %s (계획 클래스 %s 사용)" % (votes_text(info), r[1], name))
        x_use, y_use = r[3], r[4]
        if fix and r[0] is not None and VF.is_target(name):        # 비타500 위쪽 잘림: 파지 목표 좌표만 보정 (매칭 · 확인은 기존 좌표)
            vf = VF.compute(name, r[0].box, self.c["H"], self.c["cam"], float(r[3]), float(r[4]), self.frame_wh)
            self.report(VF.text(vf), vita_fix=VF.text(vf))
            if vf["applied"]:
                info = dict(info, raw_xy=(float(r[3]), float(r[4])), vita_fix=vf)
                x_use, y_use = vf["x"], vf["y"]
        row = (r[0], name, HM.params_for(name, self.c["a"]), x_use, y_use, info)     # 확정 클래스 + 최신 위치 (보정 시 파지 목표)
        return row, sides, severe

    def locate_rot(self, o, label, v):
        """회전 자세 3 장 투표 관측에서 대상 확정. 클래스 이중 검출 · 잘림은 참고, 못 찾음 · 같은 종류 둘 · 불안정만 중단"""
        c1 = sorted([(float(np.hypot(d["x"] - o["x"], d["y"] - o["y"])), i) for i, d in enumerate(v["dets"])
                     if d["base"] == label or label in (d.get("votes") or {})])
        if not c1 or c1[0][0] > RC.REMATCH_MM:
            self._redetect_diag(label, (o["x"], o["y"]), v["name"], [
                (d["base"], d.get("name") or d["base"], d["x"], d["y"], d.get("conf"), bool(d.get("edge")),
                 list((d.get("votes") or {}).keys())) for d in v["dets"]])
            raise NotFound(u"%s 를 %s 에서 (%.0f, %.0f) 근처 %.0f mm 안에 못 찾음" % (label, v["name"], o["x"], o["y"], RC.REMATCH_MM))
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
        rows0 = self.observe()
        known = self._known(by_id, o) + [dict(x=r[3], y=r[4], h=r[2]["h"], name=r[1]) for r in rows0]
        look_poly = MV.footprint(self.c["H"], self.c["cam"], MV.LOOK_S1)
        side_poly = MV.footprint(self.c["H"], self.c["cam"], s1)
        ok, why = self.rotate_safe(s1, known, look_poly)   # 움직이기 전 회전 안전 검사 (실패 = 모터 명령 없음)
        if not ok:
            raise ExecAbort(why)
        sc = MV.Scanner(self.c, True, self.stop, lambda text, **kw: self.report(text), sweep_ok=self.sweep_ok)
        try:
            self.report(u"%s 로 회전 (최신 좌표 재검출)" % MV.view_name(s1), state=u"회전")
            sc.goto(s1, known, [look_poly])
            self.check_stop()
            v2 = sc.capture(s1, shots=REDETECT_SHOTS)               # 그 회전 자세에서 두 번 재검출
            try:
                d = self.locate_rot(o, label, v2)
                if d.get("class_status", "confirmed") != "confirmed" or RC.base_name(d["base"]) != label:
                    raise ExecAbort(u"%s 재확인 실패 - 클래스 %s (%s)" % (MV.view_name(s1), d.get("class_status"),
                                                                     d.get("class_reason") or d["base"]))
                if not d.get("intact", True):                         # LOOK 과 같은 기준: 잘림은 경고만 (위치 불안정 · 못 찾음만 중단)
                    self.report(u"참고: %s 에서 화면 경계에 잘림 - 파지 진행" % MV.view_name(s1))
            finally:
                sc.goto(MV.LOOK_S1, known, [look_poly, side_poly])      # 찾았든 못 찾았든 LOOK 으로 돌아온다
        except MV.ScanStop:
            raise StopRequested()                                    # 지금 자세에서 멈춤 (강제 LOOK 복귀 안 함)
        except MV.ScanAbort as e:
            raise SafetyAbort(u"회전 관측 중단: %s" % e)
        self.ensure_look()
        rows = rows0 + [(None, q["name"], {"h": q["h"]}, q["x"], q["y"], {"src": "rot", "cut": q.get("cut", 0)})
                        for q in v2["dets"]]
        self.report(u"%s 재검출 (%.0f, %.0f) -> LOOK" % (MV.view_name(s1), d["x"], d["y"]), state=u"재검출 OK",
                    xy=[round(d["x"]), round(d["y"])], label=o["name"], view=MV.view_name(s1), votes=votes_text(d))
        return (None, o["name"], HM.params_for(o["name"], self.c["a"]), float(d["x"]), float(d["y"]), d), rows

    def rotate_safe(self, s1, known, look_poly):
        """LOOK -> 서보1 s1 회전의 사전 안전 검사 (multi_view.sweep_check: 서보 범위 · 알려진 물체 충돌 · 확인 못 한 곳).
        확인 못 한 곳을 지나면 웹 '회전 경로 확인' 이 켜져 있을 때만. 반환 (ok, 이유)"""
        import multi_view as MV
        pe = RC.pose_error(self.c["arm"])
        cur = [float(v) for v in pe[1]] if pe is not None else [float(v) for v in self.c["arm"].LOOK]
        if pe is None and self.motion:
            return False, u"서보 자세 읽기 실패 -> 회전 안 함"
        target = [float(s1)] + [float(v) for v in self.c["arm"].LOOK[1:5]]
        ok, why, note = MV.sweep_check(cur, target, known, [look_poly])
        if not ok:
            return False, u"%s 회전 경로 거부: %s" % (MV.view_name(s1), why)
        if note and not self.sweep_ok:
            return False, u"%s 회전이 확인 못 한 곳을 지남 (%s) -> '회전 경로 확인' 필요" % (MV.view_name(s1), note)
        return True, u"%s 회전 안전 검사 통과%s" % (MV.view_name(s1), u" (확인 못 한 곳: 사용자 확인됨)" if note else u"")

    def reconfirm_angles(self, x, y, sides):
        """재확인 자세 후보: 물체가 화면 가운데에 오는 베이스 각 (70~110, 회전 좌표 실측 범위) -> 잘린 쪽 / 물체 쪽 기본 자세"""
        import math
        import multi_view as MV
        c = 90.0 + math.degrees(math.atan2(y, x)) / HM.BASE_GAIN
        out = [float(round(min(110.0, max(70.0, c))))]
        lr = [s for s in sides if s in ("left", "right")]
        side = lr[0] if len(lr) == 1 else ("left" if y > 0 else "right")
        alt = 110.0 if side == "left" else 70.0           # 화면 왼쪽 = 로봇 왼쪽 (+y) -> 베이스 110
        if all(abs(alt - s) > 3.0 for s in out):
            out.append(alt)
        return [s for s in out if abs(s - MV.LOOK_S1) > 3.0] or [alt]

    def relocate(self, o, by_id):
        """최신 좌표 확보. 회전 관측 대상은 그 자세에서, LOOK 대상은 LOOK 에서 (심하게 잘렸고 회전할 수 있으면 잘린 쪽에서 다시).
        반환 (row, 주변 rows, 사용한 서보 1 각도)"""
        s1 = float(o.get("rep_s1") or 90.0)
        if o.get("hold") and not self.motion:
            raise ClassHold(u"파지 전 판단 보류 (Dry-run: 실제 구동에서 자동 재확인): " + u"; ".join(o.get("hold_reason") or []))
        rows_look = None
        if abs(s1 - 90.0) > 0.5:                                   # 회전 시점 대표 물체도 LOOK 에서 먼저 찾아본다 (잘려도)
            # 근거 (2026-12-08 실물 08:36~08:52): LOOK 좌표 파지 약 13 건 중 실패 1, 회전 시점 좌표 11 건 중 실패 5
            # (큐브 2 건은 재시도마다 10~17 mm 씩 밀림). 회전 시점 좌표는 LOOK 에서만 보정한 H + 베이스 회전 가정이라 오차가 큼
            self.ensure_look()
            pre = self.observe()
            try:
                self.locate(o["name"], (o["x"], o["y"]), pre, diag=False, fix=False)   # 회전 대표 물체는 LOOK 에 없을 수 있음 (진단 기록 안 함)
                rows_look, s1 = pre, 90.0
                self.report(u"%s: 대표 시점 %s 이지만 LOOK 에서 다시 찾음 -> LOOK 좌표로 파지 (회전 없음)" % (
                    o["name"], MV_view(o.get("rep_s1"))), state=u"재검출")
            except ExecAbort:
                pass                                               # LOOK 에서 못 찾음 -> 기존처럼 그 회전 자세에서 재검출
        if abs(s1 - 90.0) > 0.5:
            try:
                row, rows = self.rot_locate(o, s1, by_id)
            except ExecAbort as e:
                if isinstance(e, SafetyAbort):
                    raise
                if isinstance(e, NotFound):                       # 못 찾음만 구분 (문장 · 보류 처리는 아래 ClassHold 와 같음)
                    raise NotFound(u"파지 전 판단 보류: %s 재검출 실패 (%s)" % (o["name"], e), hold=True)
                raise ClassHold(u"파지 전 판단 보류: %s 재검출 실패 (%s)" % (o["name"], e))
            return row, rows, s1
        self.ensure_look()
        self.report(u"최신 좌표 재검출 (%s)" % o["name"], state=u"재검출")
        rows2 = rows_look if rows_look is not None else self.observe()     # 3 장 투표 (방금 본 LOOK 결과가 있으면 재사용)
        self.check_stop()
        row, sides, severe = self.locate(o["name"], (o["x"], o["y"]), rows2)
        info = row[5] or {}
        rx, ry = info.get("raw_xy") or (row[3], row[4])               # 재확인 회전 · 매칭은 기존 좌표
        st = info.get("class_status") or "confirmed"
        problems = []
        if st != "confirmed":
            problems.append(u"클래스 %s (%s)" % (st, info.get("class_reason") or ""))
        elif info.get("final_base") and RC.base_name(info["final_base"]) != RC.base_name(o["name"]):
            problems.append(u"재검출 확정 클래스 %s != 계획 %s" % (info["final_base"], o["name"]))
        if sides:                                                  # 화면 잘림: 경고 · 기록만 (2026-12-08: 비타500 · 종이컵은 카메라 구조상
            #   거의 항상 잘림. 위만 잘린 비타500 실제 파지 성공 기록). 좌표 문제는 위치 불안정 · 못 찾음 (locate) 과 빈손 재시도로 처리
            self.report(u"참고: LOOK %s 화면 %s 변 잘림%s - 파지 진행 (잘림만으로 보류하지 않음)" % (
                row[1], "/".join(sides), u" (귀퉁이 · 추정 오차 큼)" if severe else u""), warn_edge=u"/".join(sides))
        if problems:
            import multi_view as MV
            why = u"; ".join(problems)
            angles = self.reconfirm_angles(rx, ry, sides)
            if self.motion:                                       # 다른 관측 자세의 온전한 검출로 자동 재확인 (자세마다 안전 검사)
                for s1b in angles:
                    self.report(u"LOOK 판단 보류 (%s) -> %s 에서 재확인" % (why, MV.view_name(s1b)))
                    try:
                        row2, rows_b = self.rot_locate(dict(o, x=rx, y=ry), s1b, by_id)
                        return row2, rows_b, s1b
                    except ExecAbort as e:
                        if isinstance(e, SafetyAbort):
                            raise
                        why += u"; %s: %s" % (MV.view_name(s1b), e)
            else:                                                 # Dry-run: 회전하지 않고 재확인 가능 여부만 (같은 안전 검사)
                known = self._known(by_id, o) + [dict(x=r[3], y=r[4], h=r[2]["h"], name=r[1]) for r in rows2]
                look_poly = MV.footprint(self.c["H"], self.c["cam"], MV.LOOK_S1)
                feas = [self.rotate_safe(s, known, look_poly) for s in angles]
                why += u" (Dry-run: %s)" % u", ".join(u"%s %s" % (MV.view_name(s), u"재확인 가능" if ok else w)
                                                      for s, (ok, w) in zip(angles, feas))
            raise ClassHold(u"파지 전 판단 보류: " + why)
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

    # ---------------------------------------------------------------- 재검출 실패 진단 (2026-12-08 I4: 기록만, 판단 · 거리 기준 그대로)
    def _redetect_diag(self, name, hint, where, cands):
        """cands: [(기본 종류, 라벨, x, y, 신뢰도, 잘림, 투표 종류들)]. 실패 한 번에 한 줄 + log/redetect_fail.jsonl 한 줄"""
        try:
            base = RC.base_name(name)
            o = getattr(self, "_diag_obj", None) or {}
            dist = lambda c: float(np.hypot(c[2] - hint[0], c[3] - hint[1]))
            same = sorted((c for c in cands if c[0] == base or base in (c[6] or [])), key=dist)
            other = sorted((c for c in cands if not (c[0] == base or base in (c[6] or []))), key=dist)
            prior = int(getattr(self, "_attempt", 0) or 0)
            if not cands:
                code = "NO_DETECTION"
            elif not same:
                code = "OTHER_CLASS_NEAR" if other and dist(other[0]) <= RC.REMATCH_MM else "NO_SAME_CLASS"
            else:
                code = "SAME_CLASS_FAR"
            near = lambda c: None if c is None else dict(label=c[1], xy=[round(c[2]), round(c[3])], dist_mm=round(dist(c), 1),
                                                         conf=(round(c[4], 2) if c[4] is not None else None), cut=bool(c[5]))
            rec = dict(t=time.time(), code=code, where=where, target_id=o.get("id"), target=name, hint=[round(hint[0]), round(hint[1])],
                       rematch_mm=RC.REMATCH_MM, nearest_same=near(same[0] if same else None),
                       nearest_other=near(other[0] if other else None), n_dets=len(cands),
                       prior_attempts=prior, after_failed_grasp=prior > 0, rep_s1=o.get("rep_s1"))
            self.state.setdefault("diag", []).append(rec)
            ns, no = rec["nearest_same"], rec["nearest_other"]
            self.report(u"진단 %s: %s (%s) 목표 (%d, %d) | 같은 종류 %s | 다른 종류 %s | 앞선 시도 %d" % (
                code, name, where, hint[0], hint[1],
                (u"%s %.0f mm conf %s%s" % (ns["label"], ns["dist_mm"], ns["conf"], u" 잘림" if ns["cut"] else u"")) if ns else u"없음",
                (u"%s %.0f mm conf %s%s" % (no["label"], no["dist_mm"], no["conf"], u" 잘림" if no["cut"] else u"")) if no else u"없음",
                prior))
            if DIAG_LOG and os.path.isdir(os.path.dirname(DIAG_LOG)):
                with io.open(DIAG_LOG, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + u"\n")
        except Exception as e:                                   # 진단 기록 실패가 실행 흐름을 바꾸지 않게
            print(u"  [진단 기록 실패] %s: %s" % (type(e).__name__, e))

    # ---------------------------------------------------------------- 물체 하나 (관측 -> 점검 -> 집기 -> 확인 -> 놓기)
    def grasp(self, o, box, by_id, done):
        """반환 (집은 위치 x, y). 물체 단위 실패는 ExecAbort, 안전 문제는 SafetyAbort"""
        arm = self.c["arm"]
        place_xy = None if box in (None, "none") else tuple(self.c["boxes"][box])
        for attempt in range(1 + self.max_retry):
            self.check_stop()
            self.ensure_look()
            self._attempt = attempt                                # 재검출 실패 진단용 (앞선 빈손 · 그대로 남음 시도 수)
            row, rows, s1 = self.relocate(o, by_id)
            raw = (row[5] or {}).get("raw_xy")                      # 비타500 보정 시: row = 파지 목표, rrow = 기존 좌표
            rrow = row if raw is None else (row[0], row[1], row[2], float(raw[0]), float(raw[1]), row[5])
            if raw is not None:                                      # 대상 자신의 기존 검출은 '다른 물체' (이동 높이) 에서 뺌
                rows = [r for r in rows if np.hypot(r[3] - raw[0], r[4] - raw[1]) > DONE_MM] + [row]
            if any(np.hypot(rrow[3] - d[0], rrow[4] - d[1]) <= DONE_MM and (len(d) < 3 or d[2] == RC.base_name(row[1]))
                   for d in done):                                 # 같은 종류만 (다른 물체를 처리한 자리 근처에 있어도 막지 않음)
                raise ExecAbort(u"%s (%.0f, %.0f) 는 이번 작업에서 이미 처리한 위치 -> 중복 작업 방지" % (row[1], row[3], row[4]))
            k, err = plan_motion(arm, row, rows, place_xy)
            if k is None:
                raise ExecAbort(err)
            pe = self.read_pose()
            start = pe[1] if pe else arm.LOOK
            self.report(u"사전 점검 (IK · 서보 범위 · 경로)", state=u"점검", detail=k["text"], attempt=attempt + 1)
            def simulate(k2):                                  # 기록 전용 팔로 실제와 같은 서보 순서
                sim = ArmProxy(arm, False, start=start)
                ok = seq_pick(sim, k2) and (seq_place(sim, k2) if place_xy else (go_look(sim, k2) or True))
                return sim.prims if ok else None
            if self.path_mode == "guard":                    # 연구용: collision_guard 후보 경로 · 장애물 차단
                obs = CG.obstacles(rows, row)                # 대상 자신만 제외 (거리만으로 다른 물체를 지우지 않음)
                r_t, h_t, _src = CG.obj_size(row[1], row[2])
                held_dim = dict(r=r_t, h=h_t, tz=k["tz"])
                try:                                           # 기존 check_prims + 장애물 충돌 검사를 모두 통과한 후보만
                    k, prims, crec = CG.choose(arm, k, start, obs, simulate, check_prims,
                                               held_dim, tag=u"%s 시도 %d" % (row[1], attempt + 1))
                except CG.CollisionBlocked as e:
                    raise PathBlocked(u"%s" % e)
                self.report(CG.summary(crec), state=u"경로", path=crec["chosen"], obstacles=len(obs))
            else:                                              # legacy (대회 기본): 운영본과 같은 기존 경로 하나 + 같은 사전 점검
                obs, held_dim = [], None

                def legacy_check(k2, ws=None):
                    return legacy_precheck(arm, k2, start, place_xy, ws=ws, int_check=ws is not None)
                prims, why = legacy_check(k)
                if prims is None and k.get("tcp_corr"):          # 보정 경로 거부 -> 보정 없는 기존 경로를 같은 점검으로 다시, 통과할 때만
                    k0, _e0 = plan_motion(arm, row, rows, place_xy, tcp=False)
                    p0, why0 = legacy_check(k0) if k0 is not None else (None, _e0)
                    if p0 is not None:
                        self.report(u"TCP 보정 경로 거부 (%s) -> 보정 없는 기존 경로 (점검 통과)" % why, tcp=u"생략: 보정 경로 거부")
                        k, prims = k0, p0
                ext = RXT.workspace() if prims is None else None
                if ext is not None:                              # 기존 경로 거부 -> 확장 작업 영역으로 같은 계획 · 같은 점검 + 정수 명령 점검
                    k1, _e1 = plan_motion(ArmProxy(arm, False, start=start, workspace=ext), row, rows, place_xy, tcp=False)
                    p1, why1 = legacy_check(k1, ws=ext) if k1 is not None else (None, _e1)
                    if p1 is not None:
                        k1["ws_ext"] = ext
                        self.report(u"기존 경로 거부 (%s) -> 작업 영역 확장 경로 (점검 · 정수 명령 점검 통과, 손가락 끝 %.0f, %.0f)" % (
                            why, k1["tx"], k1["ty"]), reach=u"확장 경로")
                        k, prims = k1, p1
                    else:
                        why = u"%s; 확장 경로도 불가 (%s)" % (why, why1)
                if prims is None:
                    raise ExecAbort(why)
                self.report(u"경로: 기존 경로 (운영 검증 방식, 충돌 회피 미사용)", state=u"경로", path=u"기존 경로 (legacy)")
            if k.get("tcp_corr"):                                   # TCP 보정 적용 시: 실제로 보내는 정수 서보 명령으로 같은 점검 다시
                iprims = [(kd, [int(round(t)) for t in v] if kd == "move" else v) for kd, v in prims]
                ok, why = check_prims(start, iprims, len(k.get("via_pick") or []))
                if not ok:
                    raise ExecAbort(u"사전 점검 실패 (TCP 보정 · 정수 서보 명령): " + why)
                self.report(u"%s (기준 %s)" % (k["tcp_corr"]["text"], k["tcp_corr"]["nominal"]), tcp=k["tcp_corr"]["text"])
            sim = ArmProxy(arm, False, start=start)
            sim.prims = prims
            if not self.motion:
                self.report(u"Dry-run: 사전 점검 통과 (모터 명령 %d개 계산, 보내지 않음)" % len(sim.prims),
                            state=u"dry 통과", prims=len(sim.prims))
                return (rrow[3], rrow[4]), "dry"
            self.check_stop()
            real = ArmProxy(arm, True, stop=self.stop, start=start, expect=prims, workspace=k.get("ws_ext"))   # 점검과 같은 작업 영역
            plan_rec = dict(target=row[1], xy=[round(row[3]), round(row[4])], planned=list(prims), sent=real.prims)
            self.state["plans"].append(plan_rec)
            self.report(u"집기 %s (%d/%d)" % (row[1], attempt + 1, 1 + self.max_retry), state=u"집기")
            if not seq_pick(real, k):
                self.safe_return(real, k, obs, u"집기 이동 거부 뒤 복귀")
                raise SafetyAbort(u"집기 중 이동 거부 (IK) -> 검사한 경로로 LOOK 복귀")
            held, txt = check_hold(arm, k)
            self.report(u"파지 확인: " + txt, hold=txt)
            if held is None:                                       # 읽기 실패를 성공으로 보지 않는다
                raise SafetyAbort(u"파지 확인 불가 (%s) -> 멈춤. 물체를 들고 있을 수 있음: 손으로 받친 뒤 그리퍼 열기" % txt)
            if not held:
                self.report(u"빈손 -> 그리퍼 열고 (검사한 경로로) LOOK, 다시 관측", state=u"재시도")
                real.expect = None
                real.gripper(int(k["p"]["grip_open"]))
                self.safe_return(real, k, obs, u"빈손 재시도 복귀")
                time.sleep(0.6)
                o = dict(o, x=rrow[3], y=rrow[4])
                continue
            if place_xy is None:                                   # hold: 쥔 채 LOOK
                if not go_look(real, k):
                    raise SafetyAbort(u"들고 복귀 중 경유점 거부 -> 현재 자세에서 정지 (물체를 든 채)")
                self.ensure_look()
                self.report(u"들고 정지 (LOOK)", state=u"들고 정지")
                return (rrow[3], rrow[4]), "held"
            self.report(u"놓기 -> %s" % box, state=u"놓기")
            if not seq_place(real, k):
                self.safe_return(real, k, obs, u"놓기 거부 뒤 복귀", held=held_dim)
                raise SafetyAbort(u"놓기 실패 (박스 쪽 IK 거부) -> 물체를 든 채일 수 있음")
            self.ensure_look()
            time.sleep(0.6)
            gone = self.verify_gone(rrow, s1, by_id)                 # 결과 확인은 기존 좌표
            if gone is None:                                       # 확인 못 함 = 성공 아님 (미확인)
                self.report(u"%s -> %s 놓음 (원래 자리 확인 못 함 - 미확인)" % (row[1], box), state=u"미확인")
                return (rrow[3], rrow[4]), "unverified"
            if gone:
                self.report(u"%s -> %s 완료 (원래 자리 비었음 확인. 상자 안은 카메라로 확인 못 함)" % (row[1], box),
                            state=u"완료", grasp=u"잡음 (그리퍼)", moved=u"원래 자리 비었음 (재관측)",
                            box_check=u"미확인 (상자 안은 카메라 시야 밖)")
                return (rrow[3], rrow[4]), "verified"
            self.report(u"원래 자리에 %s 가 그대로 -> 다시 시도" % row[1], state=u"재시도")
            o = dict(o, x=rrow[3], y=rrow[4])
        raise ExecAbort(u"%s 파지 %d회 실패" % (o["name"], 1 + self.max_retry))

    INSPECT_KIND = {"dent_ball": "ball", "dent_cup": "cup", "stain_cube": "cube", "no_cap_vita": "vita", "label_damage_vita": "vita"}

    def inspect_subtype(self, o):
        """LOOK 에서 그 불량품의 원본 프레임 부분 영상을 Gemini /inspect 로 (모름일 때만, 물체당 한 번). 반환 (종류 또는 None, 설명)"""
        import inspector as IN
        import vision as Vi
        try:
            self.ensure_look()
            img = Vi.fresh_frame(self.c["cap"], 3)
            if img is None:
                return None, u"카메라 프레임 없음"
            rows = HM.detect_view(img, self.c["det"], self.c["classes"], self.c["H"], self.c["cam"], self.c["a"])[0]
        except ExecAbort:
            raise
        except Exception as e:
            return None, u"검사용 관측 실패 (%s)" % type(e).__name__
        c = [(float(np.hypot(r[3] - o["x"], r[4] - o["y"])), r) for r in rows if HM.is_defect(r[1])]
        if not c or min(c, key=lambda t: t[0])[0] > RC.REMATCH_MM:
            return None, u"LOOK 화면에서 이 불량품을 못 찾음"
        r = min(c, key=lambda t: t[0])[1]
        t0 = time.time()
        v = IN.inspect(img, r[0].box, tag=u"subtype %s" % o.get("id"))
        sub = self.INSPECT_KIND.get(v.get("defect_kind"))
        why = u"Gemini %s / %s, %.1f s" % (v.get("physical_class"), v.get("defect_kind"), time.time() - t0)
        return (sub, why) if sub else (None, why + (u" (%s)" % v.get("reason") if v.get("reason") else u""))

    def _object(self, o, box, by_id, done):
        """한 물체 처리. 반환 결과 문자열 (ok / 실패 이유). 안전 문제 · 정지는 예외로 올린다"""
        import vla_bridge as VB
        self._diag_obj, self._attempt = o, 0
        if o.get("graspable") is False:
            why = u"; ".join(o.get("block") or [u"파지 불가"])
            self.report(u"건너뜀: %s" % why, state=u"차단", detail=why)
            return u"차단: " + why
        if VB.unknown_subtype(o["name"]):                     # 규칙 · 시점 투표로도 모름 -> 이 물체만 Gemini /inspect 한 번
            sub, why = self.inspect_subtype(o)
            if sub is None:
                self.report(u"건너뜀: 불량 세부 종류 불명 (%s)" % why, state=u"차단")
                return u"차단: 불량 세부 종류 불명 (%s)" % why
            self.report(u"불량 세부 종류: Gemini 판단 %s (%s)" % (sub, why))
            o = dict(o, name=u"defective item:%s" % sub)
        return self._grasp_result(o, box, by_id, done, recover=True)

    def _grasp_result(self, o, box, by_id, done, recover):
        """grasp 결과 -> 결과 문자열 (기존 _object 의 처리 그대로). recover: 파지 전 못 찾음이면 이동 복구 1 회 (C2)"""
        try:
            xy, how = self.grasp(o, box, by_id, done)
            done.append((xy[0], xy[1], RC.base_name(o["name"])))     # 처리한 자리 + 종류 (중복 작업 방지는 같은 종류만)
            if how == "unverified":                               # 놓았지만 결과를 확인 못 함 -> 성공으로 세지 않음
                return u"미확인: %s 놓음, 원래 자리 확인 못 함" % o["name"]
            return u"ok"
        except SafetyAbort:
            raise
        except PathBlocked as e:
            self.report(u"경로 막힘 (모터 명령 없음): %s" % e, state=u"경로 막힘", detail=str(e))
            return u"경로 막힘: %s" % e
        except NotFound as e:                                      # 파지 전 목표 못 찾음만 (기존과 같은 결과, 조건이 맞으면 이동 복구 1 회)
            r = self.recover_moved(o, box, by_id, done, e) if recover else None
            return r if r is not None else self._not_found_result(e)
        except ClassHold as e:
            self.report(u"보류 (모터 명령 없음): %s" % e, state=u"보류", detail=str(e))
            return u"보류: %s" % e
        except SensorError:
            raise                                                  # 센서 오류는 작업 전체를 멈춘다 (다음 물체도 같은 장치)
        except ExecAbort as e:
            self.report(u"실패: %s -> 다음 단계" % e, state=u"실패", detail=str(e))
            return u"실패: %s" % e

    def _not_found_result(self, e, note=None):
        """기존 처리 그대로: LOOK 못 찾음 = 실패, 회전 시점 못 찾음 = 보류. note: 이동 복구 실패 이유 (덧붙임)"""
        msg = u"%s%s" % (e, (u" (이동 복구 실패: %s)" % note) if note else u"")
        if e.hold:
            self.report(u"보류 (모터 명령 없음): %s" % msg, state=u"보류", detail=msg)
            return u"보류: %s" % msg
        self.report(u"실패: %s -> 다음 단계" % msg, state=u"실패", detail=msg)
        return u"실패: %s" % msg

    # ---------------------------------------------------------------- C2 이동된 물체 복구 (재검출 실패 때만, 물체당 1 회)
    def _recover_log(self, rec):
        self.state.setdefault("recoveries", []).append(rec)
        try:
            if DIAG_LOG and os.path.isdir(os.path.dirname(DIAG_LOG)):
                with io.open(DIAG_LOG, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + u"\n")
        except Exception as ex:
            print(u"  [복구 기록 실패] %s" % ex)

    def recover_moved(self, o, box, by_id, done, e):
        """파지 전 목표 못 찾음 (NotFound) -> 같은 라벨 (불량은 세부 종류까지) 의 새 위치를 찾아 기존 파지 경로를 그대로 다시.
        조건: 설정 켜짐 · 첫 시도 전 (빈손 재시도 뒤 아님) · 이 물체 첫 복구 · 처음 장면에 이 라벨 물체가 하나뿐.
        반환 결과 문자열, 또는 None (복구 대상 아님 -> 호출부가 기존 결과). 정지 · 시간 · 센서 · 안전 예외는 그대로 위로"""
        n_same = sum(1 for q in (by_id or {}).values() if q.get("name") == o.get("name"))
        skip = (u"설정 꺼짐" if not RECOVER_MOVED else
                u"빈손 · 재시도 뒤 (파지 전 첫 재검출 아님)" if int(getattr(self, "_attempt", 0) or 0) != 0 else
                u"이미 복구 시도함" if o.get("id") in self._recovered else
                u"처음 장면에 같은 라벨 %d 개 (단일 대상만 지원)" % n_same if n_same > 1 else None)
        if skip:
            if self.state["tasks"]:
                self.state["tasks"][-1]["recover"] = u"안 함: " + skip
            return None
        self._recovered.add(o.get("id"))
        rec = dict(t=time.time(), kind="recover_moved", target_id=o.get("id"), target=o["name"],
                   from_xy=[round(float(o["x"])), round(float(o["y"]))], trigger=str(e)[:160], result="error")
        self.report(u"이동 복구: %s 를 원래 자리 (%.0f, %.0f) 40 mm 안에서 못 찾음 -> 같은 라벨 새 위치 탐색 (1 회)" % (
            o["name"], o["x"], o["y"]), state=u"이동 복구")
        try:
            cand, why = self._find_moved(o, by_id, done)
            if cand is None:
                rec.update(result="not_recovered", reason=why)
                self.report(u"이동 복구 실패: %s" % why, recover=u"실패: " + why)
                return self._not_found_result(e, why)
            rec.update(to_xy=[round(cand["x"]), round(cand["y"])], via=cand["via"], to_s1=cand["s1"])
            self.report(u"이동 복구: 새 위치 (%.0f, %.0f) [%s] -> 기존 파지 경로 (재검출 · 안전 점검 · 결과 확인 그대로)" % (
                cand["x"], cand["y"], cand["via"]), recover=u"새 위치 (%.0f, %.0f) %s" % (cand["x"], cand["y"], cand["via"]))
            o2 = dict(o, x=float(cand["x"]), y=float(cand["y"]), rep_s1=float(cand["s1"]),
                      hold=cand.get("hold", False), hold_reason=cand.get("hold_reason"))
            r = self._grasp_result(o2, box, by_id, done, recover=False)
            rec.update(result="recovered" if r == u"ok" else "grasp_after_recover_not_ok", outcome=r[:160])
            return r
        except BaseException as ex:                              # 정지 · 시간 · 센서 · 안전: 기록만 하고 그대로 위로
            rec.update(result="exception", outcome=u"%s: %s" % (type(ex).__name__, ex))
            raise
        finally:
            self._recover_log(rec)

    def _find_moved(self, o, by_id, done):
        """복구 경로 안에서만 쓰는 후보 판정. 반환 (후보 dict 또는 None, 실패 이유)"""
        import multi_view as MV
        label, base = o["name"], RC.base_name(o["name"])
        near_done = lambda x, y: any(np.hypot(x - d[0], y - d[1]) <= DONE_MM and (len(d) < 3 or d[2] == base) for d in done)
        self.need_time(u"이동 복구 (LOOK 전체 탐색)")
        self.ensure_look()
        rows = self.observe()                                     # LOOK 3 장 투표 (최신 관측)
        c = [r for r in rows if r[1] == label and not near_done(r[3], r[4])]      # 라벨 완전 일치 (불량 세부 종류 포함)
        st = [r for r in c if (r[5] or {}).get("stable", True)]
        if len(st) == 1:
            return dict(x=float(st[0][3]), y=float(st[0][4]), s1=90.0, via=u"LOOK 전체"), None
        if len(st) > 1:
            return None, u"LOOK 에 같은 라벨 후보 %d 개 %s - 대상 불확실" % (len(st), [(round(r[3]), round(r[4])) for r in st])
        if c:
            return None, u"LOOK 후보 위치 불안정 (%d 개)" % len(c)
        if not self.motion:
            return None, u"LOOK 전체에 같은 라벨 없음 (보인 물체: %s). Dry-run 은 다중 시점 탐색 안 함" % (
                u", ".join(sorted(set(r[1] for r in rows))) or u"없음")
        self.need_time(u"이동 복구 (다중 시점 탐색)")
        known = self._known(by_id, o) + [dict(x=r[3], y=r[4], h=r[2]["h"], name=r[1]) for r in rows]
        sc = MV.Scanner(self.c, True, self.stop, lambda text, **kw: self.report(text), sweep_ok=self.sweep_ok)
        try:
            views = sc.scan(MV.FULL_SCAN, known, rounds=1)          # 기존 다중 시점 탐색 1 회 (회전 안전 검사 그대로)
        except MV.ScanStop:
            raise StopRequested()
        except MV.ScanAbort as ex:
            raise SafetyAbort(u"이동 복구 탐색 중단: %s" % ex)
        self.ensure_look()
        objs = (MV.fuse(views, self.c["H"], self.c["cam"], self.c["a"]) or {}).get("objects") or [] if views else []
        c = [q for q in objs if q.get("name") == label and q.get("graspable", True) is not False and not near_done(q["x"], q["y"])]
        if len(c) == 1:
            q = c[0]
            return dict(x=float(q["x"]), y=float(q["y"]), s1=float(q.get("rep_s1") or 90.0), hold=bool(q.get("hold")),
                        hold_reason=q.get("hold_reason"), via=u"다중 시점 탐색 (%s)" % MV.view_name(q.get("rep_s1") or 90.0)), None
        if len(c) > 1:
            return None, u"다중 시점 탐색에 같은 라벨 후보 %d 개 - 대상 불확실" % len(c)
        return None, u"다중 시점 탐색에도 같은 라벨 없음 (보인 물체: %s)" % (u", ".join(sorted(set(q.get("name", "?") for q in objs))) or u"없음")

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
            self.need_time()
            self.new_task(target=o["name"], box=box, plan_xy=[o["x"], o["y"]])
            t_obj = time.monotonic()
            results.append(self._object(o, box, by_id, done))
            self.state["tasks"][-1]["t_s"] = round(time.monotonic() - t_obj, 1)    # 물체 하나 (재검출 · 파지 · 놓기 · 확인)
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
        done, results, deferred = [], [], []
        for o in sorted(scene, key=lambda o: -float(o.get("conf") or 0)):
            box = l2_box(o["name"]) if not o["name"].startswith("ambiguous:") else None
            if box is None:
                self.new_task(target=o["name"], box="-", plan_xy=[round(o["x"]), round(o["y"])], state=u"대상 아님",
                              detail=u"불량품 · 모호 (L2 고정 규칙 대상 아님)")
                continue
            if len([r for r in results if r == u"ok"]) >= max_items:
                break
            self.need_time()
            self.new_task(target=o["name"], box=box, plan_xy=[round(o["x"]), round(o["y"])])
            results.append(self._object(o, box, by_id, done))
            if results[-1].startswith(u"경로 막힘") or results[-1].startswith(u"보류"):   # 다른 물체를 옮긴 뒤 재관측 · 재시도
                deferred.append((len(results) - 1, o, box))
        for idx, o, box in deferred:                               # 다른 물체를 옮긴 뒤 재관측 · 재계획 (한 번만)
            if len([r for r in results if r == u"ok"]) >= max_items:
                break
            self.need_time(u"미룬 물체 재시도")
            self.new_task(target=o["name"], box=box, plan_xy=[round(o["x"]), round(o["y"])], detail=u"경로 막힘 · 보류 -> 뒤로 미뤄 재시도")
            results[idx] = self._object(o, box, by_id, done)
        self.state["results"] = results
        return u"L2 %d개 중 %d개 %s" % (len(results), results.count(u"ok"), u"옮김" if self.motion else u"모의 통과")

    # ---------------------------------------------------------------- 공통
    def _run(self, body):
        try:
            msg = body()
            res = self.state.get("results") or []
            if not res:                                          # all([]) == True 를 성공으로 쓰지 않음
                self.state.update(result="empty", reason=u"처리한 물체 없음 (대상 없음 · 모두 대상 아님)")
            else:
                self.state.update(result="ok" if all(r == u"ok" for r in res) else "partial",
                                  reason=None if all(r == u"ok" for r in res) else u"; ".join(r for r in res if r != u"ok"))
            self.report(msg)
        except TimeLimit as e:
            self.state.update(result="timeout", reason=u"%s" % e)
            self.report(u"시간 제한: %s (현재 자세 유지 · 강제 놓기 없음)" % e, **({"state": u"시간 초과"} if self.state["tasks"] else {}))
        except StopRequested:
            self.state.update(result="stopped", reason=u"사용자 정지 (지금 자세에서 멈춤)")
            self.report(u"정지됨", **({"state": u"정지"} if self.state["tasks"] else {}))
        except SensorError as e:
            self.state.update(result="sensor_error", reason=str(e))
            self.report(u"센서 오류로 중단: %s" % e, **({"state": u"센서 오류"} if self.state["tasks"] else {}))
        except ExecAbort as e:
            self.state.update(result="aborted", reason=str(e))
            self.report(u"안전 중단: %s" % e, **({"state": u"중단"} if self.state["tasks"] else {}))
        except Exception as e:                                   # 예상 못 한 오류: 더 이상 명령 없이 기록 후 상위로
            self.state.update(result="error", reason=u"%s: %s" % (type(e).__name__, e))
            self.report(u"오류로 중단: %s" % e)
            raise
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
