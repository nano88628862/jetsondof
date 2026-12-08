# -*- coding: utf-8 -*-
"""베이스 회전 다중 관측 - 서보 1 만 돌려 BASE_LEFT 110 / LOOK 90 / BASE_RIGHT 70 에서 보고 하나의 장면으로 합친다.

observe_poses.json 의 LEFT / RIGHT ([120,110,10,10,90] 등) 와 다른 자세다. 여기 자세는 LOOK 의 팔 모양 그대로 서보 1 만 다르다.

재사용 (수정 없음)
    좌표   homography_move.detect_view(rot): LOOK 의 H.npy 로 구한 좌표를 베이스 회전각 (BASE_GAIN 0.95) 만큼 돌린다
           (tools/rot_verify 실측: 보드 배치 치우침을 빼면 70 도 평균 2.6~3.1 / 최대 5.0 mm, 110 도 2.0~2.4 / 3.8 mm)
    경로   view_planner.path_safe (작업대 · 베이스) + 팔 점 쓸림 검사 (아래)
    모터   dofbot_arm.move_pose -> _send (서보 범위 안전 계층)

안전
    - 시작 자세가 'LOOK 팔 모양' (서보 2~5 가 LOOK 과 3 도 이내) 이 아니면 회전하지 않는다. 서보 읽기 실패 = 차단
    - 회전 중 높이 SWEEP_Z 아래로 지나는 팔 점 (그리퍼 끝: 반지름 약 10~13 cm, 높이 약 5.5 cm) 이
        * 알고 있는 물체 (높이 포함) 와 가까우면 차단
        * 카메라로 확인한 적 없는 곳을 지나면 사용자가 '회전 경로 확인' 을 해 줘야만 회전 (LOOK 앞쪽은 사각지대)
    - 이동 뒤 SETTLE 초 기다린 뒤 서보를 다시 읽어 명령 각도와 3 도 이내인지 확인
    - 정지 요청: 다음 이동 전에 멈춘다. 강제로 LOOK 복귀하지 않는다 (웹의 'LOOK 복귀' 로 따로)
    - 회전 관측 좌표도 L2 ~ L5 에서 그대로 쓴다. 파지 직전 그 회전 자세에서 두 번 재검출 -> LOOK 복귀 -> 기존 파지

통합 (fuse)
    - 한 관측 안의 두 검출이 거의 같은 상자 (IoU >= DUP_IOU) 인데 클래스가 다르면 한 물체 + 클래스 모호 (예: 건전지 / 지우개)
    - 다른 관측끼리만 합친다. 같은 관측의 두 검출은 서로 다른 물체이므로 절대 합치지 않는다 (가까운 같은 종류 두 개 보호)
    - 거리 기준: 같은 종류 SAME_GATE_MM, 다른 종류 DIFF_GATE_MM (합치되 클래스 모호 표시)
    - 대표 좌표: 잘리지 않은 검출 > 두 프레임 안정 > LOOK > 신뢰도. 잘림 · 회전은 참고 정보 (warn), 차단은 모호 · 불안정 · 불량 종류 불명만
    - 관측 범위: 실제로 찍은 자세의 화면 네 귀퉁이 -> 바닥 다각형. 집을 수 있는 바닥 격자를 '관측함 / 관측 못 함' 으로 나눈다
"""
from __future__ import print_function

import io
import json
import math
import os
import time

import cv2
import numpy as np

import dofbot_kin as K
import homography_move as HM
import run_command as RC
import view_planner as V

LOOK_S1 = 90.0
VIEWS = {110.0: "BASE_LEFT", 90.0: "LOOK", 70.0: "BASE_RIGHT"}
FULL_SCAN = [90.0, 110.0, 70.0, 90.0]
POSE_TOL = 3.0
SETTLE = 0.8
STABLE_MM = 10.0
SAME_GATE_MM = 20.0
DIFF_GATE_MM = 15.0
DUP_IOU = 0.6                # 같은 장 안에서 이 IoU 이상이면 같은 물체의 이중 클래스 검출
VOTE_SHOTS = 1               # 전체 탐색에서 한 자세 · 한 회차의 촬영 수 (투표는 회차 · 자세를 모두 모아서 한다)
SCAN_ROUNDS = 3              # 전체 탐색 LOOK -> BASE_LEFT -> BASE_RIGHT -> LOOK 을 이만큼 반복하고 결과를 누적
TALL_H = 50.0                # 이보다 키 큰 물체 (종이컵 · 비타500) 는 자세마다 좌표가 더 흔들린다
MERGE2_MM = 50.0             # 2 차 병합: 같은 최종 클래스 · 같은 사진에 함께 찍힌 적 없는 무리끼리 이 거리 안이면 같은 물체
FRAME_IOU = 0.5              # 다른 장끼리 같은 화면 bbox IoU 이 이상이면 같은 물체
EDGE_PX = 3
OBJ_R = 25.0
SWEEP_Z = 150.0              # 이 높이 아래를 지나는 팔 점만 물체와 부딪힐 수 있다 (비타500 128 mm + 여유)
SWEEP_MARGIN = 20.0
GRID = 10.0
IMG_W, IMG_H = 640, 480
# 클래스 확정 (2026-12-07): 물체 '탐색' 기준 (검출기 conf, 기본 0.5) 과 '클래스 확정' 기준을 분리. 모든 클래스 공통
CLASS_CONF = 0.75            # 잘리지 않고 이 이상인 검출 = 클래스 확정 근거 (초기 검토값, command_web --class-conf 로 조절)
LOW_CONF_W = 0.5             # CLASS_CONF 미만 검출의 투표 가중치
EDGE_MINOR_W = 0.7           # 가벼운 잘림 (한 변: 위 · 아래, 또는 좌우인데 추정 오차 작음) 의 투표 가중치 (곱)
EDGE_W = 0.3                 # 심한 잘림 (귀퉁이 · 좌우 추정 오차 큼, edge_info severe) 의 투표 가중치 (곱)
AMBIG_RATIO = 0.5            # 2 위 가중 점수 > 1 위 x 이 비율 -> 클래스 충돌 (파지 전 보류)
DUP_LOOSE_IOU = 0.3          # 잘린 상자가 낀 같은 장 이중 검출: IoU 이 이상 + 작은 상자 중심이 큰 상자 안이면 같은 물체
DUP_GATE_MM = 60.0           # 심하게 잘린 검출만 있는 무리 -> 이 거리 안 온전한 물체의 조각인지 검사 (중복 등록 정리)
STRONG_MAX_CUT = 1           # 클래스 확정 근거로 인정하는 최대 잘림 단계 (0 온전 / 1 한 변 / 2 귀퉁이 · 심함). 모델별 설정 가능
CLASS_CFG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "class_vote.json")


def load_class_cfg(path=CLASS_CFG):
    """class_vote.json 으로 임계값 · 가중치 덮어쓰기 (없으면 위 기본값). 반환 적용한 값"""
    try:
        with io.open(path, encoding="utf-8") as f:
            cfg = json.load(f)
    except (IOError, OSError, ValueError):
        return {}
    used = {}
    model = _active_model()
    merged = dict(cfg, **((cfg.get("by_model") or {}).get(model) or {}))      # 모델별 값이 공통 값보다 우선
    for k in ("CLASS_CONF", "LOW_CONF_W", "EDGE_MINOR_W", "EDGE_W", "AMBIG_RATIO", "DUP_LOOSE_IOU", "DUP_GATE_MM"):
        if k in merged:
            globals()[k] = used[k] = float(merged[k])
    for k in ("SCAN_ROUNDS", "STRONG_MAX_CUT"):
        if k in merged:
            globals()[k] = used[k] = int(merged[k])
    used["model"] = model
    return used


def _active_model():
    """VLM 이 쓰는 YOLO 모델 이름 (vision.select_model 과 같은 순서: 환경 변수 VLM_MODEL > model_config.json active > v9)"""
    name = os.environ.get("VLM_MODEL")
    if name:
        return name
    try:
        with io.open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "model_config.json"), encoding="utf-8") as f:
            return json.load(f).get("active") or "v9"
    except (IOError, OSError, ValueError):
        return "v9"


load_class_cfg()
# 화면 가장자리: 즉시 중단이 아니라 '잘림으로 생길 수 있는 중심 오차' 를 추정해서 판단
SIZE_MM = {"table tennis ball": 40, "cube": 30, "battery": 50, "eraser": 45, "paper cup": 55, "Vita 500": 52,
           "defective item": 50}            # 위에서 본 최대 폭 (make_zone_map.SIZE 와 같은 값)
EDGE_MAX_ERR_MM = 10.0                       # 추정 중심 오차가 이보다 크면 '심한 잘림' (추가 관측, 안 되면 중단)


def edge_info(box, H, cam, name, h):
    """(닿은 변 목록, 추정 중심 오차 mm 또는 None, 심한 잘림 여부).
    좌/우 변: 보이는 폭 (mm) 과 물체 폭으로 빠진 길이의 절반을 추정. 위/아래 변만: 추정 불가 -> 경고만 (기존 run_command 처럼 진행)
    귀퉁이 (두 변 이상) 또는 추정 오차 > EDGE_MAX_ERR_MM -> 심한 잘림"""
    x1, y1, x2, y2 = [float(v) for v in box[:4]]
    m = EDGE_PX
    sides = [n for n, f in (("left", x1 <= m), ("right", x2 >= IMG_W - 1 - m), ("top", y1 <= m),
                            ("bottom", y2 >= IMG_H - 1 - m)) if f]
    if not sides:
        return [], 0.0, False
    if len(sides) >= 2:
        return sides, None, True
    est = None
    if sides[0] in ("left", "right"):
        u, v = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        a = HM.to_base(H, u, v, h / 2.0, cam)
        b = HM.to_base(H, u + 10.0, v, h / 2.0, cam)
        mmpx = math.hypot(b[0] - a[0], b[1] - a[1]) / 10.0
        size = SIZE_MM.get(RC.base_name(name), 50)
        est = round(max(0.0, size - (x2 - x1) * mmpx) / 2.0, 1)
    return sides, est, est is not None and est > EDGE_MAX_ERR_MM


class ScanStop(Exception):
    pass


class ScanAbort(Exception):
    pass


class ScanBlocked(ScanAbort):
    """알려진 물체가 회전 경로에 가까워 그 회전을 하지 않음 (모터 명령 없음). 전체 탐색은 그 시점만 건너뛴다"""


ROT_H_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rot_homography.json")


def _load_rot_h(path=ROT_H_FILE):
    """회전 관측 시점 전용 호모그래피 (tools/rot_homography.py, H.npy 좌표계). {서보 1 각: (H 3x3, 실제 회전각)}.
    없거나 VLM_ROT_H=0 이면 {} -> 기존 방식 (LOOK H + BASE_GAIN 회전)"""
    if os.environ.get("VLM_ROT_H", "1") == "0":
        return {}
    try:
        with io.open(path, encoding="utf-8") as f:
            d = json.load(f)
        return dict((float(k), (np.array(v["H"], float), float(v["angle_deg"]))) for k, v in (d.get("views") or {}).items())
    except (IOError, OSError, ValueError, KeyError):
        return {}


ROT_H = _load_rot_h()


def view_geom(c, s1):
    """그 관측 자세에서 픽셀 -> 베이스 좌표에 쓸 (H, 렌즈 위치, 추가 회전각).
    전용 H 가 있는 자세 (70 / 110, 0.5 도 안): (전용 H, 실제 회전각만큼 돌린 렌즈, 0) - 마커 교차 검증 평균 0.8~1.2 mm
    그 밖: (LOOK H, LOOK 렌즈, BASE_GAIN 회전각) - 기존과 같음"""
    for k, (H, ang) in ROT_H.items():
        if abs(float(s1) - k) <= 0.5:
            a = math.radians(ang)
            cx, cy, cz = [float(v) for v in c["cam"]]
            return H, (math.cos(a) * cx - math.sin(a) * cy, math.sin(a) * cx + math.cos(a) * cy, cz), 0.0
    return c["H"], c["cam"], rot_of(s1)


def rot_of(s1):
    return HM.BASE_GAIN * (float(s1) - LOOK_S1)


def view_name(s1):
    return VIEWS.get(float(s1), "s1=%g" % float(s1))


def footprint(H, cam, s1):
    """그 자세 화면 네 귀퉁이가 비추는 바닥 (h = 0) 다각형"""
    c, s = math.cos(math.radians(rot_of(s1))), math.sin(math.radians(rot_of(s1)))
    pts = []
    for u, v in ((0, 0), (IMG_W - 1, 0), (IMG_W - 1, IMG_H - 1), (0, IMG_H - 1)):
        x0, y0 = HM.to_base(H, u, v, 0.0, cam)
        pts.append((c * x0 - s * y0, s * x0 + c * y0))
    return np.array(pts, np.float32)


def in_poly(poly, x, y, margin=0.0):
    return cv2.pointPolygonTest(poly.reshape(-1, 1, 2), (float(x), float(y)), True) >= margin


_WS = {}


def workspace(a):
    """집을 수 있는 바닥 격자 (큐브 파라미터로 HM.grasp_tip 이 IK 를 찾는 곳). 상자 · 베이스 주변 제외. 한 번만 계산"""
    if "pts" in _WS:
        return _WS["pts"]

    class ArmStub(object):
        MARGIN = 3.0
    p = HM.params_for("cube", a)
    pts = []
    for x in np.arange(40, 331, GRID):
        for y in np.arange(-260, 261, GRID):
            if math.hypot(x, y) < 90:
                continue
            if min(math.hypot(x - bx, y - by) for bx, by in (HM.BOX_LEFT, HM.BOX_RIGHT)) < 70:
                continue
            if HM.grasp_tip(ArmStub, x, y, p["h"] / 2.0, p["grasp_depth"], p["reach"]) is not None:
                pts.append((float(x), float(y)))
    _WS["pts"] = np.array(pts)
    return _WS["pts"]


# ================================================================ 경로
def sweep_points(s_from, s_to, steps=24):
    """서보 공간 직선 보간 동안 높이 SWEEP_Z 아래로 지나는 팔 점 (베이스 기둥 안쪽 제외)"""
    a, b = np.asarray(s_from[:5], float), np.asarray(s_to[:5], float)
    out = []
    for t in np.linspace(0.0, 1.0, steps):
        for p in V._arm_points(K.servo_to_q(list(a + t * (b - a)))):
            if math.hypot(p[0], p[1]) > V.BASE_R and p[2] < SWEEP_Z:
                out.append((float(p[0]), float(p[1]), float(p[2])))
    return out


def sweep_check(s_from, s_to, objects, observed):
    """반환 (ok, 차단 이유, 확인 필요 문구 또는 None).
    objects: [{x, y, h, name}] 알고 있는 물체.  observed: 관측한 바닥 다각형 목록"""
    ok, why = V.path_safe(list(s_from[:5]), list(s_to[:5]))
    if not ok:
        return False, u"경로 검사 거부: " + why, None
    low = sweep_points(s_from, s_to)
    for o in objects:
        h = float(o.get("h") or 0.0)
        for x, y, z in low:
            if math.hypot(x - o["x"], y - o["y"]) < OBJ_R + SWEEP_MARGIN and z < h + SWEEP_MARGIN:
                return False, u"회전 경로가 %s (%.0f, %.0f, 높이 %.0f mm) 와 가까움 (팔 높이 %.0f mm)" % (
                    o.get("name", "?"), o["x"], o["y"], h, z), None
    unobs = [(x, y, z) for x, y, z in low if not any(in_poly(p, x, y) for p in observed)]
    if not unobs:
        return True, "", None
    r = [math.hypot(x, y) for x, y, _ in unobs]
    return True, "", (u"회전 중 팔이 카메라로 확인하지 못한 곳 (베이스에서 %.0f~%.0f mm, 높이 %.0f mm 이상) 을 지나감"
                      % (min(r), max(r), min(z for _, _, z in unobs)))


# ================================================================ 관측
class Scanner(object):
    """ctx: command_web / robot_executor 와 같은 dict (arm, cap, det, classes, H, cam, a).
    motion: 회전 허용.  sweep_ok: 사용자가 회전 경로 (사각지대) 를 확인함"""

    def __init__(self, ctx, motion, stop, report=None, sweep_ok=False):
        self.c, self.motion, self.stop, self._report = ctx, bool(motion), stop, report
        self.sweep_ok = bool(sweep_ok)
        self.LOOK = [float(v) for v in ctx["arm"].LOOK]

    def report(self, text, **kw):
        print(u"  [관측] " + text)
        if self._report:
            self._report(text, **kw)

    def current(self):
        pe = RC.pose_error(self.c["arm"])
        if pe is None:
            if self.motion:
                raise ScanAbort(u"서보 자세 읽기 실패 -> 회전 차단")
            return None
        return [float(v) for v in pe[1]]

    def family_ok(self, s):
        return s is not None and max(abs(a - b) for a, b in zip(s[1:5], self.LOOK[1:5])) <= POSE_TOL

    def goto(self, s1, known, observed, retrace=False):
        """retrace=True: 이번 탐색에서 팔이 방금 실제로 지나온 구간으로 되돌아감 -> 물체 근접 검사 생략
        (작업대 · 베이스 경로 검사와 사각지대 확인은 그대로)"""
        cur = self.current()
        if cur is None:                                       # Dry-run 에서 읽기 실패: 움직이지 않으므로 LOOK 으로 가정
            if abs(s1 - LOOK_S1) <= POSE_TOL:
                return None
            raise ScanAbort(u"Dry-run: 회전하지 않음 (서보 읽기 실패)")
        if not self.family_ok(cur):
            raise ScanAbort(u"팔이 LOOK 팔 모양이 아님 (현재 %s) -> 베이스 회전 안 함. 먼저 LOOK 으로" % cur)
        if abs(cur[0] - s1) <= POSE_TOL:
            return cur
        if not self.motion:
            raise ScanAbort(u"Dry-run / 권한 없음: %s (%g 도) 로 회전하지 않음" % (view_name(s1), s1))
        if self.stop is not None and self.stop.is_set():
            raise ScanStop()
        target = [float(s1)] + self.LOOK[1:5]
        ok, why, note = sweep_check(cur, target, [] if retrace else known, observed)
        if not ok:
            raise (ScanBlocked if why.startswith(u"회전 경로가") else ScanAbort)(why)
        if note and not self.sweep_ok:
            raise ScanAbort(note + u" -> 웹에서 '회전 경로 확인' 을 체크해야 회전합니다")
        self.report(u"회전 %s (서보 1: %.0f -> %.0f)" % (view_name(s1), cur[0], s1), angle=s1)
        self.c["arm"].move_pose(target)                       # dofbot_arm 안전 계층 (_send)
        time.sleep(SETTLE)
        s = self.current()
        if s is None or abs(s[0] - s1) > POSE_TOL or not self.family_ok(s):
            raise ScanAbort(u"회전 뒤 자세 확인 실패: 명령 %s, 실제 %s" % (target, s))
        return s

    def capture(self, s1, shots=None):
        """VOTE_SHOTS 장 연속 관측 (회전 없이 같은 자세) -> vote_groups: 같은 화면 bbox IoU 로 묶고 클래스 투표 · 좌표 중앙값"""
        import vision as Vi
        c = self.c
        t0 = time.time()
        shots, out = [], None
        n_shots = int(shots or VOTE_SHOTS)
        for k in range(n_shots):
            img = Vi.fresh_frame(c["cap"], 5)
            if img is None:
                raise ScanAbort(u"카메라 프레임 없음 (%s)" % view_name(s1))
            Hv, camv, rotv = view_geom(c, s1)              # 회전 시점은 전용 호모그래피 (있으면)
            rows, out = HM.detect_view(img, c["det"], c["classes"], Hv, camv, c["a"], rotv,
                                       "[%s %d/%d] " % (view_name(s1), k + 1, n_shots))
            dets = []
            for i, (d, label, p, x, y, info) in enumerate(rows):
                u, v = d.center
                sides, est, severe = edge_info(d.box, Hv, camv, label, float(p["h"]))
                dets.append(dict(view=float(s1), vname=view_name(s1), idx=i, name=label, label=label,
                                 base=RC.base_name(label), conf=round(float(d.conf), 3), x=float(x), y=float(y),
                                 h=float(p["h"]), edge=int(info.get("edge", 0)), edge_sides=sides, edge_err=est,
                                 edge_severe=severe, box=[round(float(b), 1) for b in d.box[:4]],
                                 cdist=math.hypot(u - IMG_W / 2.0, v - IMG_H / 2.0),
                                 roi_ok=(RC.ROI is None or abs(s1 - LOOK_S1) < 0.5)))
            shots.append(dets)
        dets = vote_groups(shots)
        for i, d in enumerate(dets):
            d["idx"] = i
            if d["intact"]:
                d.update(edge_sides=[], edge_err=0.0, edge_severe=False)
            x1, y1 = int(d["box"][0]), int(d["box"][1])
            cv2.putText(out, "%s %s" % (d["base"], " ".join("%s:%d" % (k[:6], n) for k, n in sorted(d["votes"].items()))),
                        (x1, max(14, y1 - 22)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
        cv2.putText(out, "%s  s1=%g" % (view_name(s1), s1), (8, IMG_H - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 255), 2)
        ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 80])
        return dict(s1=float(s1), name=view_name(s1), dets=dets, jpeg=buf.tobytes() if ok else None,
                    t_capture=round(time.time() - t0, 2))

    def scan(self, seq, known=(), rounds=1):
        """seq (예: 90 -> 110 -> 70 -> 90) 를 rounds 회 반복. 회차마다 각 각도에서 한 번 촬영 (같은 회차 안의 두 번째 90 은 복귀만).
        모든 회차의 촬영을 누적해 돌려준다 (각 촬영에 round 표시). 정지 · 중단은 예외 (부분 결과는 self.partial)"""
        self.partial, self.skipped = [], []
        observed = []
        known = list(known)
        swept = None                                          # 이번 탐색에서 팔이 실제로 지나간 서보 1 범위 (lo, hi)
        for r in range(1, int(rounds) + 1):
            done = set()
            for s1 in seq:
                if self.stop is not None and self.stop.is_set():
                    raise ScanStop()
                t0 = time.time()
                objs = known + [dict(x=d["x"], y=d["y"], h=d["h"], name=d["name"]) for v in self.partial for d in v["dets"]]
                cur = self.current()
                c0 = cur[0] if cur else LOOK_S1
                back = (swept is not None and swept[0] - POSE_TOL <= min(c0, s1) and max(c0, s1) <= swept[1] + POSE_TOL)
                try:
                    self.goto(s1, objs, observed, retrace=back)
                except ScanBlocked as e:                      # 물체 근접: 이 시점만 건너뜀 (모터 명령 없음), 탐색은 계속
                    self.skipped.append(dict(round=r, s1=float(s1), view=view_name(s1), why=str(e)))
                    self.report(u"%s 회전 건너뜀 (모터 명령 없음): %s" % (view_name(s1), e))
                    continue
                s_now = self.current()
                a_now = s_now[0] if s_now else s1
                lo, hi = min(c0, a_now), max(c0, a_now)
                swept = (lo, hi) if swept is None else (min(swept[0], lo), max(swept[1], hi))
                t_move = time.time() - t0
                if s1 in done:
                    continue
                self.report(u"전체 탐색 %d/%d · 촬영 %s" % (r, rounds, view_name(s1)), angle=s1, round=r, rounds=rounds)
                v = self.capture(s1)
                v.update(round=r, t_move=round(t_move, 2), t_total=round(time.time() - t0, 2))
                self.partial.append(v)
                if not any(abs(float(p_s1) - s1) < 0.5 for p_s1 in getattr(self, "_obs_s1", [])):
                    observed.append(footprint(self.c["H"], self.c["cam"], s1))
                    self._obs_s1 = getattr(self, "_obs_s1", []) + [s1]
                done.add(s1)
                self.report(u"전체 탐색 %d/%d · %s 검출 %d개 (%.1fs)" % (r, rounds, view_name(s1), len(v["dets"]), v["t_total"]),
                            angle=s1, view=v, round=r, rounds=rounds)
        return self.partial


# ================================================================ 통합
def cut_level(d):
    """0 온전 / 1 가벼운 잘림 (한 변. 키 큰 물체는 LOOK 위 변에 자주 닿음 - 기존과 같이 사용) / 2 심한 잘림 (귀퉁이 · 추정 오차 큼)"""
    if not d.get("edge"):
        return 0
    if d.get("edge_severe") or len(d.get("edge_sides") or []) >= 2 or int(d.get("edge") or 0) >= 2:
        return 2
    return 1


def ev_weight(conf, cut):
    """검출 하나의 클래스 투표 가중치 (cut = cut_level)"""
    return (1.0 if float(conf) >= CLASS_CONF else LOW_CONF_W) * (1.0, EDGE_MINOR_W, EDGE_W)[int(cut)]


def class_decide(evidence):
    """한 물체(묶음)의 근거 evidence = [dict(cls, conf, cut, view, shot)] -> 최종 클래스와 상태.
    - 한 장(shot)에서는 가중치가 가장 큰 검출 하나만 그 장의 표
    - 같은 관측 자세(view)의 반복 촬영은 평균: 자세마다 영향력 최대 1 (반복 촬영이 과도하게 영향을 갖지 않게)
    - 상태: conflict (2 위가 1 위의 AMBIG_RATIO 초과) / weak (1 위 클래스에 '심하게 잘리지 않은 CLASS_CONF 이상' 근거 없음) / confirmed"""
    by_view = {}
    for e in evidence:
        by_view.setdefault(e["view"], {}).setdefault(e["shot"], []).append(e)
    scores = {}
    for v, shots in by_view.items():
        n = float(len(shots))
        for es in shots.values():
            top = max(es, key=lambda e: (ev_weight(e["conf"], e["cut"]), float(e["conf"])))
            scores[top["cls"]] = scores.get(top["cls"], 0.0) + ev_weight(top["conf"], top["cut"]) / n
    ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
    final, s1 = ranked[0]
    s2 = ranked[1][1] if len(ranked) > 1 else 0.0
    strong = [e for e in evidence if e["cls"] == final and e["cut"] <= STRONG_MAX_CUT and float(e["conf"]) >= CLASS_CONF]
    run = ranked[1][0] if len(ranked) > 1 else None
    intact_win = any(e["cls"] == final and e["cut"] == 0 and float(e["conf"]) >= CLASS_CONF for e in evidence)
    intact_run = any(e["cls"] == run and e["cut"] == 0 and float(e["conf"]) >= CLASS_CONF for e in evidence)
    if s2 > AMBIG_RATIO * s1 and intact_win and not intact_run:   # 온전한 고신뢰 검출 우선: 2 위는 잘린 · 낮은 근거뿐
        status, reason = "confirmed", u"%s %.2f vs %s %.2f -> 온전한 고신뢰 검출 우선 (2 위는 잘림 · 낮은 conf 뿐)" % (
            final, s1, run, s2)
    elif s2 > AMBIG_RATIO * s1:
        status, reason = "conflict", u"%s %.2f vs %s %.2f (자세 %d개, 가중 점수)" % (final, s1, ranked[1][0], s2, len(by_view))
    elif not strong:
        status, reason = "weak", u"%s %.2f: 심하게 잘리지 않은 %.2f 이상 검출 없음" % (final, s1, CLASS_CONF)
    else:
        status, reason = "confirmed", u"%s %.2f (%.2f 이상 근거 %d개, 자세 %d개)" % (final, s1, CLASS_CONF, len(strong), len(by_view))
    return dict(final=final, status=status, scores=dict((k, round(v, 3)) for k, v in ranked), reason=reason)


def _ev_compact(evidence):
    return [[e["cls"], round(float(e["conf"]), 3), int(e["cut"]), str(e["view"]), str(e["shot"])] for e in evidence]


def _center_in(a, b):
    """작은 상자의 중심이 큰 상자 안"""
    sa, sb = (a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1])
    small, big = (a, b) if sa <= sb else (b, a)
    cx, cy = (small[0] + small[2]) / 2.0, (small[1] + small[3]) / 2.0
    return big[0] <= cx <= big[2] and big[1] <= cy <= big[3]


def same_box(d, e):
    """같은 장 안의 두 검출이 같은 물체인지: IoU >= DUP_IOU, 또는 한쪽이 잘렸고 IoU >= DUP_LOOSE_IOU + 중심 포함"""
    iou = _iou(d["box"], e["box"])
    if iou >= DUP_IOU:
        return True
    return (cut_level(d) > 0 or cut_level(e) > 0) and iou >= DUP_LOOSE_IOU and _center_in(d["box"], e["box"])


def _iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
    return ix * iy / u if u > 0 else 0.0


def _median(v):
    s = sorted(v)
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2.0


def vote_groups(shots):
    """한 자세 (같은 화면) 의 연속 관측 shots = [[det, ...], ...] -> 물체마다 하나 (L2 ~ L5 · 다중 관측 · 파지 직전 공용)
    det: dict(box, label, base, conf, x, y, h, edge, ...)  (다른 키는 대표 검출에서 그대로 이어받는다)
    - 묶기: 다른 장끼리는 bbox IoU >= FRAME_IOU. 같은 장 안에서는 IoU >= DUP_IOU (같은 물체의 이중 클래스) 만 같은 묶음
            -> 같은 장에 따로 잡힌 두 물체는 합쳐지지 않는다
    - 투표: 한 장마다 그 묶음에서 confidence 가 가장 높은 클래스에 1 표. 최다 득표 클래스, 동점이면 평균 confidence 가 높은 쪽
    - 좌표: 최종 클래스 검출 (장마다 하나) 중 잘리지 않은 것의 중앙값, 없으면 전체 중앙값
    - 클래스 이중 검출은 차단하지 않는다 (votes 로 보여 줌). stable = 사용한 좌표가 중앙값에서 STABLE_MM 안"""
    groups = []
    for si, dets in enumerate(shots):
        for d in sorted(dets, key=lambda e: -float(e["conf"])):
            best, bi = None, 0.0
            for g in groups:
                mine = [e for s, e in g if s == si]
                if mine:
                    iou = max(_iou(d["box"], e["box"]) for e in mine)
                    if not any(same_box(d, e) for e in mine):   # 같은 장: 같은 물체 (이중 클래스 · 잘린 상자) 만
                        continue
                else:
                    iou = max(_iou(d["box"], e["box"]) for s, e in g)
                    if iou < FRAME_IOU:
                        continue
                if iou > bi:
                    best, bi = g, iou
            if best is None:
                groups.append([(si, d)])
            else:
                best.append((si, d))
    out = []
    for g in groups:
        seen = sorted(set(s for s, _ in g))
        votes, confs = {}, {}
        for s in seen:
            top = max((e for t, e in g if t == s), key=lambda e: float(e["conf"]))
            votes[top["base"]] = votes.get(top["base"], 0) + 1
        for s, e in g:
            confs.setdefault(e["base"], []).append(float(e["conf"]))
        mean = dict((k, sum(v) / len(v)) for k, v in confs.items())
        ev = [dict(cls=e["base"], conf=float(e["conf"]), cut=cut_level(e), view=e.get("view", "same"), shot=s)
              for s, e in g]
        cd = class_decide(ev)                             # 온전 · 고신뢰 우선 가중 투표 (같은 자세 반복은 평균)
        final = cd["final"]
        per = {}
        for s, e in g:
            if e["base"] == final and (s not in per or float(e["conf"]) > float(per[s]["conf"])):
                per[s] = e
        good = [e for e in per.values() if not e.get("edge")]
        used = good or list(per.values())
        mx, my = _median([float(e["x"]) for e in used]), _median([float(e["y"]) for e in used])
        rep = min(used, key=lambda e: math.hypot(float(e["x"]) - mx, float(e["y"]) - my))
        labs = {}
        for e in per.values():
            labs.setdefault(e["label"], []).append(float(e["conf"]))
        label = max(labs, key=lambda k: (len(labs[k]), sum(labs[k]) / len(labs[k])))
        spread = max(math.hypot(float(e["x"]) - mx, float(e["y"]) - my) for e in used)
        out.append(dict(rep, label=label, name=label, base=final, x=mx, y=my, conf=round(mean[final], 3),
                        votes=votes, mean_conf=dict((k, round(v, 3)) for k, v in mean.items()), classes=sorted(votes),
                        n_shots=len(seen), shots=len(shots), n_used=len(used), intact=bool(good),
                        spread=round(spread, 1), stable=spread <= STABLE_MM, edge=0 if good else int(rep.get("edge", 0)),
                        class_status=cd["status"], class_scores=cd["scores"], class_reason=cd["reason"], evidence=ev,
                        cut=min(cut_level(e) for e in used)))
    return out


def _slack(d):
    """검출 하나의 좌표 흔들림 여유 (mm): 잘림 추정 오차의 절반 + 키 큰 물체 보정 (최대 25)"""
    e = 0.0
    if d.get("edge"):
        e += 0.5 * float(d.get("edge_err") or 20.0)
    if float(d.get("h") or 0.0) >= TALL_H:
        e += 8.0
    return min(e, 25.0)


def _tall_slack(d):
    return 8.0 if float(d.get("h") or 0.0) >= TALL_H else 0.0


def _det_evidence(d):
    """vote_groups 결과 하나의 근거 (자세 = s1, 장 = 회차 + 장 번호). 예전 로그처럼 evidence 가 없으면 대표 검출 하나로"""
    rnd = d.get("round", 1)
    if d.get("evidence"):
        return [dict(e, view=float(d["view"]), shot="%s-%s" % (rnd, e["shot"])) for e in d["evidence"]]
    return [dict(cls=d["base"], conf=float(d["conf"]), cut=cut_level(d), view=float(d["view"]), shot="%s-0" % rnd)]


def _subtype_vote(dets, best):
    """불량품 하위 종류 (defective item:ball 등) 를 여러 시점 · 회차 검출의 신뢰도 합으로 정한다 (unknown 은 표 없음).
    반환 (이름, {종류: 점수}). 불량품이 아니거나 표가 없으면 best 이름 그대로"""
    if not HM.is_defect(best["name"]):
        return best["name"], {}
    sc = {}
    for d in dets:
        n = d.get("name") or ""
        if HM.is_defect(n) and ":" in n and not n.endswith(":unknown"):
            sc[n] = sc.get(n, 0.0) + float(d.get("conf") or 0.5)
    if not sc:
        return best["name"], {}
    return max(sorted(sc), key=lambda k: sc[k]), dict((k, round(v, 2)) for k, v in sc.items())


def fuse(views, H, cam, a):
    """views: Scanner.scan 결과 (자세마다 이미 3 장 투표). 자세끼리 같은 물체를 합치고 득표를 더한다. 반환 dict(objects, coverage)"""
    for v in views:
        for d in v["dets"]:
            d["round"] = v.get("round", 1)
    recs = [dict(view=v["s1"], cid=ci, dets=[d], classes=sorted(d.get("votes") or {d["base"]: 1}), x=d["x"], y=d["y"],
                 slack=_slack(d), tall=_tall_slack(d), cut=cut_level(d)) for ci, v in enumerate(views) for d in v["dets"]]
    merges = {}                                           # 병합 근거 (root -> 목록)
    parent = list(range(len(recs)))
    members = [{i} for i in range(len(recs))]

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    pairs = []
    for i in range(len(recs)):
        for j in range(i + 1, len(recs)):
            if recs[i]["cid"] == recs[j]["cid"]:
                continue                                  # 같은 사진에 따로 잡힌 두 물체는 다른 물체
            same = bool(set(recs[i]["classes"]) & set(recs[j]["classes"]))
            dist = math.hypot(recs[i]["x"] - recs[j]["x"], recs[i]["y"] - recs[j]["y"])
            if same:
                gate = SAME_GATE_MM + recs[i]["slack"] + recs[j]["slack"]
            elif recs[i]["cut"] <= 1 and recs[j]["cut"] <= 1:   # 다른 클래스: 둘 다 심하게 잘리지 않았을 때만, 잘림 여유 없이
                gate = DIFF_GATE_MM + recs[i]["tall"] + recs[j]["tall"]
            else:
                continue                                  # 심하게 잘린 검출 좌표는 부정확 -> 다른 클래스와 거리만으로 합치지 않음
            if dist <= gate:
                pairs.append((dist, i, j, gate, same))
    for dist, i, j, gate, same in sorted(pairs):
        ri, rj = find(i), find(j)
        if ri == rj:
            continue
        vi = set(recs[k]["cid"] for k in members[ri])
        vj = set(recs[k]["cid"] for k in members[rj])
        if vi & vj:
            continue                                      # 합치면 한 사진에 두 개 -> 다른 물체
        parent[rj] = ri
        members[ri] |= members[rj]
        merges.setdefault(ri, []).extend(merges.pop(rj, []))
        merges[ri].append(u"%s %s(%s) + %s %s(%s): %.0f mm <= %.0f (%s)" % (
            view_name(recs[i]["view"]), recs[i]["dets"][0]["base"], (u"온전", u"가벼운 잘림", u"심한 잘림")[recs[i]["cut"]],
            view_name(recs[j]["view"]), recs[j]["dets"][0]["base"], (u"온전", u"가벼운 잘림", u"심한 잘림")[recs[j]["cut"]],
            dist, gate, u"같은 클래스" if same else u"다른 클래스"))
    # 2 차 병합: 같은 최종 클래스 무리가 MERGE2_MM 안에 있고 한 사진에 함께 찍힌 적이 없으면 같은 물체 (잘림 · 자세 차이로 갈라진 것)
    while True:
        roots = sorted(set(find(i) for i in range(len(recs))))
        info = {}
        for r0 in roots:
            ms = [recs[k] for k in members[r0]]
            top = class_decide([e for m in ms for e in _det_evidence(m["dets"][0])])["final"]
            info[r0] = (top, _median([m["x"] for m in ms]), _median([m["y"] for m in ms]), set(m["view"] for m in ms))
        cand = []
        for ai, r1 in enumerate(roots):
            for r2 in roots[ai + 1:]:
                t1, x1, y1, c1 = info[r1]
                t2, x2, y2, c2 = info[r2]
                d12 = math.hypot(x1 - x2, y1 - y2)
                if t1 == t2 and not (c1 & c2) and d12 <= MERGE2_MM:   # 같은 자세에서 따로 보였으면 별개 물체
                    cand.append((d12, r1, r2))
        if not cand:
            break
        d12, r1, r2 = min(cand)
        parent[r2] = r1
        members[r1] |= members[r2]
        merges.setdefault(r1, []).extend(merges.pop(r2, []))
        merges[r1].append(u"2차 병합 %s: %.0f mm <= %.0f (서로 다른 자세에서만 관측)" % (info[r1][0], d12, MERGE2_MM))
    clusters = {}
    for i in range(len(recs)):
        clusters.setdefault(find(i), []).append(recs[i])
    root_of = dict((id(r), find(i)) for i, r in enumerate(recs))
    # 중복 등록 정리: 심하게 잘린 검출만 있는 무리가 온전한 좌표를 가진 무리의 DUP_GATE_MM 안에 있고, 같은 사진에서 따로
    # (겹치지 않게) 잡힌 적이 없으면 그 물체의 잘린 조각 -> 흡수 (클래스 표 · 좌표에는 넣지 않고 근거만 기록).
    # 같은 사진에 겹치지 않는 상자로 따로 잡혔으면 실제 별개 물체로 남긴다
    def _cuts(rs):
        return [cut_level(r["dets"][0]) for r in rs]

    def _mxy(rs):
        return _median([r["x"] for r in rs]), _median([r["y"] for r in rs])
    anchors = [k for k, rs in clusters.items() if min(_cuts(rs)) <= 1]
    frags, distinct, uncertain = {}, {}, {}
    for k in [k for k, rs in clusters.items() if min(_cuts(rs)) >= 2]:
        rs = clusters[k]
        kx, ky = _mxy(rs)
        best = None
        for a_ in anchors:
            ra = clusters[a_]
            ax, ay = _mxy(ra)
            dd = math.hypot(kx - ax, ky - ay)
            if dd > DUP_GATE_MM:
                continue
            shared = [(p, q) for p in rs for q in ra if p["cid"] == q["cid"]]
            if any(not same_box(p["dets"][0], q["dets"][0]) for p, q in shared):
                distinct.setdefault(k, []).append(u"(%.0f, %.0f) 와 같은 사진에 따로 검출 -> 별개 물체" % (ax, ay))
                continue
            if best is None or dd < best[0]:
                best = (dd, a_, len(shared))
        if best and best[2] > 0:                          # 같은 사진에서 겹쳐 잡힌 근거 -> 같은 물체 조각 (흡수)
            frags.setdefault(best[1], []).append(u"%s 심한 잘림 %d건 (%s) %.0f mm 거리, 같은 사진 겹침 %d -> 같은 물체 조각" % (
                u"/".join(sorted(set(r["dets"][0]["base"] for r in rs))), len(rs),
                u"/".join(sorted(set(view_name(r["view"]) for r in rs))), best[0], best[2]))
            del clusters[k]
        elif best:                                        # 거리만 가까움 (같은 사진 근거 없음): 지우지 않고 '불확실 중복'
            uncertain[k] = u"(%.0f mm 안 물체의 조각일 수 있음 - 같은 사진 근거 없음)" % best[0]

    polys = {v["s1"]: footprint(H, cam, v["s1"]) for v in views}
    objects = []
    for rs in clusters.values():
        obs = [d for r in rs for d in r["dets"]]
        votes, csum, cn = {}, {}, {}
        for d in obs:
            for k, n in (d.get("votes") or {d["base"]: 1}).items():
                votes[k] = votes.get(k, 0) + n
            for k, c in (d.get("mean_conf") or {d["base"]: d["conf"]}).items():
                csum[k] = csum.get(k, 0.0) + float(c)
                cn[k] = cn.get(k, 0) + 1
        mean = dict((k, csum[k] / cn[k]) for k in csum)
        ev = [e for d in obs for e in _det_evidence(d)]
        cd = class_decide(ev)                             # 자세마다 영향력 1, 온전 · 고신뢰 우선
        final = cd["final"]
        fo = [d for d in obs if d["base"] == final] or obs
        good0 = [d for d in fo if cut_level(d) == 0]
        good = good0 or [d for d in fo if cut_level(d) == 1]
        used = good or fo                                 # 좌표: 온전 > 가벼운 잘림 (심한 잘림만 있으면 아래에서 파지 보류)
        mx, my = _median([d["x"] for d in used]), _median([d["y"] for d in used])
        best = sorted(used, key=lambda d: (not d["stable"], abs(d["view"] - LOOK_S1) > 0.5, -d["conf"]))[0]
        sub_name, sub_votes = _subtype_vote(fo, best)              # 불량 세부 종류: 모든 시점 투표 (잘린 한 장이 뒤집지 못함)
        if sub_name != best["name"]:
            best = dict(best, name=sub_name, h=float(HM.params_for(sub_name, a)["h"]))     # 종류가 바뀌면 높이 · 파라미터도 그 종류로
        seen = sorted(set(r["view"] for r in rs), reverse=True)
        expected = [s for s, p in polys.items() if in_poly(p, mx, my, OBJ_R)]
        missed = sorted(set(expected) - set(seen), reverse=True)
        spread = max([math.hypot(d["x"] - mx, d["y"] - my) for d in used] or [0.0])
        block, warn = [], []                              # warn: 참고 정보 (파지를 막지 않음)
        if abs(best["view"] - LOOK_S1) > 0.5:
            warn.append(u"회전 관측 좌표 (%s) - 파지 직전 그 자세에서 다시 재검출" % view_name(best["view"]))
        if not good:
            warn.append(u"화면 가장자리 잘림 (%s, %s%s)" % (view_name(best["view"]), "/".join(best.get("edge_sides") or ["?"]),
                                                      (u", 추정 오차 %.0f mm" % best["edge_err"]) if best.get("edge_err") else u""))
        if len(votes) > 1:
            warn.append(u"클래스 이중 검출 -> 투표 (%s)" % u" · ".join("%s %d" % kv for kv in sorted(votes.items(), key=lambda kv: -kv[1])))
        if best["name"].endswith(":unknown"):
            block.append(u"불량 세부 종류 불명 (파지값 없음)")
        hold = []                                         # 파지 직전 실행기가 다른 자세의 온전한 검출로 자동 재확인
        if cd["status"] == "conflict":
            hold.append(u"클래스 충돌: " + cd["reason"])
        elif cd["status"] == "weak":
            hold.append(u"클래스 근거 부족: " + cd["reason"])
        if not good:                                      # 잘림은 보류 사유가 아님 (경고는 위 warn 에 이미 기록)
            warn.append(u"심하게 잘린 좌표만 있음 (귀퉁이) - 파지 직전 재검출 좌표 사용")
        unc = uncertain.get(root_of[id(rs[0])])
        if unc:                                           # 불확실 중복: 수량 · 파지 제외, 장애물로는 유지 (실행기는 LOOK 관측으로 장애물 지도)
            block.append(u"불확실 중복 " + unc)
        if good and spread > 40.0:                        # 온전한 좌표끼리도 4 cm 넘게 다르면 위치를 정할 수 없음
            block.append(u"위치 불안정 (온전한 관측 간 %.0f mm 차이)" % spread)
        elif spread > 40.0:
            warn.append(u"잘린 관측 좌표 편차 %.0f mm (중앙값 사용)" % spread)
        if not best["roi_ok"]:
            block.append(u"ROI 확인 불가 (회전 관측)")
        objects.append(dict(name=best["name"], final=final, classes=sorted(votes), votes=votes,
                            mean_conf=dict((k, round(v, 3)) for k, v in mean.items()),
                            x=round(mx, 1), y=round(my, 1), h=best["h"], conf=round(mean[final], 3),
                            rep_view=view_name(best["view"]), rep_s1=best["view"],
                            views=[view_name(s) for s in seen], n_obs=len(obs),
                            rounds=sorted(set(int(d.get("round", 1)) for d in obs)),
                            n_views=len(seen), edge=not good0, edge_any=any(d["edge"] for d in obs), stable=best["stable"],
                            ambiguous=cd["status"] == "conflict", class_split=len(votes) > 1, spread_mm=round(spread, 1),
                            missed_views=[view_name(s) for s in missed], graspable=not block, block=block, warn=warn,
                            class_status=cd["status"], class_scores=cd["scores"], class_reason=cd["reason"],
                            evidence=_ev_compact(ev), merge=merges.get(root_of[id(rs[0])], []),
                            hold=bool(hold), hold_reason=hold, dup_fragments=frags.get(root_of[id(rs[0])], []),
                            distinct_note=distinct.get(root_of[id(rs[0])], []),
                            countable=not unc, uncertain_dup=bool(unc)))
    objects.sort(key=lambda o: (-o["y"], o["x"]))         # 왼쪽 (+y) 부터
    for i, o in enumerate(objects):
        o["id"] = i
    return dict(objects=objects, coverage=coverage(views, polys, objects, a))


def coverage(views, polys, objects, a):
    """집을 수 있는 바닥 격자: 0 관측 못 함 / 1 관측함 (물체 없음) / 2 물체 근처"""
    ws = workspace(a)
    cells, n_obs, n_full = [], 0, 0
    for x, y in ws:
        seen = any(in_poly(p, x, y) for p in polys.values())
        full = any(in_poly(p, x, y, OBJ_R) for p in polys.values())
        near = any(math.hypot(x - o["x"], y - o["y"]) < OBJ_R for o in objects)
        code = 0 if not seen else (2 if near else 1)
        n_obs += seen
        n_full += full
        cells.append([int(x), int(y), code])
    n = max(1, len(ws))
    cell = GRID * GRID / 100.0
    return dict(views=[view_name(s) for s in sorted(polys, reverse=True)], grid=GRID, cells=cells,
                polys={view_name(s): [[round(float(u), 1), round(float(v), 1)] for u, v in p] for s, p in polys.items()},
                observed_pct=round(100.0 * n_obs / n, 1), full_pct=round(100.0 * n_full / n, 1),
                observed_cm2=round(n_obs * cell), unobserved_cm2=round((n - n_obs) * cell), workspace_cm2=round(n * cell),
                note=u"집을 수 있는 바닥 중 %.0f%% 만 관측 (물체 전체가 들어오는 곳 %.0f%%). 관측 못 한 곳에 물체가 있을 수 있음"
                     % (100.0 * n_obs / n, 100.0 * n_full / n))


def scene_for_planner(objects):
    """Gemini 에 보낼 통합 장면. 다중 관측이므로 영상은 보내지 않는다 (LOOK 한 장과 범위가 달라 혼동)"""
    out = []
    for o in objects:
        e = {"id": o["id"], "name": o["name"], "x": round(o["x"]), "y": round(o["y"]), "conf": round(o["conf"], 2),
             "seen_in": o["views"]}
        if o["edge"]:
            e["edge_cut"] = True
        if not o["graspable"]:
            e["graspable"] = False
        if o.get("hold"):
            e["hold"] = True                              # 클래스 · 좌표 재확인 필요 (실행기가 파지 전에 확인)
        if o.get("countable") is False:
            e["uncertain"] = True                         # 같은 물체의 중복일 수 있음 - 수량에 세지 말 것
        out.append(e)
    return out


def from_rot_verify(path):
    """tools/rot_verify capture --yolo 결과 (json) -> Scanner.scan 과 같은 모양 (오프라인 시험용)"""
    import glob
    import json
    import os
    views, seen = [], set()
    for f in sorted(glob.glob(os.path.join(path, "0*.json"))):
        r = json.load(open(f))
        s1 = float(r["pose"][0])
        if s1 in seen:
            continue
        seen.add(s1)
        dets = []
        for i, o in enumerate(r.get("objects", [])):
            b = o["box"]
            dets.append(dict(view=s1, vname=view_name(s1), idx=i, name=o["name"], base=RC.base_name(o["name"]),
                             conf=o["conf"], x=o["x"], y=o["y"], h=o.get("h", 0.0), edge=o.get("edge", 0), stable=True,
                             edge_severe=bool(o.get("edge", 0)), label=o["name"], votes={RC.base_name(o["name"]): 1},
                             mean_conf={RC.base_name(o["name"]): o["conf"]}, n_shots=1, spread=0.0,
                             box=b, cdist=math.hypot((b[0] + b[2]) / 2 - IMG_W / 2.0, (b[1] + b[3]) / 2 - IMG_H / 2.0),
                             roi_ok=True))
        views.append(dict(s1=s1, name=view_name(s1), dets=dets, jpeg=None, t_capture=0.0))
    return views
