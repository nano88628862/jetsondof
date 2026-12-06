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
    - 회전 관측 좌표는 실제 파지에 쓰지 않는다 (ROT_GRASP_VALIDATED = False). 파지는 LOOK 좌표 + 기존 재검출만

통합 (fuse)
    - 한 관측 안의 두 검출이 거의 같은 상자 (IoU >= DUP_IOU) 인데 클래스가 다르면 한 물체 + 클래스 모호 (예: 건전지 / 지우개)
    - 다른 관측끼리만 합친다. 같은 관측의 두 검출은 서로 다른 물체이므로 절대 합치지 않는다 (가까운 같은 종류 두 개 보호)
    - 거리 기준: 같은 종류 SAME_GATE_MM, 다른 종류 DIFF_GATE_MM (합치되 클래스 모호 표시)
    - 대표 좌표: 잘리지 않은 검출 > 두 프레임 안정 > LOOK > 신뢰도
    - 관측 범위: 실제로 찍은 자세의 화면 네 귀퉁이 -> 바닥 다각형. 집을 수 있는 바닥 격자를 '관측함 / 관측 못 함' 으로 나눈다
"""
from __future__ import print_function

import math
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
DUP_IOU = 0.6
EDGE_PX = 3
OBJ_R = 25.0
SWEEP_Z = 150.0              # 이 높이 아래를 지나는 팔 점만 물체와 부딪힐 수 있다 (비타500 128 mm + 여유)
SWEEP_MARGIN = 20.0
ROT_GRASP_VALIDATED = False  # 전체 허용 스위치는 계속 끔. 대신 아래 검증 기록 + 웹 '회전 좌표 파지 시험' 으로만 허용
GRID = 10.0
IMG_W, IMG_H = 640, 480
VALIDATION_FILE = "rot_grasp_validation.json"   # tools/rot_grasp_check.py summary --write 만 만든다 (손으로 쓰지 말 것)
ROT_TRIAL_MAX_STEPS = 1                          # 시험 모드: 단일 명령 · 물체 하나만


def rot_validation():
    """검증 기록 (없으면 {}). {"views": {"110": {"passed": bool, "classes": [...], ...}}, "criteria": ...}"""
    import io
    import json
    import os
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), VALIDATION_FILE)
    try:
        with io.open(path, encoding="utf-8") as f:
            return json.load(f)
    except (IOError, ValueError):
        return {}


def rot_view_status(s1, cls=None):
    """(통과 여부, 설명). 그 회전 자세 (그리고 클래스) 가 그리퍼 접근 · 좌표 오차 검증을 통과했는지"""
    v = (rot_validation().get("views") or {}).get("%d" % int(round(float(s1))))
    if not v:
        return False, u"%s 회전 좌표 검증 기록 없음" % view_name(s1)
    if not v.get("passed"):
        return False, u"%s 회전 좌표 검증 미통과 (%s)" % (view_name(s1), v.get("reason", ""))
    if cls is not None and cls not in (v.get("classes") or []):
        return False, u"%s 검증은 %s 로만 통과 (대상 %s)" % (view_name(s1), ", ".join(v.get("classes") or []), cls)
    return True, u"%s 회전 좌표 검증 통과 (%s, 최대 오차 %s mm)" % (view_name(s1), v.get("date", ""), v.get("max_err_mm"))


class ScanStop(Exception):
    pass


class ScanAbort(Exception):
    pass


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

    def goto(self, s1, known, observed):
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
        ok, why, note = sweep_check(cur, target, known, observed)
        if not ok:
            raise ScanAbort(why)
        if note and not self.sweep_ok:
            raise ScanAbort(note + u" -> 웹에서 '회전 경로 확인' 을 체크해야 회전합니다")
        self.report(u"회전 %s (서보 1: %.0f -> %.0f)" % (view_name(s1), cur[0], s1), angle=s1)
        self.c["arm"].move_pose(target)                       # dofbot_arm 안전 계층 (_send)
        time.sleep(SETTLE)
        s = self.current()
        if s is None or abs(s[0] - s1) > POSE_TOL or not self.family_ok(s):
            raise ScanAbort(u"회전 뒤 자세 확인 실패: 명령 %s, 실제 %s" % (target, s))
        return s

    def capture(self, s1):
        """두 프레임 관측 -> 로봇 좌표 검출 목록 (두 번째 프레임 기준, 첫 프레임과 비교해 안정 여부)"""
        import vision as Vi
        c = self.c
        t0 = time.time()
        frames = []
        for k in range(2):
            img = Vi.fresh_frame(c["cap"], 5)
            if img is None:
                raise ScanAbort(u"카메라 프레임 없음 (%s)" % view_name(s1))
            rows, out = HM.detect_view(img, c["det"], c["classes"], c["H"], c["cam"], c["a"], rot_of(s1),
                                       "[%s] " % view_name(s1))
            frames.append((rows, out))
        (r1, _), (r2, out) = frames
        dets = []
        for i, (d, label, p, x, y, info) in enumerate(r2):
            prev = [math.hypot(x - q[3], y - q[4]) for q in r1 if RC.base_name(q[1]) == RC.base_name(label)]
            u, v = d.center
            dets.append(dict(view=float(s1), vname=view_name(s1), idx=i, name=label, base=RC.base_name(label),
                             conf=round(float(d.conf), 3), x=float(x), y=float(y), h=float(p["h"]),
                             edge=int(info.get("edge", 0)), stable=bool(prev) and min(prev) <= STABLE_MM,
                             box=[round(float(b), 1) for b in d.box[:4]], cdist=math.hypot(u - IMG_W / 2.0, v - IMG_H / 2.0),
                             roi_ok=(RC.ROI is None or abs(s1 - LOOK_S1) < 0.5)))
        cv2.putText(out, "%s  s1=%g" % (view_name(s1), s1), (8, IMG_H - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (255, 0, 255), 2)
        ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 80])
        return dict(s1=float(s1), name=view_name(s1), dets=dets, jpeg=buf.tobytes() if ok else None,
                    t_capture=round(time.time() - t0, 2))

    def scan(self, seq, known=()):
        """seq 의 각 각도로 돌며 처음 가는 각도마다 관측. 반환 (views, 바닥 다각형 목록).
        정지 · 중단은 예외 (부분 결과는 self.partial)"""
        self.partial = []
        observed = []
        done = set()
        known = list(known)
        for s1 in seq:
            if self.stop is not None and self.stop.is_set():
                raise ScanStop()
            t0 = time.time()
            self.goto(s1, known + [dict(x=d["x"], y=d["y"], h=d["h"], name=d["name"]) for v in self.partial
                                   for d in v["dets"]], observed)
            t_move = time.time() - t0
            if s1 in done:
                continue
            self.report(u"촬영 %s" % view_name(s1), angle=s1)
            v = self.capture(s1)
            v["t_move"] = round(t_move, 2)
            v["t_total"] = round(time.time() - t0, 2)
            self.partial.append(v)
            observed.append(footprint(self.c["H"], self.c["cam"], s1))
            done.add(s1)
            self.report(u"%s 검출 %d개 (%.1fs)" % (view_name(s1), len(v["dets"]), v["t_total"]), angle=s1, view=v)
        return self.partial


# ================================================================ 통합
def _iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
    return ix * iy / u if u > 0 else 0.0


def _view_groups(dets):
    """한 관측 안: 거의 같은 상자 (IoU >= DUP_IOU) 인 다른 클래스 검출을 한 무리로 (같은 물체의 클래스 모호)"""
    groups = []
    for d in sorted(dets, key=lambda d: -d["conf"]):
        for g in groups:
            if any(_iou(d["box"], e["box"]) >= DUP_IOU and d["base"] != e["base"] for e in g):
                g.append(d)
                break
        else:
            groups.append([d])
    return groups


def fuse(views, H, cam, a):
    """views: Scanner.scan 결과. 반환 dict(objects, coverage)"""
    recs = []                                             # 관측별 무리 (한 무리 = 한 관측에서 본 물체 하나)
    for v in views:
        for g in _view_groups(v["dets"]):
            top = g[0]
            recs.append(dict(view=v["s1"], dets=g, classes=sorted(set(d["base"] for d in g)), x=top["x"], y=top["y"]))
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
            if recs[i]["view"] == recs[j]["view"]:
                continue                                  # 같은 관측의 두 물체는 다른 물체
            same = bool(set(recs[i]["classes"]) & set(recs[j]["classes"]))
            dist = math.hypot(recs[i]["x"] - recs[j]["x"], recs[i]["y"] - recs[j]["y"])
            if dist <= (SAME_GATE_MM if same else DIFF_GATE_MM):
                pairs.append((dist, i, j))
    for dist, i, j in sorted(pairs):
        ri, rj = find(i), find(j)
        if ri == rj:
            continue
        vi = set(recs[k]["view"] for k in members[ri])
        vj = set(recs[k]["view"] for k in members[rj])
        if vi & vj:
            continue                                      # 합치면 한 관측에서 두 개 -> 다른 물체
        parent[rj] = ri
        members[ri] |= members[rj]
    clusters = {}
    for i in range(len(recs)):
        clusters.setdefault(find(i), []).append(recs[i])

    polys = {v["s1"]: footprint(H, cam, v["s1"]) for v in views}
    objects = []
    for rs in clusters.values():
        obs = [d for r in rs for d in r["dets"]]
        classes = sorted(set(d["base"] for d in obs))
        best = sorted(obs, key=lambda d: (d["edge"] > 0, not d["stable"], abs(d["view"] - LOOK_S1) > 0.5, -d["conf"]))[0]
        name = best["name"] if len(classes) == 1 else u"ambiguous:" + "|".join(classes)
        seen = sorted(set(r["view"] for r in rs), reverse=True)
        expected = [s for s, p in polys.items() if in_poly(p, best["x"], best["y"], OBJ_R)]
        missed = sorted(set(expected) - set(seen), reverse=True)
        spread = max([math.hypot(d["x"] - e["x"], d["y"] - e["y"]) for d in obs for e in obs] or [0.0])
        block = []
        if abs(best["view"] - LOOK_S1) > 0.5 and not ROT_GRASP_VALIDATED:
            ok_v, txt = rot_view_status(best["view"], classes[0] if len(classes) == 1 else None)
            block.append(u"회전 관측 좌표 (%s) - %s" % (view_name(best["view"]),
                                                   (u"검증 통과: 웹 '회전 좌표 파지 시험' 에서만 허용" if ok_v
                                                    else u"절대 파지 정확도 검증 전 (" + txt + ")")))
        if best["edge"]:
            block.append(u"화면 가장자리 잘림 (%s)" % view_name(best["view"]))
        if len(classes) > 1:
            block.append(u"클래스 모호 (%s)" % " / ".join(classes))
        if not best["stable"]:
            block.append(u"두 프레임 위치 불안정")
        if not best["roi_ok"]:
            block.append(u"ROI 확인 불가 (회전 관측)")
        objects.append(dict(name=name, classes=classes, x=round(best["x"], 1), y=round(best["y"], 1), h=best["h"],
                            conf=best["conf"], rep_view=view_name(best["view"]), rep_s1=best["view"],
                            views=[view_name(s) for s in seen], n_obs=len(obs), n_views=len(seen),
                            edge=bool(best["edge"]), edge_any=any(d["edge"] for d in obs), stable=best["stable"],
                            ambiguous=len(classes) > 1, spread_mm=round(spread, 1),
                            missed_views=[view_name(s) for s in missed], graspable=not block, block=block))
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
                             box=b, cdist=math.hypot((b[0] + b[2]) / 2 - IMG_W / 2.0, (b[1] + b[3]) / 2 - IMG_H / 2.0),
                             roi_ok=True))
        views.append(dict(s1=s1, name=view_name(s1), dets=dets, jpeg=None, t_capture=0.0))
    return views
