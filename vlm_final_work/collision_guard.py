# -*- coding: utf-8 -*-
"""L2~L5 공통 다중 물체 충돌 회피 (계산만 - 모터 명령 없음)

robot_executor.Executor.grasp 의 '사전 점검' 단계에서 쓴다. 기존 흐름은 그대로:
    seq_pick / seq_place 를 기록 전용 팔 (ArmProxy motion=False) 로 돌려 서보 순서를 얻고
    check_prims (서보 범위 · 구간별 작업대 높이 · 베이스 기둥) 로 검사한다.
여기서 더하는 것:
    1. 장애물 지도: 같은 관측(rows)의 다른 물체를 수직 원기둥 (x, y, 반지름, 높이) 으로.
       반지름 = make_zone_map.SIZE (위에서 본 최대 폭 실측) / 2, 높이 = max(SIZE 높이, 파지 파라미터 h)
       + 좌표 오차 COORD_ERR_MM. 치수가 확인되지 않은 클래스는 '가장 큰 후보' 로 보수적으로 잡고 로그에 남긴다
    2. 충돌 검사: 서보 순서의 모든 구간을 SEG_STEPS 로 보간 (관절 보간 = 실제 서보 동시 이동과 같은 꼴) 하며
       팔 링크 · 그리퍼 축 · 카메라 (view_planner._arm_points) 와 장애물 원기둥 사이 거리 >= ARM_R + COORD_ERR_MM,
       쥔 뒤 구간은 쥔 물체 (원기둥, 바닥 = 끝 높이 - 쥐던 끝 높이) 와 장애물의 겹침도 검사
    3. 경로 후보: 기존 경로 / LOOK 위로 먼저 상승 / 이동 높이 상향 / 좌 · 우 우회 경유점 (+ 조합)
       -> 기존 check_prims 와 충돌 검사를 모두 통과한 후보 중 관절 이동량 + 경유점 벌점이 가장 작은 것
    4. 안전 경로가 없으면 CollisionBlocked (ExecAbort) -> 모터 명령 없이 그 물체를 건너뛴다 (무리하게 실행하지 않음)
로그: log/collision_plan.jsonl (장애물, 후보, 거부 이유, 선택)

검증할 수 없는 것 (형상 · 센서 한계)
    - 팔 링크 · 그리퍼의 실제 두께 · 손가락 벌림 폭: 기존 view_planner.CLEARANCE (25 mm) 를 반지름으로 씀 (실측 아님)
    - 카메라에 안 보이는 물체 (ROI 밖 · 가림): 기존 HM.TRAVEL_CLEAR_MIN 최소 이동 높이에만 의존
    - 박스 벽 치수: 기록 없음 -> BOX_WALL 이 None 이면 벽 검사 생략 (로그에 명시)
    - 쥔 물체의 미끄러짐 · 흔들림, 서보 보간의 실제 궤적 오차
"""
from __future__ import print_function

import ast
import io
import json
import math
import os
import time

import numpy as np

import dofbot_kin as K
import homography_move as HM
import view_planner as V

HERE = os.path.dirname(os.path.abspath(__file__))
LOG = os.path.join(HERE, "log", "collision_plan.jsonl")
COORD_ERR_MM = 8.0           # 좌표 오차 여유: rot_verify 실측 최대 5 mm, H 보정판 확인 2~8 mm (2026-12-07)
ARM_R = V.CLEARANCE          # 팔 · 그리퍼 축에서의 여유 반지름 (기존 view_planner 값, 실측 아님)
HELD_GAP_MM = 10.0           # 쥔 물체와 장애물 사이 최소 간격
SEG_STEPS = 20               # 구간 보간 최소 단계
SEG_STEP_DEG = 2.5           # 적응형: 관절 최대 이동량 / 단계 <= 이 값 (큰 이동에서 중간 충돌을 놓치지 않게)
SEG_MAX = 120                # 단계 상한 (계산 시간)
MATCH_MM = 30.0              # 다른 관측에서 본 같은 대상: 같은 종류 · 이 거리 안 가장 가까운 1 개만 대응
TUNABLE = ("ARM_R", "COORD_ERR_MM", "HELD_GAP_MM", "SEG_STEP_DEG", "RAISE_MM", "SIDE_MM", "PLAN_BUDGET_S", "MATCH_MM")
COLLISION_CFG = os.path.join(HERE, "collision_config.json")


def load_cfg(path=COLLISION_CFG):
    """조정 가능한 판정 기준 (실측 전 가정값) 만 collision_config.json 으로 덮어쓴다.
    물리 한계 (view_planner Z_MIN · BASE_R, 서보 범위) 는 여기서 바꾸지 않는다. 반환 적용한 값"""
    try:
        with io.open(path, encoding="utf-8") as f:
            cfg = json.load(f)
    except (IOError, OSError, ValueError):
        return {}
    used = {}
    for k in TUNABLE:
        if k in cfg:
            globals()[k] = used[k] = float(cfg[k])
    return used
SAME_MM = 20.0               # 대상과 이 거리 안의 검출은 대상 자신 (robot_executor.DONE_MM 과 같음)
RAISE_MM = 40.0              # '이동 높이 상향' 후보: 이만큼 더 높이 (팔이 갈 수 있는 만큼)
SIDE_MM = 50.0               # '좌 · 우 우회' 후보: 경로 가운데에서 반지름 방향으로 이만큼 비킨 경유점
WAYPOINT_COST = 15.0         # 경유점 하나당 벌점 (도 단위 관절 이동량과 같은 척도)
PLAN_BUDGET_S = 6.0          # 후보 평가 시간 상한 (180 초 작업 제한 안에서)
CUT_EXTRA_MM = 20.0          # 심하게 잘린 검출 좌표의 장애물 반경 추가 (multi_view edge_err 수준)
BOX_FILE = os.path.join(HERE, "box_config.json")


def load_boxes(path=BOX_FILE):
    """box_config.json -> {이름: dict(cx, cy, hx, hy, h)} (베이스 mm: 중심, 바깥 반폭, 벽 높이). 값이 null 이면 그 박스는 검사 생략"""
    try:
        with io.open(path, encoding="utf-8") as f:
            d = json.load(f)
    except (IOError, OSError, ValueError):
        return None
    out = {}
    for k, v in (d.get("boxes") or {}).items():
        if isinstance(v, dict) and all(isinstance(v.get(q), (int, float)) for q in ("cx", "cy", "hx", "hy", "h")):
            out[k] = dict((q, float(v[q])) for q in ("cx", "cy", "hx", "hy", "h"))
    return out or None


BOX_WALL = load_boxes()
CFG_USED = load_cfg()      # None = 치수 미확인 -> 벽 검사 생략 (로그에 명시)


def _wall_dist(px, py, b):
    """점들 (px, py) 와 박스 벽 (직사각형 둘레) 사이 수평 거리"""
    dx = np.abs(px - b["cx"]) - b["hx"]
    dy = np.abs(py - b["cy"]) - b["hy"]
    outside = np.hypot(np.maximum(dx, 0.0), np.maximum(dy, 0.0))
    inside = np.minimum(-dx, -dy)                      # 안쪽에서는 가장 가까운 벽까지
    return np.where((dx <= 0) & (dy <= 0), inside, outside)


# ---------------------------------------------------------------- 물체 치수 (make_zone_map.SIZE 를 import 없이 읽음)
def _load_size():
    """make_zone_map 은 import 하면 dofbot_arm (I2C) 이 열리므로 소스에서 SIZE 표만 읽는다"""
    try:
        with io.open(os.path.join(HERE, "make_zone_map.py"), encoding="utf-8") as f:
            tree = ast.parse(f.read())
        for n in tree.body:
            if isinstance(n, ast.Assign) and any(getattr(t, "id", None) == "SIZE" for t in n.targets):
                return {k: tuple(float(x) for x in v) for k, v in ast.literal_eval(n.value).items()}
    except Exception as e:                                 # 표를 못 읽으면 모든 물체를 '치수 미확인' 으로
        print("[충돌] make_zone_map.SIZE 읽기 실패: %s" % e)
    return {}


SIZE = _load_size()


def obj_size(label, p):
    """(반지름, 높이, 근거). 확인되지 않은 치수는 같은 계열의 가장 큰 값 (보수적) 으로"""
    hp = float((p or {}).get("h") or 0.0)
    if label in SIZE:
        w, h = SIZE[label]
        return w / 2.0, max(h, hp), "실측 SIZE"
    if ":" in label:
        par = HM.DEFECT_PARENT.get(label.split(":", 1)[1])
        if par in SIZE:
            w, h = SIZE[par]
            return w / 2.0, max(h, hp), "짝 정상품 %s 치수" % par
    if HM.is_defect(label):                                 # 하위 종류 불명 불량품: 불량 계열 · 짝 정상품 중 가장 큰 것
        fam = [v for k, v in SIZE.items() if HM.is_defect(k) or k in HM.DEFECT_PARENT.values()]
    else:                                                   # 모르는 클래스: 전체 중 가장 큰 것
        fam = list(SIZE.values())
    if not fam:
        fam = list(SIZE.values()) or [(60.0, 130.0)]
    w = max(v[0] for v in fam)
    h = max([v[1] for v in fam] + [hp])
    return w / 2.0, h, "치수 미확인 -> 보수적 (가장 큰 후보 폭 %.0f, 높이 %.0f)" % (w, h)


def _base(label):
    return (label or "").split(":")[0]


def _src(r):
    info = r[5] if len(r) > 5 and isinstance(r[5], dict) else {}
    return info.get("src", "look")


def obstacles(rows, target, exclude_xy=()):
    """관측 rows -> 장애물 목록. 대상 자신만 뺀다 (객체 대응 기반):
      - 같은 행 · 같은 검출 객체 · 1 mm 안 같은 종류 = 대상 자신
      - 대상과 다른 관측 (info["src"]: look / rot) 에서 본 같은 대상은 그 관측마다 같은 종류 · MATCH_MM 안 가장 가까운 1 개만
    거리만으로 (예: 20 mm 안) 다른 실제 물체를 지우지 않는다. exclude_xy 는 호환용 (쓰지 않음)"""
    tx, ty, tb = float(target[3]), float(target[4]), _base(target[1])
    me = set()
    for i, r in enumerate(rows or []):
        if r is target or (r[0] is not None and r[0] is target[0]) or \
                (_base(r[1]) == tb and math.hypot(float(r[3]) - tx, float(r[4]) - ty) <= 1.0):
            me.add(i)
    tsrc = set(_src(rows[i]) for i in me) or {_src(target)}
    best = {}
    for i, r in enumerate(rows or []):
        if i in me or _src(r) in tsrc or _base(r[1]) != tb:
            continue
        d = math.hypot(float(r[3]) - tx, float(r[4]) - ty)
        if d <= MATCH_MM and (_src(r) not in best or d < best[_src(r)][0]):
            best[_src(r)] = (d, i)
    me |= set(i for _d, i in best.values())
    out = []
    for i, r in enumerate(rows or []):
        if i in me:
            continue
        x, y = float(r[3]), float(r[4])
        rad, h, src = obj_size(r[1], r[2])
        info = r[5] if len(r) > 5 and isinstance(r[5], dict) else {}
        if int(info.get("cut") or 0) >= 2:                  # 심하게 잘린 좌표는 부정확 -> 장애물 반경을 넓힌다
            rad += CUT_EXTRA_MM
            src += u"; 심한 잘림 좌표 -> 반경 +%.0f" % CUT_EXTRA_MM
        if info.get("class_status") not in (None, "confirmed"):
            src += u"; 클래스 %s (장애물로는 유지)" % info.get("class_status")
        out.append(dict(label=r[1], x=round(x, 1), y=round(y, 1), r=round(rad, 1), h=round(h, 1), size_src=src))
    return out


# ---------------------------------------------------------------- 충돌 검사
def _tcp(s):
    return V.chain(K.servo_to_q(list(s[:5])))["tcp"]


def seg_steps(a, b):
    """구간 보간 단계 수: 관절 최대 이동량 / SEG_STEP_DEG (최소 SEG_STEPS, 최대 SEG_MAX)"""
    dmax = max(abs(float(u) - float(v)) for u, v in zip(list(a)[:5], list(b)[:5]))
    return int(min(SEG_MAX, max(SEG_STEPS, math.ceil(dmax / SEG_STEP_DEG) + 1)))


def check_collision(start, prims, obs, held=None):
    """prims (ArmProxy 기록) 의 모든 구간 검사. held = dict(r, h, tz, after_grip_index) - 쥔 물체.
    반환 (ok, 이유, 최소 여유 mm)"""
    moves, grip_n, closed_from = [list(start)[:5]], 0, None
    for kind, v in prims:
        if kind == "move":
            moves.append(list(v)[:5])
        else:
            grip_n += 1
            if grip_n == 2 and closed_from is None:            # 두 번째 그리퍼 명령 = 닫기 (seq_pick: 열기 -> 닫기)
                closed_from = len(moves) - 1
            if grip_n == 3:                                    # 세 번째 = 놓기 (열기)
                held = dict(held or {}, released_at=len(moves) - 1) if held else None
    min_margin = 1e9
    for i in range(len(moves) - 1):
        a, b = np.asarray(moves[i], float), np.asarray(moves[i + 1], float)
        carrying = held is not None and closed_from is not None and closed_from <= i < held.get("released_at", 10 ** 6)
        for t in np.linspace(0.0, 1.0, seg_steps(a, b))[1:]:
            s = list(a + t * (b - a))
            q = K.servo_to_q(s)
            P = V._arm_points(q)
            for bn, bw in (BOX_WALL or {}).items():           # 박스 벽 (설정된 박스만): 벽 높이 아래 팔 점의 수평 거리
                low = P[:, 2] < bw["h"] + ARM_R
                if np.any(low):
                    dw = float(_wall_dist(P[low, 0], P[low, 1], bw).min())
                    if dw < ARM_R + COORD_ERR_MM:
                        return False, u"%d->%d 구간 %.0f%%: 팔/그리퍼가 %s 박스 벽과 %.0f mm (필요 %.0f)" % (
                            i, i + 1, 100 * t, bn, dw, ARM_R + COORD_ERR_MM), min_margin
                if carrying:
                    c = V.chain(q)["tcp"]
                    bottom = float(c[2]) - held["tz"]
                    if bottom < bw["h"]:
                        dw = float(_wall_dist(np.array([c[0]]), np.array([c[1]]), bw)[0]) - held["r"]
                        if dw < HELD_GAP_MM:
                            return False, u"%d->%d 구간: 쥔 물체 (바닥 %.0f mm) 가 %s 박스 벽 (높이 %.0f) 에 걸림" % (
                                i, i + 1, bottom, bn, bw["h"]), min_margin
            for o in obs:
                d = float(V._obj_dist(P, np.array([o["x"], o["y"], 0.0]), (o["r"], o["h"])).min())
                need = ARM_R + COORD_ERR_MM
                min_margin = min(min_margin, d - need)
                if d < need:
                    return False, u"%d->%d 구간 %.0f%%: 팔/그리퍼가 %s (%.0f, %.0f, 높이 %.0f) 와 %.0f mm (필요 %.0f)" % (
                        i, i + 1, 100 * t, o["label"], o["x"], o["y"], o["h"], d, need), min_margin
                if carrying:
                    c = V.chain(q)["tcp"]
                    bottom = float(c[2]) - held["tz"]
                    top = bottom + held["h"]
                    horiz = math.hypot(float(c[0]) - o["x"], float(c[1]) - o["y"]) - held["r"] - o["r"]
                    vert = bottom - o["h"]
                    gap = max(horiz, vert) if top > 0 else 1e9
                    need2 = HELD_GAP_MM + COORD_ERR_MM
                    min_margin = min(min_margin, gap - need2)
                    if gap < need2:
                        return False, u"%d->%d 구간: 쥔 물체 (바닥 %.0f mm) 가 %s (%.0f, %.0f, 높이 %.0f) 와 겹침 (간격 %.0f)" % (
                            i, i + 1, bottom, o["label"], o["x"], o["y"], o["h"], gap), min_margin
    return True, u"", (min_margin if min_margin < 1e8 else None)


# ---------------------------------------------------------------- 경로 후보
def _side_points(x0, y0, x1, y1, side):
    """두 점을 잇는 베이스 둘레 경로의 가운데에서 반지름 방향으로 side * SIDE_MM 비킨 점"""
    a = (math.atan2(y0, x0) + math.atan2(y1, x1)) / 2.0
    r = (math.hypot(x0, y0) + math.hypot(x1, y1)) / 2.0 + side * SIDE_MM
    return (r * math.cos(a), r * math.sin(a))


def _reach(arm, x, y, z, pref):
    return HM.tip_servo(arm, x, y, z, pref, HM.TRAVEL_PITCH_MIN) is not None


def _up_point(arm, ang, z, pref, radii=(130.0, 150.0, 170.0, 190.0, 210.0, 230.0)):
    """방향 ang (rad) 에서 높이 z 로 갈 수 있는 가장 가까운 끝 위치 (LOOK 에서 먼저 올라갈 경유점). 없으면 None"""
    for r in radii:
        x, y = r * math.cos(ang), r * math.sin(ang)
        if _reach(arm, x, y, z, pref):
            return (x, y, z)
    return None


def candidates(arm, k, look_tcp):
    """k (plan_motion 결과) 의 변형들. 반환 [(이름, k2, 경유점 수)]"""
    tx, ty, zt, pl, pref = k["tx"], k["ty"], k["zt"], k.get("place"), k["pref"]
    la = math.atan2(float(look_tcp[1]), float(look_tcp[0]))
    pts = [(tx, ty)] + ([tuple(pl[:2])] if pl else [])
    z_hi = HM.travel_z(arm, pts, zt + RAISE_MM, zt, pref)
    out = [(u"기존 경로", dict(k), 0)]
    if z_hi > zt + 1.0:
        out.append((u"이동 높이 상향 %.0f -> %.0f mm" % (zt, z_hi), dict(k, zt=z_hi), 0))
    for z, tag in ((zt, u""), (z_hi, u" + 높이 상향")) if z_hi > zt + 1.0 else ((zt, u""),):
        up = _up_point(arm, la, z, pref)
        if up is None:
            continue
        base = dict(k, zt=z, via_pick=[up], via_return=[up])
        out.append((u"LOOK 에서 먼저 상승%s" % tag, base, 2))
        for side, name in ((-1, u"안쪽"), (1, u"바깥쪽")):
            for dist in (SIDE_MM, SIDE_MM * 1.6):
                c = dict(base)
                w1 = _side_points(up[0], up[1], tx, ty, side * dist / SIDE_MM)
                if _reach(arm, w1[0], w1[1], z, pref):
                    c["via_pick"] = [up, (w1[0], w1[1], z)]
                if pl:
                    w2 = _side_points(tx, ty, pl[0], pl[1], side * dist / SIDE_MM)
                    if _reach(arm, w2[0], w2[1], z, pref):
                        c["via_place"] = [(w2[0], w2[1])] + HM.arc_points(w2[0], w2[1], pl[0], pl[1])
                if len(c.get("via_pick", [])) > 1 or "via_place" in c:
                    out.append((u"%s 우회 %.0f mm%s" % (name, dist, tag), c, 3))
    return out


def joint_cost(start, prims):
    cur, tot = np.asarray(start[:5], float), 0.0
    for kind, v in prims:
        if kind == "move":
            nv = np.asarray(v[:5], float)
            tot += float(np.max(np.abs(nv - cur)))
            cur = nv
    return tot


class CollisionBlocked(Exception):
    """안전한 경로 후보가 없음 (모터 명령 없이 그 물체를 건너뜀). robot_executor 가 ExecAbort 로 감싼다"""


def choose(arm, k, start, obs, simulate, check_prims, held, tag=""):
    """후보마다 simulate(k2) -> prims (실패 None), 기존 check_prims, 충돌 검사.
    반환 (선택 k2, prims, 기록 dict). 안전 후보 없으면 CollisionBlocked"""
    t0 = time.time()
    look_tcp = _tcp(arm.LOOK)
    rec = dict(t=time.strftime("%Y-%m-%d %H:%M:%S"), tag=tag, target=k.get("label"), target_xy=[round(k["x"]), round(k["y"])],
               place=list(k["place"]) if k.get("place") else None, obstacles=obs, arm_r=ARM_R, coord_err=COORD_ERR_MM,
               box_wall=(u"검사 생략: 박스 벽 치수 미확인" if BOX_WALL is None else BOX_WALL), candidates=[])
    best = None
    cands = sorted(candidates(arm, k, look_tcp), key=lambda c: c[2])   # 경유점 적은 단계부터 (안정 sort: 같은 단계는 생성 순)
    for name, k2, nwp in cands:
        if best is not None and nwp > best[4]:             # 앞 단계에서 안전 후보를 찾음 -> 더 복잡한 경로는 평가 안 함
            break
        if time.time() - t0 > PLAN_BUDGET_S:
            rec["candidates"].append(dict(name=name, ok=False, why=u"계획 시간 초과 (%.0f s)" % PLAN_BUDGET_S))
            continue
        prims = simulate(k2)
        if prims is None:
            rec["candidates"].append(dict(name=name, ok=False, why=u"IK · 작업 영역 거부"))
            continue
        ok, why = check_prims(start, prims, len(k2.get("via_pick") or []))   # 경유점만큼 '쥐기 구간' 위치를 민다
        if not ok:
            rec["candidates"].append(dict(name=name, ok=False, why=u"기존 점검: " + why))
            continue
        ok, why, margin = check_collision(start, prims, obs, held)
        cost = joint_cost(start, prims) + WAYPOINT_COST * nwp
        rec["candidates"].append(dict(name=name, ok=ok, why=why, cost=round(cost, 1),
                                      margin=None if margin is None else round(margin, 1), moves=len(prims)))
        if ok and (best is None or cost < best[0]):
            best = (cost, name, k2, prims, nwp)
    rec["plan_s"] = round(time.time() - t0, 2)
    rec["chosen"] = best[1] if best else None
    _log(rec)
    if best is None:
        e = CollisionBlocked(u"안전한 경로 없음: " + u"; ".join(
            u"%s - %s" % (c["name"], c["why"]) for c in rec["candidates"]))
        e.rec = rec
        raise e
    return best[2], best[3], rec


def _log(rec):
    try:
        if not os.path.isdir(os.path.dirname(LOG)):
            os.makedirs(os.path.dirname(LOG))
        with io.open(LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + u"\n")
    except (IOError, OSError) as e:
        print("[충돌] 로그 기록 실패: %s" % e)


def summary(rec):
    c = [x for x in rec["candidates"] if x.get("ok")]
    return u"충돌 회피: 장애물 %d개, 후보 %d개 중 안전 %d개 -> '%s'" % (
        len(rec["obstacles"]), len(rec["candidates"]), len(c), rec["chosen"])
