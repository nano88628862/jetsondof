# -*- coding: utf-8 -*-
"""반구(hemisphere) 웨이포인트 계산 + 손목 카메라가 물체를 '바라보는' 역기구학

좌표계 · 관절 규약은 dofbot_kin.py 와 같다 (베이스 기준 mm, x 정면, y 왼쪽, z 위).
numpy 만 사용하므로 PC 에서도 계획 결과를 확인할 수 있다:
    python view_planner.py 170 0 20            # 물체 중심 (x, y, z) mm
    python view_planner.py 160 40 20 --r 30    # 물체 경계구 반지름 30 mm

카메라 모델
    광축은 그리퍼 방향 d 와 평행하다고 본다.
    렌즈 위치 = 손목(4번 축) + CAM_ALONG * d + CAM_NORMAL * n
        d : 그리퍼가 가리키는 방향 (pitch)
        n : 손등 방향 (팔 평면 안에서 d 를 90 도 돌린 것. 그리퍼가 정면 수평일 때 위쪽)
    CAM_ALONG, CAM_NORMAL, HFOV, VFOV 는 팀 키트에서 실측해 고칠 것.

반구 시점 (az, el, R)
    물체 중심 C 를 중심으로 반지름 R 인 반구 위의 점.
    az : 방위각. 0 = 로봇(베이스) 쪽에서 물체를 봄,  + = 로봇의 왼쪽(+y) 으로 돌아감
    el : 고도각. 물체 중심을 지나는 수평면에서 위로 잰 각 (90 = 바로 위)
    R  : 렌즈 ~ 물체 중심 거리 (mm)

5 자유도 팔의 한계 (중요)
    좌우 방향은 q1(베이스 회전) 하나로만 정해지므로 광축은 항상 '베이스 축을 지나는 수직 평면' 안에 있다.
    물체 중심을 화면 정중앙에 둘 수 있는 시점은 [베이스 - 물체] 수직 평면 위의 호(az = 0) 뿐이다.
    az != 0 인 시점은, 물체가 광축에서 좌우로 MAX_LATERAL 이내에 들어오는 범위에서
    요청한 시점에 가장 가까운 자세를 찾는다. 실제로 달성한 az / el / R 을 결과에 기록한다.
    그리퍼 끝(TCP)이 렌즈보다 L4 - CAM_ALONG 만큼 앞에 있으므로 R 이 너무 작으면 그리퍼가 물체에 닿는다.
    -> 충돌 · 가동범위 · 작업대 높이를 검사하고, 통과한 후보 중 요청과 가장 가까운 것을 고른다.
"""
import math
import sys

import numpy as np

import dofbot_kin as K

# ---------------------------------------------------------------- 카메라 (실측해서 고칠 것)
CAM_ALONG = 66.85        # 손목(4번 축) -> 렌즈, 그리퍼 방향 거리 (mm)  (Jetson 실측값)
CAM_NORMAL = 45.0       # 그리퍼 축 -> 렌즈, 손등 방향 거리 (mm)      (Jetson 실측값)
HFOV, VFOV = 62.0, 48.0 # USB 카메라 화각 (deg)
IMG_W, IMG_H = 640, 480
IMG_FLIP_X = False      # 카메라를 거꾸로 달았으면 둘 다 True
IMG_FLIP_Y = False

# ---------------------------------------------------------------- 안전
Z_MIN = 15.0            # 팔의 어떤 점도 이 높이(mm) 아래로 내려가지 않는다
CLEARANCE = 25.0        # 물체 경계구와 팔(링크 · 그리퍼) 사이 최소 거리 (mm)
BASE_R = 55.0           # 베이스 기둥 반지름 (mm). 이 안쪽, 어깨 높이 아래는 금지
SERVO_MARGIN = 3.0      # 서보 한계 여유 (deg)
MAX_LATERAL = 18.0      # 물체 중심이 광축에서 좌우로 벗어나도 되는 최대 각 (deg)
MAX_VERTICAL = 12.0     # 가동범위 때문에 광축을 위/아래로 비껴 겨눌 수 있는 최대 각 (deg)
IMG_KEEP = 0.75         # 물체 중심 예상 픽셀이 화면 가운데 이 비율 안에 있어야 한다

# ---------------------------------------------------------------- 기본 촬영 각도 5 개 (이름, az, el)
#   기본 키트 치수(L4 = 194 mm, 렌즈가 손목에서 60 mm)로 계산해 보면 갈 수 있는 범위가
#   대략 el 50~65 도, |az| <= 30 도 (물체가 베이스에서 200~240 mm 일 때) 이므로 방위각 호를 따라 배치했다.
#   다른 각도를 원하면 --views 로 바꾸면 되고, 갈 수 없으면 가장 가까운 가능한 시점으로 대체된다.
DEFAULT_VIEWS = [
    ("front",        0.0, 55.0),
    ("left",        15.0, 57.0),
    ("right",      -15.0, 57.0),
    ("left_wide",   30.0, 65.0),
    ("right_wide", -30.0, 65.0),
]
DEFAULT_R = 200.0       # 렌즈 ~ 물체 중심 기본 거리 (mm)


def wrap180(a):
    return (a + 180.0) % 360.0 - 180.0


# ================================================================ 기구학 / 카메라 자세
def chain(q):
    """관절각 q[0..3] (deg) -> 팔 위의 주요 점과 카메라 축 (베이스 좌표, mm)"""
    q1 = math.radians(q[0])
    a2 = math.radians(q[1])
    a3 = a2 + math.radians(q[2])
    a4 = a3 + math.radians(q[3])
    er = np.array([math.cos(q1), math.sin(q1), 0.0])
    ez = np.array([0.0, 0.0, 1.0])

    def P(r, z):
        return r * er + z * ez

    er_, ez_ = K.L2 * math.sin(a2), K.H + K.L2 * math.cos(a2)
    wr_, wz_ = er_ + K.L3 * math.sin(a3), ez_ + K.L3 * math.cos(a3)
    dr, dz = math.sin(a4), math.cos(a4)
    nr, nz = -math.cos(a4), math.sin(a4)
    d, n = P(dr, dz), P(nr, nz)
    right = np.cross(d, n) * (-1.0 if IMG_FLIP_X else 1.0)   # 영상의 +u 방향
    down = -n * (-1.0 if IMG_FLIP_Y else 1.0)                # 영상의 +v 방향
    return dict(
        shoulder=P(0.0, K.H), elbow=P(er_, ez_), wrist=P(wr_, wz_),
        cam=P(wr_ + CAM_ALONG * dr + CAM_NORMAL * nr, wz_ + CAM_ALONG * dz + CAM_NORMAL * nz),
        tcp=P(wr_ + K.L4 * dr, wz_ + K.L4 * dz),
        d=d, n=n, right=right, down=down, pitch=math.degrees(a4))


def _intrinsics():
    fx = (IMG_W / 2.0) / math.tan(math.radians(HFOV) / 2.0)
    fy = (IMG_H / 2.0) / math.tan(math.radians(VFOV) / 2.0)
    return fx, fy, IMG_W / 2.0, IMG_H / 2.0


def project(X, pose):
    """베이스 좌표 점 X -> 영상 픽셀 (u, v). 카메라 뒤면 None"""
    v = np.asarray(X, float) - pose["cam"]
    zc = v.dot(pose["d"])
    if zc <= 1e-6:
        return None
    fx, fy, cx, cy = _intrinsics()
    return cx + fx * v.dot(pose["right"]) / zc, cy + fy * v.dot(pose["down"]) / zc


def pixel_to_plane(u, v, pose, z):
    """픽셀 (u, v) 를 지나는 광선이 높이 z 평면과 만나는 점 (베이스 좌표). 없으면 None"""
    fx, fy, cx, cy = _intrinsics()
    ray = pose["d"] + pose["right"] * (u - cx) / fx + pose["down"] * (v - cy) / fy
    if abs(ray[2]) < 1e-9:
        return None
    t = (z - pose["cam"][2]) / ray[2]
    return None if t <= 0 else pose["cam"] + t * ray


# ================================================================ 충돌 · 범위 검사
def _seg_dist(p, a, b):
    ab = b - a
    t = np.clip((p - a).dot(ab) / max(ab.dot(ab), 1e-9), 0.0, 1.0)
    return float(np.linalg.norm(p - (a + t * ab)))


def bound_radius(r_obj):
    """물체 모양 -> 중심 C 에서의 경계구 반지름.
    r_obj : 숫자 = 구 반지름,  (반지름, 높이) = 작업대에 선 수직 원기둥 (C 의 x, y 가 축)"""
    if isinstance(r_obj, (tuple, list)):
        return math.hypot(r_obj[0], r_obj[1] / 2.0)
    return float(r_obj)


def _obj_dist(P, C, r_obj):
    """점들 P (N x 3) 과 물체 표면 사이 거리 (N,)"""
    if isinstance(r_obj, (tuple, list)):          # 수직 원기둥: z = 0 ~ 높이
        rad, hgt = r_obj
        dr = np.maximum(np.hypot(P[:, 0] - C[0], P[:, 1] - C[1]) - rad, 0.0)
        dz = np.maximum(np.maximum(P[:, 2] - hgt, -P[:, 2]), 0.0)
        return np.hypot(dr, dz)
    return np.linalg.norm(P - C, axis=1) - r_obj  # 구


def _samples(a, b, step=5.0):
    n = max(2, int(np.linalg.norm(b - a) / step) + 1)
    t = np.linspace(0.0, 1.0, n)[:, None]
    return a + t * (b - a)


def _arm_points(q):
    c = chain(q)
    segs = [(c["shoulder"], c["elbow"]), (c["elbow"], c["wrist"]), (c["wrist"], c["tcp"]), (c["wrist"], c["cam"])]
    return np.vstack([_samples(a, b) for a, b in segs])


def obj_clearance(q, C, r_obj):
    """팔 전체와 물체 표면 사이 최소 거리 (mm)"""
    return float(_obj_dist(_arm_points(q), np.asarray(C, float), r_obj).min())


def check_pose(q, C=None, r_obj=0.0, limits=True, min_clear=None):
    """(ok, 이유). q 는 관절각 [q1..q4] deg.  r_obj: 구 반지름 또는 (원기둥 반지름, 높이)
    min_clear : 물체와 최소 거리 (기본 CLEARANCE)"""
    if limits and not K.in_limits(list(q[:4]), SERVO_MARGIN):
        return False, "서보 범위"
    P = _arm_points(q)
    if np.any(P[:, 2] < Z_MIN):
        return False, "작업대 높이"
    if np.any((P[:, 2] < K.H - 5.0) & (np.hypot(P[:, 0], P[:, 1]) < BASE_R)):
        return False, "베이스 기둥"
    mc = CLEARANCE if min_clear is None else min_clear
    if C is not None and np.any(_obj_dist(P, np.asarray(C, float), r_obj) < mc):
        return False, "물체 충돌"
    return True, ""


def path_safe(s_from, s_to, C=None, r_obj=0.0, steps=30):
    """서보 공간 직선 보간 경로가 안전한지 (보드가 6축을 동시에 보간하므로 근사적으로 맞다)
    출발 자세가 이미 여유 거리 안쪽으로 계산되면 (= 실제 팔은 거기 있으므로 물체 크기 추정이 과대),
    출발 때보다 물체에 더 가까워지지만 않으면 허용한다. 작업대 · 베이스 검사는 그대로."""
    a, b = np.asarray(s_from[:5], float), np.asarray(s_to[:5], float)
    mc = CLEARANCE
    if C is not None:
        d0 = obj_clearance(K.servo_to_q(list(a)), C, r_obj)
        if d0 < CLEARANCE:
            mc = max(0.0, d0 - 2.0)
    for t in np.linspace(0.0, 1.0, steps)[1:]:
        ok, why = check_pose(K.servo_to_q(list(a + t * (b - a))), C, r_obj, limits=False, min_clear=mc)
        if not ok:
            return False, why
    return True, ""


# ================================================================ 반구 웨이포인트
def hemisphere_point(C, az, el, R):
    """물체 중심 C 기준 반구 위의 점 (베이스 좌표)"""
    C = np.asarray(C, float)
    toward_base = math.atan2(C[1], C[0]) + math.pi
    ang = toward_base - math.radians(az)          # +az -> 로봇의 왼쪽
    e = math.radians(el)
    return C + R * np.array([math.cos(e) * math.cos(ang), math.cos(e) * math.sin(ang), math.sin(e)])


def view_angles(C, cam):
    """렌즈 위치 cam 의 실제 (az, el, R)"""
    C = np.asarray(C, float)
    v = np.asarray(cam, float) - C
    R = float(np.linalg.norm(v))
    el = math.degrees(math.asin(max(-1.0, min(1.0, v[2] / R))))
    toward_base = math.degrees(math.atan2(C[1], C[0])) + 180.0
    az = wrap180(toward_base - math.degrees(math.atan2(v[1], v[0])))
    return az, el, R


def solve_look_at(C, cam, r_obj=0.0, tilt=0.0):
    """렌즈를 cam 에 두고 광축이 물체 C 쪽을 보게 하는 관절각.
    반환 dict(q, servo, pose, lateral, tilt, pixel) 또는 None.
    광축은 cam 을 지나는 수직 평면 안에서 C 의 투영점을 향한다 -> 좌우 오차 각 lateral (deg)
    tilt (deg) : 가동범위 때문에 광축을 일부러 비껴 겨누는 각 (+ 면 pitch 증가)"""
    C = np.asarray(C, float)
    psi = math.atan2(cam[1], cam[0])
    er = np.array([math.cos(psi), math.sin(psi), 0.0])
    elat = np.array([-math.sin(psi), math.cos(psi), 0.0])
    rc, zc = math.hypot(cam[0], cam[1]), float(cam[2])
    rt, zt, lat = C.dot(er), C[2], C.dot(elat)
    dr, dz = rt - rc, zt - zc
    dist = math.hypot(dr, dz)
    if dist < 1.0:
        return None
    a = math.atan2(dr, dz) + math.radians(tilt)
    lateral = math.degrees(math.atan2(abs(lat), dist))
    sa, ca = math.sin(a), math.cos(a)
    wr = rc - CAM_ALONG * sa - CAM_NORMAL * (-ca)
    wz = zc - CAM_ALONG * ca - CAM_NORMAL * sa
    tr, tz = wr + K.L4 * sa, wz + K.L4 * ca
    if tr <= 1.0:
        return None                                # TCP 가 베이스 축 뒤로 넘어감
    for elbow in (+1, -1):
        q = K.ik(tr * math.cos(psi), tr * math.sin(psi), tz, math.degrees(a), elbow)
        if q is None:
            continue
        q = [wrap180(v) for v in q]
        ok, _ = check_pose(q, C, r_obj)
        if not ok:
            continue
        pose = chain(q)
        uv = project(C, pose)
        if uv is None or abs(uv[0] - IMG_W / 2.0) > IMG_KEEP * IMG_W / 2.0 \
                or abs(uv[1] - IMG_H / 2.0) > IMG_KEEP * IMG_H / 2.0:
            continue
        return dict(q=q, servo=K.q_to_servo(q + [0.0]), pose=pose, lateral=lateral, tilt=tilt, pixel=uv)
    return None


TILTS = [0.0] + [s * k for k in (4.0, 8.0, 12.0) if k <= MAX_VERTICAL for s in (1, -1)]


def plan_view(C, az, el, R=DEFAULT_R, r_obj=0.0):
    """요청 (az, el, R) 에 가장 가까운, 실제로 갈 수 있는 시점.  반환 dict 또는 None"""
    C = np.asarray(C, float)
    psi_c = math.atan2(C[1], C[0])
    best, best_cost = None, 1e18
    for dR in (0, 15, -15, 30, -30, 50, 75, 100):
        Rk = R + dR
        if Rk < bound_radius(r_obj) + CLEARANCE + 20.0:
            continue
        for de in (0, -5, 5, -10, 10, -15, 15, -20, 20, -30, 30):
            e = el + de
            if not 0.0 <= e <= 90.0:
                continue
            P = hemisphere_point(C, az, e, Rk)
            psi_p = math.atan2(P[1], P[0])
            rp = math.hypot(P[0], P[1])
            for t in ((0.0,) if abs(az) < 1e-6 else (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)):
                psi = psi_p + t * wrap180(math.degrees(psi_c - psi_p)) * math.pi / 180.0
                cam = np.array([rp * math.cos(psi), rp * math.sin(psi), P[2]])
                for tilt in TILTS:
                    sol = solve_look_at(C, cam, r_obj, tilt)
                    if sol is None or sol["lateral"] > MAX_LATERAL:
                        continue
                    az_a, el_a, R_a = view_angles(C, sol["pose"]["cam"])
                    cost = abs(wrap180(az_a - az)) / 8.0 + abs(el_a - el) / 10.0 \
                        + abs(R_a - R) / 40.0 + sol["lateral"] / 20.0 + abs(tilt) / 15.0
                    if cost < best_cost:
                        best_cost = cost
                        best = dict(sol, az=az_a, el=el_a, R=R_a, req=(az, el, R))
    return best


def order_views(plans, start_servo):
    """서보 이동량이 작은 순서로 방문 순서 정하기 (greedy)"""
    left = [p for p in plans if p["plan"] is not None]
    out, cur = [], list(start_servo[:5])
    while left:
        nxt = min(left, key=lambda p: max(abs(a - b) for a, b in zip(p["plan"]["servo"], cur)))
        out.append(nxt)
        left.remove(nxt)
        cur = nxt["plan"]["servo"]
    return out


def plan_all(C, views=None, R=DEFAULT_R, r_obj=0.0):
    views = views or DEFAULT_VIEWS
    return [dict(name=n, az=az, el=el, plan=plan_view(C, az, el, R, r_obj)) for n, az, el in views]


def print_plans(plans):
    print("%-11s %13s   %-27s %-24s %s" % ("view", "요청 az/el", "달성 az/el/R", "서보 s1..s5", "물체 예상 픽셀"))
    for p in plans:
        s = p["plan"]
        if s is None:
            print("%-11s %5.0f / %4.0f   불가능 (가동범위 · 충돌)" % (p["name"], p["az"], p["el"]))
            continue
        print("%-11s %5.0f / %4.0f   %5.1f / %4.1f / %5.0f mm     %-24s (%3.0f, %3.0f)" % (
            p["name"], p["az"], p["el"], s["az"], s["el"], s["R"],
            str([int(round(v)) for v in s["servo"]]), s["pixel"][0], s["pixel"][1]))


def parse_views(text):
    """'front:0:30,left:35:40,...' 또는 '0:30,35:40,...' -> [(name, az, el)]"""
    out = []
    for i, tok in enumerate(text.split(",")):
        f = tok.strip().split(":")
        if len(f) == 2:
            out.append(("v%d" % (i + 1), float(f[0]), float(f[1])))
        else:
            out.append((f[0], float(f[1]), float(f[2])))
    return out


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("x", type=float)
    ap.add_argument("y", type=float)
    ap.add_argument("z", type=float)
    ap.add_argument("--r", type=float, default=25.0, help="물체 경계구 반지름 mm")
    ap.add_argument("--R", type=float, default=DEFAULT_R, help="촬영 거리 mm")
    ap.add_argument("--views", default=None)
    a = ap.parse_args()
    C = (a.x, a.y, a.z)
    plans = plan_all(C, parse_views(a.views) if a.views else None, a.R, a.r)
    print_plans(plans)
    sys.exit(0 if all(p["plan"] for p in plans) else 1)
