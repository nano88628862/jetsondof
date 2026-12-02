#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""LOOK 관측 시야 오프라인 분석 + 넓은 관측 자세 후보 탐색 (모터 · 카메라 사용 안 함)

  cd ~/project/vlm && python3 tools/fov_analysis.py            # 표 출력 + /tmp/fov_map.png
  python3 tools/fov_analysis.py --top 8

구분
  [실측]  H.npy (11-23 캘리브레이션으로 얻은 픽셀 -> 작업대 mm 변환). 작업대 면(z=0) 시야는 실측
  [모델]  dofbot_kin / view_planner 의 링크 길이 · 카메라 장착값(CAM_ALONG, CAM_NORMAL) · 화각(HFOV 62, VFOV 48 가정)
  [혼합]  높이가 있는 물체: 작업대 면은 H.npy, 렌즈 위치는 모델 FK 로 계산 (homography_move.pix2base 와 같은 방식)
dofbot_arm 은 import 하지 않는다 (모터 드라이버 미사용).
"""
import argparse
import math
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import dofbot_kin as K  # noqa: E402
import view_planner as V  # noqa: E402

LOOK = [90, 120, 0, 0, 90]
W, H_IMG = V.IMG_W, V.IMG_H
MARGIN = 5                    # 화면 가장자리 여유 (px)
# 물체 크기 (반지름 또는 반폭 mm, 높이 mm).  높이는 homography_move.OBJ_H, 지름은 대략값 (실측 필요)
OBJS = {"Vita 500": (24.0, 128.0), "paper cup": (28.0, 56.0), "table tennis ball": (20.0, 40.0),
        "cube": (15.0, 30.0), "eraser": (22.0, 12.0), "battery": (25.0, 14.0)}
# 팔이 잡을 수 있다고 보는 작업대 범위 (dofbot_arm.WORKSPACE 와 IK 로 아래에서 다시 거름)
GRID = np.array([(x, y) for x in np.arange(60, 330, 5.0) for y in np.arange(-200, 205, 5.0)])


# ---------------------------------------------------------------- 실측 (H.npy)
def h_ground(Hm, u, v):
    p = Hm @ np.array([u, v, 1.0])
    return p[:2] / p[2]


def h_pixel(Hi, x, y):
    p = Hi @ np.array([x, y, 1.0])
    return p[:2] / p[2]


def corners_px():
    return [(0, 0), (W - 1, 0), (W - 1, H_IMG - 1), (0, H_IMG - 1)]


def poly_area(P):
    P = np.asarray(P)
    return 0.5 * abs(np.dot(P[:, 0], np.roll(P[:, 1], 1)) - np.dot(P[:, 1], np.roll(P[:, 0], 1)))


# ---------------------------------------------------------------- 물체가 화면 안에 다 들어오는지
def box_grid(r, h):
    """GRID 의 각 중심에 놓인 물체 경계 상자 8 점 (N, 8, 3)"""
    off = np.array([(dx, dy, z) for dx in (-r, r) for dy in (-r, r) for z in (0.0, h)])
    P = np.zeros((len(GRID), 8, 3))
    P[:, :, :2] = GRID[:, None, :]
    return P + off[None]


def _inside(u, v):
    return (u >= MARGIN) & (u <= W - 1 - MARGIN) & (v >= MARGIN) & (v <= H_IMG - 1 - MARGIN)


def vis_mixed(Hi, cam, r, h):
    """[혼합] 작업대 면은 H.npy, 높이는 렌즈 위치(모델) 로 닮은 삼각형. 반환 (N,) bool"""
    P = box_grid(r, h)
    if h >= cam[2] - 1:
        return np.zeros(len(GRID), bool)
    k = cam[2] / (cam[2] - P[..., 2])
    gx = cam[0] + (P[..., 0] - cam[0]) * k
    gy = cam[1] + (P[..., 1] - cam[1]) * k
    q = Hi[:, 0][:, None, None] * gx + Hi[:, 1][:, None, None] * gy + Hi[:, 2][:, None, None]
    u, v = q[0] / q[2], q[1] / q[2]
    return np.all(_inside(u, v), axis=1)


def vis_model(pose, r, h):
    P = box_grid(r, h) - pose["cam"]
    zc = P.dot(pose["d"])
    fx, fy, cx, cy = V._intrinsics()
    with np.errstate(divide="ignore", invalid="ignore"):
        u = cx + fx * P.dot(pose["right"]) / zc
        v = cy + fy * P.dot(pose["down"]) / zc
    return np.all((zc > 1e-6) & _inside(u, v), axis=1)


def reachable_mask():
    """잡기 가능 (모델): z=20 mm 에서 IK 해 + 작업 영역 (dofbot_arm.WORKSPACE x 0~300, y +-260)"""
    m = np.zeros(len(GRID), bool)
    for i, (x, y) in enumerate(GRID):
        if 0 <= x <= 300 and abs(y) <= 260:
            q, _ = K.ik_search(x, y, 20.0)
            m[i] = q is not None and K.in_limits(q, 3.0)
    return m


PF = None          # 자세 -> 카메라 pose 함수 (기본 view_planner.chain, H 역산 뒤에는 보정 모델)


def _cam_axes(pitch, yaw, roll):
    a, y, r = math.radians(pitch), math.radians(yaw), math.radians(roll)
    d = np.array([math.sin(a) * math.cos(y), math.sin(a) * math.sin(y), math.cos(a)])
    n = np.array([-math.cos(a) * math.cos(y), -math.cos(a) * math.sin(y), math.sin(a)])
    r0, w0 = np.cross(d, n), -n
    return d, math.cos(r) * r0 + math.sin(r) * w0, -math.sin(r) * r0 + math.cos(r) * w0


def _proj(p, G):
    f, X, Y, Z, pitch, yaw, roll = p
    d, rt, dn = _cam_axes(pitch, yaw, roll)
    v = G - np.array([X, Y, Z])
    zc = v.dot(d)
    return np.column_stack([W / 2.0 + f * v.dot(rt) / zc, H_IMG / 2.0 + f * v.dot(dn) / zc])


def _lm(p0, G, UV, free):
    """Levenberg-Marquardt (수치 미분). free: 맞출 파라미터 인덱스"""
    p = np.array(p0, float)
    lam = 1e-2
    def res(p):
        return (_proj(p, G) - UV).ravel()
    r = res(p)
    for _ in range(300):
        J = np.zeros((len(r), len(free)))
        for j, k in enumerate(free):
            dp = np.zeros_like(p)
            dp[k] = 1e-4 * max(1.0, abs(p[k]))
            J[:, j] = (res(p + dp) - r) / dp[k]
        A = J.T.dot(J)
        g = J.T.dot(r)
        step = -np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-9), g)
        pn = p.copy()
        pn[free] += step
        rn = res(pn)
        if rn.dot(rn) < r.dot(r):
            p, r, lam = pn, rn, lam * 0.3
            if np.abs(step).max() < 1e-6:
                break
        else:
            lam *= 10
    return p, math.sqrt(r.dot(r) / (len(r) / 2))


def fit_camera(Hm, cam_fk, pitch_fk):
    """[실측 H 로 맞춤] 화면 전체 격자 픽셀 -> H.npy 로 작업대 점 -> 핀홀 카메라 (주점 = 화면 가운데) 를
    최소제곱으로 맞춤.  (1) 모두 자유  (2) 렌즈 위치를 모델 FK 로 고정.  반환: 오차가 작은 쪽"""
    UV = np.array([(u, v) for u in np.linspace(10, W - 10, 13) for v in np.linspace(10, H_IMG - 10, 10)])
    G = np.array([list(h_ground(Hm, u, v)) + [0.0] for u, v in UV])
    out = {}
    best = None
    for f0 in (300.0, 500.0, 800.0, 1100.0):
        p0 = [f0, cam_fk[0], cam_fk[1], cam_fk[2], pitch_fk, 0.0, 0.0]
        pa, ea = _lm(p0, G, UV, [0, 1, 2, 3, 4, 5, 6])
        if best is None or ea < best[1]:
            best = (pa, ea)
    out["free"] = best
    best = None
    for f0 in (300.0, 500.0, 800.0, 1100.0):
        p0 = [f0, cam_fk[0], cam_fk[1], cam_fk[2], pitch_fk, 0.0, 0.0]
        pb, eb = _lm(p0, G, UV, [0, 4, 5, 6])
        if best is None or eb < best[1]:
            best = (pb, eb)
    out["fixed"] = best
    return out


def fit_to_dict(p):
    f, X, Y, Z, pitch, yaw, roll = p
    d, rt, dn = _cam_axes(pitch, yaw, roll)
    return dict(f=f, C=np.array([X, Y, Z]), axis=d, right=rt, pitch=pitch, yaw=yaw, roll=roll)


def make_fitted_pose(fit):
    """FK 모델의 팔 자세에 '카메라 장착 보정' 을 붙인다: LOOK 에서 H 역산 렌즈 위치 · 광축과 같아지도록
    (그리퍼 기준) 렌즈 오프셋 2 개와 광축 기울기 1 개를 맞춘다. 화각은 H 역산 f 로"""
    c0 = V.chain(K.servo_to_q(LOOK)[:4])
    er = np.array([1.0, 0, 0])
    pitch_fit = fit["pitch"]
    delta = pitch_fit - c0["pitch"]
    a4 = math.radians(pitch_fit)
    d0 = math.sin(a4) * er + math.cos(a4) * np.array([0, 0, 1.0])
    n0 = -math.cos(a4) * er + math.sin(a4) * np.array([0, 0, 1.0])
    off = fit["C"] - c0["wrist"]
    A_, B_ = off.dot(d0), off.dot(n0)

    def pose(q):
        c = V.chain(q)
        q1 = math.radians(q[0])
        e_r = np.array([math.cos(q1), math.sin(q1), 0.0])
        a = math.radians(c["pitch"] + delta)
        d = math.sin(a) * e_r + math.cos(a) * np.array([0, 0, 1.0])
        n = -math.cos(a) * e_r + math.sin(a) * np.array([0, 0, 1.0])
        return dict(cam=c["wrist"] + A_ * d + B_ * n, d=d, n=n, right=np.cross(d, n), down=-n,
                    pitch=c["pitch"] + delta, tcp=c["tcp"], wrist=c["wrist"])
    return pose, delta, A_, B_


def model_footprint(pose):
    pts = []
    for u, v in corners_px():
        p = V.pixel_to_plane(u, v, pose, 0.0)
        if p is None:
            return None
        pts.append(p[:2])
    return np.array(pts)


def gsd(pose):
    """화면 가운데 1 픽셀이 작업대에서 몇 mm (모델)"""
    a = V.pixel_to_plane(W / 2, H_IMG / 2, pose, 0.0)
    b = V.pixel_to_plane(W / 2 + 1, H_IMG / 2, pose, 0.0)
    return None if a is None or b is None else float(np.linalg.norm(a - b))


def gripper_in_view(pose, q):
    """그리퍼 끝(TCP) 이나 손가락 중간이 화면 안에 보이면 시야를 가림 (모델)"""
    c = V.chain(q)
    for P in (c["tcp"], 0.5 * (c["tcp"] + c["wrist"])):
        uv = V.project(P, pose)
        if uv is not None and 0 <= uv[0] < W and 0 <= uv[1] < H_IMG:
            return True
    return False


def describe(s, reach, label):
    q = K.servo_to_q(s)
    pose = PF(q[:4])
    fp = model_footprint(pose)
    vis = {k: vis_model(pose, r, h) for k, (r, h) in OBJS.items()}
    allv = np.logical_and.reduce(list(vis.values()))
    half = vis_model(pose, 24.0, 64.0) & reach
    vm = vis["Vita 500"] & reach
    pts, chosen = GRID[vm], []
    for p in pts[np.lexsort((pts[:, 1], pts[:, 0]))]:
        if all(np.linalg.norm(p - c) >= 70 for c in chosen):
            chosen.append(p)
    return dict(label=label, s=s, cam=pose["cam"], pitch=pose["pitch"], fp=fp,
                area=None if fp is None else poly_area(fp), gsd=gsd(pose), nvita=len(chosen),
                vita=int(vm.sum()), vhalf=int(half.sum()), allv=int((allv & reach).sum()),
                grip=gripper_in_view(pose, q[:4]), pose=pose, allmask=allv & reach)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=6)
    ap.add_argument("--out", default="/tmp/fov_map.png")
    a = ap.parse_args()
    Hm = np.load(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "H.npy"))
    Hi = np.linalg.inv(Hm)
    q_look = K.servo_to_q(LOOK)
    pl = V.chain(q_look[:4])
    cam = pl["cam"]

    print("=" * 78)
    print("1. 기존 LOOK %s" % LOOK)
    print("  [모델] 렌즈 위치 (%.0f, %.0f, %.0f) mm, 광축 pitch %.0f도 (180 = 수직 아래), 화각 %g x %g (가정)"
          % (cam[0], cam[1], cam[2], pl["pitch"], V.HFOV, V.VFOV))
    hc = np.array([h_ground(Hm, u, v) for u, v in corners_px()])
    mc = model_footprint(pl)
    names = ["왼쪽 위", "오른쪽 위", "오른쪽 아래", "왼쪽 아래"]
    print("  화면 네 귀퉁이가 비추는 작업대 점 (x 정면, y 왼쪽, mm)")
    for n, p, m in zip(names, hc, mc):
        print("    %-6s [실측 H] (%6.1f, %6.1f)   [모델] (%6.1f, %6.1f)   차이 %5.1f mm" % (n, p[0], p[1], m[0], m[1],
                                                                                   np.linalg.norm(p - m)))
    def span(P):
        return P[:, 0].min(), P[:, 0].max(), np.linalg.norm(P[0] - P[1]), np.linalg.norm(P[3] - P[2])
    for tag, P in (("[실측 H]", hc), ("[모델]  ", mc)):
        x0, x1, wf, wn = span(P)
        print("  %s 작업대 시야: x %.0f ~ %.0f mm (깊이 %.0f), 폭 먼 쪽 %.0f / 가까운 쪽 %.0f mm, 넓이 %.0f cm2"
              % (tag, x0, x1, x1 - x0, wf, wn, poly_area(P) / 100))
    g0, g1 = h_ground(Hm, W / 2, H_IMG / 2), h_ground(Hm, W / 2 + 1, H_IMG / 2)
    print("  화면 가운데 1 px = [실측 H] %.2f mm, [모델] %.2f mm" % (np.linalg.norm(g1 - g0), gsd(pl)))

    global PF
    fits = fit_camera(Hm, cam, pl["pitch"])
    print("\n  [실측 H 로 맞춤] 화면 격자 130 점을 H.npy 로 작업대에 대응시키고 핀홀 카메라를 최소제곱으로 맞춤")
    print("    (주점 = 화면 가운데, 렌즈 왜곡 무시. 재투영 오차가 작을수록 그 해석이 실측과 맞음)")
    for key, tag in (("free", "(1) 렌즈 위치까지 자유"), ("fixed", "(2) 렌즈 위치 = 모델 FK 고정")):
        p, e = fits[key]
        print("    %-24s f %4.0f px -> 화각 %4.1f x %4.1f 도 | 렌즈 (%4.0f, %4.0f, %4.0f) | pitch %5.1f yaw %5.1f roll %5.1f | 오차 %.1f px"
              % (tag, p[0], 2 * math.degrees(math.atan(W / 2.0 / p[0])), 2 * math.degrees(math.atan(H_IMG / 2.0 / p[0])),
                 p[1], p[2], p[3], p[4], p[5], p[6], e))
    print("    비교: 모델 가정 화각 %g x %g, 모델 FK 렌즈 (%.0f, %.0f, %.0f), pitch %.0f" % (V.HFOV, V.VFOV, cam[0], cam[1], cam[2], pl["pitch"]))
    key = "free" if fits["free"][1] <= fits["fixed"][1] else "fixed"
    fit = fit_to_dict(fits[key][0])
    print("    -> 이후 계산은 오차가 작은 %s 사용" % ("(1)" if key == "free" else "(2)"))
    hf, vf = 2 * math.degrees(math.atan(W / 2.0 / fit["f"])), 2 * math.degrees(math.atan(H_IMG / 2.0 / fit["f"]))
    V.HFOV, V.VFOV = hf, vf
    PF, delta, A_, B_ = make_fitted_pose(fit)
    pf = PF(q_look[:4])
    fc = model_footprint(pf)
    print("  [보정 모델] 그리퍼 기준 렌즈 오프셋 앞 %.0f / 손등 %.0f mm (원래 %.0f / %.0f), 광축 보정 %+.0f도, 화각 %.1f x %.1f"
          % (A_, B_, V.CAM_ALONG, V.CAM_NORMAL, delta, hf, vf))
    print("    검증: 보정 모델로 다시 계산한 LOOK 귀퉁이와 실측 H 차이 %s mm"
          % ", ".join("%.1f" % np.linalg.norm(a - b) for a, b in zip(fc, hc)))
    print("    이후 후보 자세 계산은 이 보정 모델 사용 (다른 자세에서의 정확도는 실측으로 확인해야 함)")

    print("\n2. LOOK 에서 물체가 화면에 '통째로' 들어오는 위치 (대략 크기, 높이 포함 / 가장자리 %d px 여유)" % MARGIN)
    reach = reachable_mask()
    print("   잡을 수 있는 작업대 격자(5 mm) [모델 IK]: %d 칸" % reach.sum())
    for k, (r, h) in OBJS.items():
        mm = vis_mixed(Hi, cam, r, h)
        if mm.any():
            xs, ys = GRID[mm][:, 0], GRID[mm][:, 1]
            rng = "x %.0f~%.0f, y %.0f~%.0f" % (xs.min(), xs.max(), ys.min(), ys.max())
        else:
            rng = "없음"
        print("    %-18s 높이 %3.0f mm: 보이는 중심 위치 %4d 칸 (%s) [혼합]" % (k, h, mm.sum(), rng))
    vm = vis_mixed(Hi, cam, 24.0, 128.0)
    print("   -> 비타500 이 통째로 보이는 중심 위치 넓이 약 %.0f cm2 (5 mm 격자 %d 칸 x 0.25 cm2)" % (vm.sum() * 0.25, vm.sum()))
    # 비타500 여러 개 (중심 간격 70 mm) 가 동시에 다 보이는 최대 개수 (격자 탐욕 배치)
    pts = GRID[vm]
    chosen = []
    for p in pts[np.lexsort((pts[:, 1], pts[:, 0]))]:
        if all(np.linalg.norm(p - c) >= 70 for c in chosen):
            chosen.append(p)
    print("   -> 비타500 을 70 mm 간격으로 놓을 때 동시에 다 보이는 최대 개수 (대략) [혼합]: %d 개" % len(chosen))

    print("\n3. 넓은 관측 자세 후보 탐색 [보정 모델] (s1=90, s5=90 고정, s2/s3/s4 5도 격자)")
    print("   조건: 서보 범위(여유 3도) · 작업대 · 베이스 기둥 검사 통과, 광축이 아래쪽(pitch>=120), 화면 네 귀퉁이가 작업대에 닿음,")
    print("         그리퍼가 화면에 안 보임, LOOK 에서 직선 이동 경로 안전 (물체 없는 상태, view_planner.path_safe)")
    cands = []
    for s2 in range(40, 181, 5):
        for s3 in range(0, 181, 5):
            for s4 in range(0, 181, 5):
                s = [90, s2, s3, s4, 90]
                q = K.servo_to_q(s)
                ok, _ = V.check_pose(q[:4])
                if not ok:
                    continue
                pose = PF(q[:4])
                if pose["pitch"] < 120:
                    continue
                fp = model_footprint(pose)
                if fp is None or gripper_in_view(pose, q[:4]):
                    continue
                cands.append((poly_area(fp), s))
    print("   통과 자세 %d 개" % len(cands))
    cands.sort(key=lambda c: -c[0])
    detailed = []
    seen = set()
    for area, s in cands:
        key = (s[1] // 5, s[2] // 5, s[3] // 5)
        if key in seen:
            continue
        seen.add(key)
        if not V.path_safe(LOOK, s)[0]:
            continue
        d = describe(s, reach, "")
        detailed.append(d)
    print("   경로 검사까지 통과 %d 개, 렌즈 높이 최대 %.0f mm" % (len(detailed), max(d["cam"][2] for d in detailed)))
    base = describe(LOOK, reach, "LOOK")
    by_vita = sorted(detailed, key=lambda d: (-d["nvita"], -d["vita"], -d["allv"], d["gsd"]))[:a.top]
    by_all = sorted(detailed, key=lambda d: (-d["allv"], d["gsd"]))[:a.top]
    by_half = sorted(detailed, key=lambda d: (-d["vhalf"], -d["allv"], d["gsd"]))[:a.top]
    rows = [base]
    for grp in (by_vita, by_all, by_half):
        for d in grp:
            if all(d["s"] != r["s"] for r in rows):
                rows.append(d)
    print("\n   후보 = 비타500 기준 상위 / 6종 모두 기준 상위 / 비타 아래 절반 기준 상위 (중복 제외)")
    print("   %-22s %-17s %6s %9s %6s %7s %8s %9s %6s %s" % ("자세 [s1..s5]", "렌즈 (x,y,z)", "pitch", "시야cm2", "mm/px",
                                                     "비타칸", "비타반칸", "6종모두칸", "비타수", "작업대 시야 x 범위"))
    for i, d in enumerate(rows):
        lab = "LOOK" if i == 0 else "후보 %d" % i
        d["label"] = lab
        fx = "%.0f~%.0f" % (d["fp"][:, 0].min(), d["fp"][:, 0].max()) if d["fp"] is not None else "-"
        print("   %-6s %-15s (%3.0f,%3.0f,%3.0f) %6.0f %9.0f %6.2f %7d %8d %9d %6d %s" % (
            lab, str(d["s"]).replace(" ", ""), d["cam"][0], d["cam"][1], d["cam"][2], d["pitch"],
            (d["area"] or 0) / 100, d["gsd"], d["vita"], d["vhalf"], d["allv"], d["nvita"], fx))
    print("   비타 수 = 비타500 을 70 mm 간격으로 놓을 때 화면에 통째로 들어오는 최대 개수 (대략)")
    print("   (칸 = 잡을 수 있는 5 mm 격자 중 그 물체가 화면에 통째로 들어오는 중심 위치 수. 클수록 넓게 놓아도 됨)")
    print("   (mm/px 이 크면 작은 물체(건전지 · 지우개)가 화면에서 작아짐: 해상도 손해)")

    # 그림: 위에서 본 작업대 (1 px = 1 mm), 원점 = 베이스
    S, ox, oy = 2, 40, 300
    img = np.full((600, 760, 3), 255, np.uint8)

    def P(x, y):
        return int(ox * S / 2 + x * S / 2 * 2), int(oy - y)     # x 오른쪽, y 위
    for (x, y), r in zip(GRID, reach):
        if r:
            cv2.circle(img, P(x, y), 1, (220, 220, 220), -1)
    cols = [(0, 0, 230), (0, 160, 0), (230, 120, 0), (160, 0, 160), (0, 150, 200), (120, 120, 0), (80, 80, 80)]
    for i, d in enumerate(rows[:5]):
        if d["fp"] is None:
            continue
        pts = np.array([P(x, y) for x, y in d["fp"]], np.int32)
        cv2.polylines(img, [pts], True, cols[i % len(cols)], 2)
        cv2.putText(img, d["label"], tuple(pts[0] + [3, -4]), cv2.FONT_HERSHEY_SIMPLEX, 0.45, cols[i % len(cols)], 1)
    hp = np.array([P(x, y) for x, y in hc], np.int32)
    cv2.polylines(img, [hp], True, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(img, "LOOK measured (H.npy)", tuple(hp[2] + [3, 14]), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
    cv2.circle(img, P(0, 0), 6, (0, 0, 0), -1)
    cv2.putText(img, "base", P(5, -12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
    for xm in range(0, 351, 50):
        cv2.putText(img, str(xm), (P(xm, -280)[0], 590), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (90, 90, 90), 1)
    cv2.putText(img, "top view: x (mm, front) ->, y (left) up. grey = reachable (model IK)", (10, 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
    cv2.imwrite(a.out, img)
    print("\n그림: %s (위에서 본 시야. 검정 얇은 선 = LOOK 실측, 색 = 모델)" % a.out)


if __name__ == "__main__":
    main()
