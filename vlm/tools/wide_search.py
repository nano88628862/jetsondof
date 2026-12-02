#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""SECOND_LOOK 전체 관절 범위 탐색 (오프라인, 모터 · 카메라 사용 안 함)

  cd ~/project/vlm && python3 tools/wide_search.py          (약 5~10 분)

목적: FIRST_LOOK(기존 LOOK) 이 못 보는 곳과 비타500 가시성을 SECOND_LOOK 이 얼마나 보완하는가
[실측] LOOK 바닥 시야 = H.npy.  [추정] 그 밖 = H.npy 로 맞춘 보정 카메라 모델 (fov_analysis) + dofbot_kin FK
안전 조건은 완화하지 않는다: view_planner.check_pose (서보 여유 3도 · 작업대 · 베이스), 그리퍼가 화면 밖, LOOK 왕복 경로
"""
import collections
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "tools"))
import dofbot_kin as K  # noqa: E402
import view_planner as V  # noqa: E402
import fov_analysis as F  # noqa: E402
import wide_compare as W  # noqa: E402

LOOK = [90, 120, 0, 0, 90]
W_, H_ = 640, 480
M = 5
# 작업대 바닥 격자 (10 mm) 중 '팔이 집을 수 있는' 곳만 평가 대상
FL = np.array([(x, y) for x in np.arange(60, 321, 10.0) for y in np.arange(-200, 201, 10.0)])
# 비타500 놓는 위치 격자 (20 mm)
VP = np.array([(x, y) for x in np.arange(100, 301, 20.0) for y in np.arange(-160, 161, 20.0)])
CAP_R, CAP_Z, BODY_R, BODY_H = 14.0, 128.0, 24.0, 128.0


def reach_of(P):
    m = np.zeros(len(P), bool)
    for i, (x, y) in enumerate(P):
        if 0 <= x <= 300 and abs(y) <= 260:
            q, _ = K.ik_search(x, y, 20.0)
            m[i] = q is not None and K.in_limits(q, 3.0)
    return m


def project(pose, P):
    """P (N,3) -> (u, v, 앞쪽?)"""
    fx, fy, cx, cy = V._intrinsics()
    D = P - pose["cam"]
    zc = D.dot(pose["d"])
    with np.errstate(divide="ignore", invalid="ignore"):
        u = cx + fx * D.dot(pose["right"]) / zc
        v = cy + fy * D.dot(pose["down"]) / zc
    return u, v, zc > 1e-6


def inside(u, v, front):
    return front & (u >= M) & (u <= W_ - 1 - M) & (v >= M) & (v <= H_ - 1 - M)


def floor_vis(pose):
    P = np.column_stack([FL, np.zeros(len(FL))])
    u, v, f = project(pose, P)
    return inside(u, v, f)


def vita_vis(pose):
    """위치별 (뚜껑 윗면, 라벨(카메라 쪽 옆면), 병 전체) 보임"""
    cam = pose["cam"]
    ang = np.linspace(0, 2 * math.pi, 8, endpoint=False)
    res = []
    for x, y in VP:
        # 뚜껑: 윗면 원 8 점이 화면 안 + 렌즈가 뚜껑보다 높아 윗면이 보임
        cap = np.column_stack([x + CAP_R * np.cos(ang), y + CAP_R * np.sin(ang), np.full(8, CAP_Z)])
        u, v, f = project(pose, cap)
        cap_ok = bool(inside(u, v, f).all()) and cam[2] > CAP_Z + 10
        # 라벨: 병에서 카메라 쪽 방향의 옆면 (높이 25 / 60 / 95 mm, 좌우 +-45도) 9 점이 화면 안
        h = math.atan2(cam[1] - y, cam[0] - x)
        pts = [(x + BODY_R * math.cos(h + a), y + BODY_R * math.sin(h + a), z)
               for a in (-0.8, 0.0, 0.8) for z in (25.0, 60.0, 95.0)]
        u, v, f = project(pose, np.array(pts))
        lab_ok = bool(inside(u, v, f).all())
        # 병 전체: 경계 상자 8 꼭짓점
        box = np.array([(x + dx, y + dy, z) for dx in (-BODY_R, BODY_R) for dy in (-BODY_R, BODY_R) for z in (0.0, BODY_H)])
        u, v, f = project(pose, box)
        full_ok = bool(inside(u, v, f).all())
        res.append((cap_ok, lab_ok, full_ok))
    return np.array(res, bool)


def gripper_vis(pose, q):
    return F.gripper_in_view(pose, q[:4])


def main():
    PF = W.setup()
    import fov_analysis as FF
    print("[추정 모델] 화각 %.1f x %.1f 도 (H.npy 맞춤), 렌즈 장착 보정 포함" % (V.HFOV, V.VFOV))
    rF, rV = reach_of(FL), reach_of(VP)
    print("평가 대상: 집을 수 있는 바닥 %d 칸(10 mm, %.0f cm2), 비타500 놓을 수 있는 위치 %d 곳(20 mm)" % (rF.sum(), rF.sum(), rV.sum()))
    # LOOK 실측 바닥 시야 (H.npy)
    Hm = np.load(os.path.join(HERE, "H.npy"))
    Hi = np.linalg.inv(Hm)
    q = Hi.dot(np.column_stack([FL, np.ones(len(FL))]).T)
    lu, lv = q[0] / q[2], q[1] / q[2]
    look_floor = (lu >= M) & (lu <= W_ - 1 - M) & (lv >= M) & (lv <= H_ - 1 - M)
    look_pose = PF(K.servo_to_q(LOOK)[:4])
    look_vita = vita_vis(look_pose)
    print("LOOK [실측 H] 집을 수 있는 바닥 중 보임 %.0f cm2 / [추정 모델] %.0f cm2 | 비타500 [추정] 뚜껑 %d 곳, 라벨 %d 곳, 병 전체 %d 곳" % (
        (look_floor & rF).sum(), (floor_vis(look_pose) & rF).sum(),
        (look_vita[:, 0] & rV).sum(), (look_vita[:, 1] & rV).sum(), (look_vita[:, 2] & rV).sum()))

    why = collections.Counter()
    rows = []
    S1 = list(range(90, 151, 10))            # 베이스 회전 (왼쪽). 오른쪽(30~80) 은 좌우 대칭
    for s1 in S1:
        for s2 in range(0, 181, 10):
            for s3 in range(0, 181, 10):
                for s4 in range(0, 181, 10):
                    s = [s1, s2, s3, s4, 90]
                    qq = K.servo_to_q(s)
                    if not K.in_limits(qq[:4], V.SERVO_MARGIN):
                        why["서보 여유(3도) 밖 - 0/180 끝"] += 1
                        continue
                    ok, w = V.check_pose(qq[:4], limits=False)
                    if not ok:
                        why["충돌: " + w] += 1
                        continue
                    pose = PF(qq[:4])
                    if pose["pitch"] < 95:
                        why["카메라가 수평 위를 봄 (바닥 안 보임)"] += 1
                        continue
                    if gripper_vis(pose, qq):
                        why["그리퍼가 화면을 가림"] += 1
                        continue
                    fv = floor_vis(pose)
                    if not (fv & rF).any():
                        why["집을 수 있는 바닥이 화면에 없음"] += 1
                        continue
                    why["후보 (경로 검사 전)"] += 1
                    rows.append(dict(s=s, pose=pose, fv=fv))
    print("\n탐색 %d 자세 (s1 %s, s2 · s3 · s4 0~180 10도, s5 90) 걸러진 이유:" % (sum(why.values()), S1))
    for k, n in why.most_common():
        print("  %-36s %6d" % (k, n))

    # 1 차: 바닥 기준 지표, 2 차: 상위 자세만 비타500 계산
    for r in rows:
        r["cam_z"] = r["pose"]["cam"][2]
        r["floor"] = int((r["fv"] & rF).sum())
        r["union"] = int(((r["fv"] | look_floor) & rF).sum())
        r["added"] = int((r["fv"] & ~look_floor & rF).sum())
    pick = {}
    for key in ("cam_z", "floor", "union", "added"):
        pick[key] = sorted(rows, key=lambda r: -r[key])[:40]
    pool = {tuple(r["s"]): r for v in pick.values() for r in v}
    for p in ([90, 115, 5, 5, 90], [90, 120, 5, 5, 90], [90, 125, 5, 5, 90], [90, 130, 5, 5, 90]):
        qq = K.servo_to_q(p)
        pose = PF(qq[:4])
        fv = floor_vis(pose)
        pool[tuple(p)] = dict(s=p, pose=pose, fv=fv, cam_z=pose["cam"][2], floor=int((fv & rF).sum()),
                              union=int(((fv | look_floor) & rF).sum()), added=int((fv & ~look_floor & rF).sum()))
    for r in pool.values():
        vv = vita_vis(r["pose"])
        r["cap"], r["lab"], r["full"] = [int((vv[:, i] & rV).sum()) for i in range(3)]
        r["cap_u"] = int(((vv[:, 0] | look_vita[:, 0]) & rV).sum())
        r["lab_u"] = int(((vv[:, 1] | look_vita[:, 1]) & rV).sum())
        r["full_u"] = int(((vv[:, 2] | look_vita[:, 2]) & rV).sum())
        r["path"] = V.path_safe(LOOK, r["s"])[0] and V.path_safe(r["s"], LOOK)[0]
        r["diff"] = max(abs(a - b) for a, b in zip(r["s"], LOOK))
        r["view_x"] = (FL[r["fv"]][:, 0].min(), FL[r["fv"]][:, 0].max()) if r["fv"].any() else (0, 0)
        r["view_y"] = (FL[r["fv"]][:, 1].min(), FL[r["fv"]][:, 1].max()) if r["fv"].any() else (0, 0)

    def show(title, key):
        cand = sorted([r for r in pool.values() if r["path"]], key=lambda r: -r[key])[:3]
        print("\n== %s (LOOK 왕복 경로 안전한 것 중 상위 3)" % title)
        for r in cand:
            print("  %-20s 렌즈 (%3.0f,%4.0f,%3.0f) 수직에서 %3.0f도 | 바닥 x %3.0f~%3.0f y %4.0f~%4.0f | 보임 %3d cm2, LOOK 합집합 %3d (+%3d) |"
                  " 비타 뚜껑 %3d(합 %3d) 라벨 %3d(합 %3d) 전체 %3d(합 %3d) | LOOK 차 %3.0f" % (
                      r["s"], r["pose"]["cam"][0], r["pose"]["cam"][1], r["pose"]["cam"][2], 180 - r["pose"]["pitch"],
                      r["view_x"][0], r["view_x"][1], r["view_y"][0], r["view_y"][1], r["floor"], r["union"], r["added"],
                      r["cap"], r["cap_u"], r["lab"], r["lab_u"], r["full"], r["full_u"], r["diff"]))
    show("렌즈 높이 최대", "cam_z")
    show("작업대 관측 면적 최대 (단일 자세)", "floor")
    show("LOOK 과 합집합 최대 (= LOOK 이 못 보던 곳 추가 최대)", "added")
    show("비타500 라벨(옆면) 보이는 위치 최대", "lab")
    show("비타500 병 전체 보이는 위치 최대", "full")
    print("\n== 지금까지의 후보 (시험한 1, 2 와 후보4)")
    for p in ([90, 120, 5, 5, 90], [90, 125, 5, 5, 90], [90, 130, 5, 5, 90], [90, 115, 5, 5, 90]):
        r = pool[tuple(p)]
        print("  %-20s 렌즈 높이 %3.0f 수직에서 %3.0f도 | 보임 %3d, 합집합 %3d (+%3d) | 비타 뚜껑 %3d 라벨 %3d 전체 %3d | 경로 %s" % (
            p, r["pose"]["cam"][2], 180 - r["pose"]["pitch"], r["floor"], r["union"], r["added"], r["cap"], r["lab"], r["full"],
            "안전" if r["path"] else "X"))
    print("\n(단위: 바닥 = 집을 수 있는 10 mm 칸 = cm2, 비타 = 20 mm 간격 위치 수. 합 = LOOK 과 둘 중 하나라도 보이는 수)")


if __name__ == "__main__":
    main()
