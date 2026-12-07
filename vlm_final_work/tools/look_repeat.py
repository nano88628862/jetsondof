#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""LOOK 재현성 분석 (모터 사용 안 함, H.npy 읽기만)

  cd ~/project/vlm
  python3 tools/look_repeat.py stability            # 지금부터 0 / 5 / 15 / 30 초 프레임의 마커 위치 변화 (카메라 필요, 촬영 웹 꺼짐)
  python3 tools/look_repeat.py compare              # 11-23 캘리브레이션 사진 / 최초 / 중간 / 최종 LOOK 비교

비교 항목 (공통 마커 기준): 픽셀 차이 평균 · RMSE · 최대, 닮음변환(배율 · 회전 · 이동), H.npy 로 바꾼 로봇 좌표 차이
"""
import json
import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import calib_homography as CH  # noqa: E402

D = os.path.join(HERE, "log", "view_cmp", "aruco")
SETS = [("11-23 캘리브레이션", os.path.join(HERE, "calib_frame.png"), None),
        ("최초 LOOK", os.path.join(D, "BASE_LOOK_raw.jpg"), os.path.join(D, "BASE_LOOK.json")),
        ("중간 LOOK (LEFT 뒤)", os.path.join(D, "LOOK_raw.jpg"), os.path.join(D, "LOOK.json")),
        ("최종 LOOK (RIGHT 뒤)", os.path.join(D, "LOOK_RET_raw.jpg"), os.path.join(D, "LOOK_RET.json"))]


def markers(img):
    return {k: v for k, v in CH.detect_aruco(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)).items() if 50 <= k < 98}


def compare_pair(ma, mb, Hm):
    com = sorted(set(ma) & set(mb))
    if len(com) < 2:
        return None
    A = np.vstack([ma[k] for k in com]).astype(np.float64)        # 모서리 4 점씩
    Bp = np.vstack([mb[k] for k in com]).astype(np.float64)
    d = np.hypot(*(Bp - A).T)
    # 닮음변환 B = s R (A - c) + c + t 를 최소제곱으로 직접 계산 (c = 화면 가운데. OpenCV 3.2 추정 함수에 의존하지 않음)
    c = np.array([320.0, 240.0])
    X, Y = A - c, Bp - c
    rows, rhs = [], []
    for (x, y), (u, v) in zip(X, Y):
        rows.append([x, -y, 1, 0])
        rhs.append(u)
        rows.append([y, x, 0, 1])
        rhs.append(v)
    p = np.linalg.lstsq(np.array(rows), np.array(rhs), rcond=-1)[0]
    M = np.array([[p[0], -p[1], p[2]], [p[1], p[0], p[3]]])
    resid = np.hypot(*((M[:, :2].dot(X.T)).T + M[:, 2] - Y).T)
    sc = float(np.hypot(p[0], p[1]))
    rot = float(np.degrees(np.arctan2(p[1], p[0])))

    def to_base(P):
        q = Hm.dot(np.column_stack([P, np.ones(len(P))]).T)
        return (q[:2] / q[2]).T
    db = np.hypot(*(to_base(Bp) - to_base(A)).T)
    return dict(n=len(com), ids=com, px_mean=float(d.mean()), px_rmse=float(np.sqrt((d ** 2).mean())), px_max=float(d.max()),
                mean_shift=(Bp - A).mean(0).tolist(), scale=sc, rot=rot, tx=float(M[0, 2]), ty=float(M[1, 2]),
                resid=float(np.sqrt((resid ** 2).mean())), mm_mean=float(db.mean()), mm_max=float(db.max()))


def cmd_compare():
    Hm = np.load(os.path.join(HERE, "H.npy"))
    data = []
    for name, img, js in SETS:
        im = cv2.imread(img)
        if im is None:
            print("없음:", name, img)
            continue
        servo = json.load(open(js))["servo"] if js and os.path.exists(js) else None
        data.append((name, markers(im), servo))
    print("서보 (원시 펄스, 실측):")
    for name, m, s in data:
        print("  %-20s %-34s 마커 %d개 %s" % (name, s if s else "(기록 없음)", len(m), sorted(m)))
    print("\n두 사진 비교 (공통 마커 모서리 기준. 앞 -> 뒤)")
    print("  %-44s %4s %9s %9s %9s %8s %8s %16s %12s" % ("비교", "마커", "px평균", "px RMSE", "px최대", "배율", "회전도", "이동(가운데) px", "H.npy mm 평균/최대") + "  나머지px")
    pairs = [(1, 2), (1, 3), (2, 3), (0, 1), (0, 3)]
    for i, j in pairs:
        if i >= len(data) or j >= len(data):
            continue
        r = compare_pair(data[i][1], data[j][1], Hm)
        if r is None:
            print("  %s -> %s: 공통 마커 부족" % (data[i][0], data[j][0]))
            continue
        print("  %-44s %4d %9.1f %9.1f %9.1f %8.3f %+8.2f %16s %5.1f / %5.1f" % (
            "%s -> %s" % (data[i][0], data[j][0]), r["n"], r["px_mean"], r["px_rmse"], r["px_max"], r["scale"], r["rot"],
            "(%+.1f,%+.1f)" % (r["tx"], r["ty"]), r["mm_mean"], r["mm_max"]) + "  %.1f" % r["resid"])


def cmd_stability(times=(0, 5, 15, 30)):
    import vision as Vi
    cap = Vi.open_camera(0)
    for _ in range(10):
        Vi.fresh_frame(cap, 2)
    t0 = time.time()
    ref = None
    print("지금 시각부터 측정 (복귀 직후가 아님)")
    for t in times:
        while time.time() - t0 < t:
            cap.grab()
            time.sleep(0.02)
        img = Vi.fresh_frame(cap, 3)
        m = markers(img)
        if ref is None:
            ref = m
            print("  +%2d 초: 마커 %d 개 (기준)" % (t, len(m)))
            continue
        com = sorted(set(ref) & set(m))
        d = np.hypot(*(np.vstack([m[k] for k in com]) - np.vstack([ref[k] for k in com])).T) if com else np.array([np.nan])
        print("  +%2d 초: 마커 %d 개, 기준 대비 모서리 이동 평균 %.2f px, 최대 %.2f px" % (t, len(m), np.nanmean(d), np.nanmax(d)))
    cap.release()


if __name__ == "__main__":
    c = sys.argv[1] if len(sys.argv) > 1 else ""
    if c == "compare":
        cmd_compare()
    elif c == "stability":
        cmd_stability()
    else:
        sys.exit(__doc__)
