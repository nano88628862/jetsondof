#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""H.npy 로 구한 좌표로 팔이 정말 가는지 시험 (보드가 캘리브레이션 자리에 그대로 있어야 함)

  cd ~/project/vlm
  python3 tools/h_check.py                 # 화면의 마커 중 퍼져 있는 5 개, 각 20 mm 위에서 5 초 멈춤
  python3 tools/h_check.py --z 30 --pause 8 --ids 69 79 84

1) LOOK 에서 촬영 -> ArUco 마커 중심 픽셀
2) 픽셀 -> H.npy -> 베이스 좌표 (z = 0, 보드 면)  ... 보드 실제 좌표와의 차이 = H 오차
3) 그리퍼 끝을 그 좌표 z mm 위로 이동 -> 멈춘 동안 끝이 마커 중심 위에 있는지 눈으로 확인 ... 팔(기구학) 오차까지 포함
끝나면 LOOK 으로 돌아간다. 카메라는 하나라 다른 카메라 프로그램은 꺼져 있어야 함.
"""
import argparse
import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
os.chdir(HERE)
import calib_board as B  # noqa: E402
import calib_homography as CH  # noqa: E402


def pick_spread(centers, n):
    """화면에 고루 퍼진 마커 n 개: 가운데에 가까운 것 1 개 + 네 귀퉁이 쪽"""
    ids = list(centers)
    if len(ids) <= n:
        return ids
    pts = np.array([centers[i] for i in ids])
    c = pts.mean(axis=0)
    out = [ids[int(np.argmin(np.linalg.norm(pts - c, axis=1)))]]
    for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
        score = (pts[:, 0] - c[0]) * sx + (pts[:, 1] - c[1]) * sy
        k = ids[int(np.argmax(score))]
        if k not in out:
            out.append(k)
        if len(out) >= n:
            break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--z", type=float, default=20.0, help="마커 위 그리퍼 끝 높이 (mm)")
    ap.add_argument("--pause", type=float, default=5.0, help="각 점에서 멈추는 시간 (s)")
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--ids", type=int, nargs="*", default=None, help="이 마커들만")
    ap.add_argument("--homography", default="H.npy")
    a = ap.parse_args()
    if a.z < 10:
        sys.exit("--z 는 10 mm 이상 (보드에 닿지 않게)")
    import dofbot_arm as arm
    import vision as Vi
    H = np.load(a.homography)
    arm.move_pose(arm.LOOK)
    time.sleep(0.8)
    cap = Vi.open_camera(0)
    img = Vi.fresh_frame(cap, 8)
    cap.release()
    if img is None:
        sys.exit("카메라 프레임 없음")
    found = CH.detect_aruco(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    centers = {k: v.mean(axis=0) for k, v in found.items() if k in B.CORNERS}
    if not centers:
        sys.exit("보드 마커가 안 보임 (보드 위치 · 조명 확인)")
    ids = [i for i in (a.ids or pick_spread(centers, a.n)) if i in centers]
    print("보이는 마커 %d 개, 시험할 마커 %s, 그리퍼 끝 높이 %.0f mm" % (len(centers), ids, a.z))
    rows = []
    for k in ids:
        u, v = centers[k]
        x, y = CH.pix2base(H, u, v)
        tx, ty = B.marker_center(k)
        rows.append((k, u, v, x, y, tx, ty))
        print("  id %2d  pixel (%3.0f, %3.0f) -> H (%6.1f, %6.1f)  보드 (%6.1f, %6.1f)  H 오차 %.1f mm"
              % (k, u, v, x, y, tx, ty, np.hypot(x - tx, y - ty)))
    out = img.copy()
    for k, u, v, x, y, tx, ty in rows:
        cv2.drawMarker(out, (int(u), int(v)), (0, 0, 255), cv2.MARKER_CROSS, 20, 2)
        cv2.putText(out, "%d" % k, (int(u) + 6, int(v) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    cv2.imwrite("/tmp/h_check.jpg", out)
    try:
        for k, u, v, x, y, tx, ty in rows:
            print("-> id %d 위 (%.1f, %.1f, %.0f) mm 로 이동, %.0f 초 멈춤" % (k, x, y, a.z, a.pause))
            if not arm.move_xyz(x, y, a.z):
                print("   이동 거부 (IK 해 없음 / 작업 영역 밖)")
                continue
            time.sleep(a.pause)
    finally:
        arm.move_pose(arm.LOOK)
        print("LOOK 복귀. 표시 영상: /tmp/h_check.jpg")


if __name__ == "__main__":
    main()
