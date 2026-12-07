#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""LOOK 후보 자세 비교: 자세마다 ArUco 보드로 실제 화면이 덮는 바닥 범위를 잰다 (H.npy / LOOK 은 안 바꿈)

  cd ~/project/vlm
  python3 tools/look_sweep.py                                  # 기본 후보
  python3 tools/look_sweep.py --poses 90,124,0,0,90 90,128,0,0,90

자세마다: 서보 이동 -> 안정 대기 -> 촬영 -> ArUco(id 50~97) 로 H -> 오차 · 화면 네 귀퉁이 바닥 좌표 · 면적
결과: log/look_sweep/<s1_s2_s3_s4_s5>.jpg (마커 + 20 mm 격자), H_<...>.npy, summary.json
끝나면 지금의 dofbot_arm.LOOK 으로 돌아간다. 카메라는 하나라 detect_web / capture_web 이 꺼져 있어야 함.
"""
import argparse
import json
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

OUT = os.path.join(HERE, "log", "look_sweep")
DEFAULT = ["90,120,0,0,90", "90,124,0,0,90", "90,128,0,0,90", "90,132,0,0,90", "90,136,0,0,90",
           "90,124,4,0,90", "90,120,4,0,90"]
WORK = np.float32([[130, -120], [290, -120], [290, 120], [130, 120]])   # 집기에 쓰는 바닥 영역 (mm)


def open_cam():
    for idx in (0, 1):
        if not os.path.exists("/dev/video%d" % idx):
            continue
        cap = cv2.VideoCapture(idx)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            print("카메라 /dev/video%d" % idx)
            return cap
        cap.release()
    sys.exit("카메라를 열 수 없음 (/dev/video0, video1)")


def grab(cap, n=12):
    img = None
    for _ in range(n):                        # 움직인 뒤 버퍼에 남은 옛 프레임을 버린다
        ok, f = cap.read()
        if ok and f is not None:
            img = f
    return img


def measure(img):
    pairs, found, used = CH.aruco_pairs(img)
    if len(pairs) < 8:
        return dict(markers=used, error="마커 부족 (%d 점)" % len(pairs)), None, found, pairs, None
    px = np.float32([p for p, _ in pairs])
    wd = np.float32([w for _, w in pairs])
    H, mask = cv2.findHomography(px, wd, cv2.RANSAC, CH.RANSAC_MM)
    if H is None:
        return dict(markers=used, error="H 실패"), None, found, pairs, None
    inl = mask.ravel().astype(bool)
    err = np.linalg.norm(cv2.perspectiveTransform(px.reshape(-1, 1, 2), H).reshape(-1, 2) - wd, axis=1)
    c = cv2.perspectiveTransform(np.float32([[0, 0], [639, 0], [639, 479], [0, 479]]).reshape(-1, 1, 2), H).reshape(-1, 2)
    area = float(cv2.contourArea(c))
    work, _ = cv2.intersectConvexConvex(np.float32(c), WORK)
    mm_far = float(np.linalg.norm(np.diff(cv2.perspectiveTransform(np.float32([[[320, 5]], [[321, 5]]]), H).reshape(-1, 2), axis=0)))
    mm_near = float(np.linalg.norm(np.diff(cv2.perspectiveTransform(np.float32([[[320, 474]], [[321, 474]]]), H).reshape(-1, 2), axis=0)))
    hull = cv2.convexHull(px[inl].reshape(-1, 1, 2))
    r = dict(markers=used, points=int(len(pairs)), inliers=int(inl.sum()),
             err_mean=round(float(err[inl].mean()), 2), err_max=round(float(err[inl].max()), 2),
             corners=[[round(float(a), 1), round(float(b), 1)] for a, b in c],
             area=round(area), work_area=round(float(work)), marker_cover=round(float(cv2.contourArea(hull)) / (640 * 480), 2),
             mm_per_px_far=round(mm_far, 3), mm_per_px_near=round(mm_near, 3))
    return r, H, found, pairs, inl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--poses", nargs="+", default=DEFAULT, help="s1,s2,s3,s4,s5 (deg)")
    ap.add_argument("--settle", type=float, default=1.5, help="이동 후 대기 (s)")
    a = ap.parse_args()
    import dofbot_arm as arm
    os.makedirs(OUT, exist_ok=True)
    cap = open_cam()
    summary = []
    try:
        for ps in a.poses:
            pose = [int(v) for v in ps.split(",")]
            tag = "_".join(str(v) for v in pose)
            print("\n== 자세", pose)
            arm.move_pose(pose)
            time.sleep(a.settle)
            img = grab(cap)
            if img is None:
                print("  촬영 실패"); continue
            r, H, found, pairs, inl = measure(img)
            r["pose"] = pose
            summary.append(r)
            CH.RESULT = os.path.join(OUT, tag + ".jpg")
            if H is not None:
                np.save(os.path.join(OUT, "H_%s.npy" % tag), H)
                CH.draw_result(img, H, found, r["markers"], pairs, inl)
                print("  점 %d/%d, 오차 평균 %.2f 최대 %.2f mm, 마커가 덮는 화면 %.0f %%"
                      % (r["inliers"], r["points"], r["err_mean"], r["err_max"], 100 * r["marker_cover"]))
                print("  귀퉁이 바닥:", "  ".join("(%.0f, %.0f)" % tuple(p) for p in r["corners"]))
                print("  면적 %d mm2, 집기 영역 안 %d mm2, mm/px 먼 쪽 %.2f 가까운 쪽 %.2f"
                      % (r["area"], r["work_area"], r["mm_per_px_far"], r["mm_per_px_near"]))
            else:
                cv2.imwrite(CH.RESULT, img)
                print(" ", r["error"])
    finally:
        cap.release()
        print("\nLOOK 복귀", arm.LOOK)
        arm.move_pose(arm.LOOK)
        with open(os.path.join(OUT, "summary.json"), "w") as f:
            json.dump(summary, f, ensure_ascii=False, indent=1)
        print("저장:", OUT)


if __name__ == "__main__":
    main()
