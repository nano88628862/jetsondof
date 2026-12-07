#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""베이스(서보 1)만 돌려 가며 ArUco 보드를 찍는다 -> 회전으로 H 를 옮길 수 있는지 / 여러 각도 합쳐 보정할 수 있는지 분석용
(H.npy / LOOK 은 안 바꿈)

  cd ~/project/vlm
  python3 tools/base_sweep.py                       # LOOK 자세에서 서보 1 = 90 80 70 90 100 110 90
  python3 tools/base_sweep.py --s1 90 75 60 90 105 120 90 --pose 90,124,0,0,90

저장: log/base_sweep/<순번>_s1_<각>.jpg (원본) , <순번>_s1_<각>.json (마커 id -> 픽셀 모서리 4 점, 명령 자세)
끝나면 dofbot_arm.LOOK 으로 돌아간다. 카메라는 하나라 detect_web / capture_web 이 꺼져 있어야 함.
"""
import argparse
import json
import os
import sys
import time

import cv2

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
os.chdir(HERE)
import calib_homography as CH  # noqa: E402

OUT = os.path.join(HERE, "log", "base_sweep")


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


def main():
    import dofbot_arm as arm
    ap = argparse.ArgumentParser()
    ap.add_argument("--s1", nargs="+", type=int, default=[90, 80, 70, 90, 100, 110, 90])
    ap.add_argument("--pose", default=None, help="s1,s2,s3,s4,s5 (s1 은 무시). 기본 dofbot_arm.LOOK")
    ap.add_argument("--settle", type=float, default=1.5)
    a = ap.parse_args()
    base = [int(v) for v in a.pose.split(",")] if a.pose else list(arm.LOOK)
    for s1 in a.s1:
        if not 20 <= s1 <= 160:
            sys.exit("서보 1 범위 밖: %d (20~160 만)" % s1)
    os.makedirs(OUT, exist_ok=True)
    for f in os.listdir(OUT):                 # 이전 결과 지우기 (이번 실행만 남김)
        os.remove(os.path.join(OUT, f))
    cap = open_cam()
    try:
        for i, s1 in enumerate(a.s1):
            pose = [s1] + base[1:]
            arm.move_pose(pose)
            time.sleep(a.settle)
            img = None
            for _ in range(12):
                ok, f = cap.read()
                if ok and f is not None:
                    img = f
            if img is None:
                print("촬영 실패", pose); continue
            tag = "%02d_s1_%d" % (i, s1)
            cv2.imwrite(os.path.join(OUT, tag + ".jpg"), img)
            found = CH.detect_aruco(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
            with open(os.path.join(OUT, tag + ".json"), "w") as fp:
                json.dump(dict(pose=pose, markers={str(k): v.tolist() for k, v in found.items()}), fp)
            print(tag, "자세", pose, "마커", len(found), sorted(found))
    finally:
        cap.release()
        print("LOOK 복귀", arm.LOOK)
        arm.move_pose(arm.LOOK)
        print("저장:", OUT)


if __name__ == "__main__":
    main()
