# -*- coding: utf-8 -*-
"""영상에서 클릭한 곳으로 그리퍼를 보낸다 (실습 C-2)

왼쪽 클릭: 목표 지정 -> 좌표 출력,   g: 그 위치의 80 mm 높이로 이동,   p: 집기,   q: 종료
모터가 움직이기 전에 반드시 사람이 화면의 좌표를 확인한다.
"""
import numpy as np
import cv2
import dofbot_arm as arm
from calib_homography import pix2base

H = np.load("H.npy")
CAM = None            # 높이 보정을 쓰려면 (cx, cy, cz) mm 를 실측해서 넣는다
OBJ_H = 0.0           # 클릭한 점의 높이 (mm)
target = [None]


def on_mouse(ev, u, v, flags, param):
    if ev == cv2.EVENT_LBUTTONDOWN:
        x, y = pix2base(H, u, v, OBJ_H, CAM)
        target[0] = (u, v, x, y)
        print("pixel (%d, %d) -> base (%.0f, %.0f) mm" % (u, v, x, y))


def main():
    arm.move_pose(arm.LOOK)
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cv2.namedWindow("click")
    cv2.setMouseCallback("click", on_mouse)
    while True:
        ok, img = cap.read()
        if not ok:
            break
        if target[0]:
            u, v, x, y = target[0]
            cv2.drawMarker(img, (u, v), (40, 90, 240), cv2.MARKER_CROSS, 18, 2)
            cv2.putText(img, "(%.0f, %.0f) mm" % (x, y), (u + 10, v - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (40, 90, 240), 1)
        cv2.imshow("click", img)
        key = cv2.waitKey(30) & 0xFF
        if key == ord("q"):
            break
        if target[0] and key in (ord("g"), ord("p")):
            _, _, x, y = target[0]
            if key == ord("g"):
                arm.move_xyz(x, y, 80)
            else:
                arm.pick(x, y, 20)
            arm.move_pose(arm.LOOK)          # 다시 관측 자세로 (같은 H 를 쓰려면 필수)
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
