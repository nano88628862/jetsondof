# -*- coding: utf-8 -*-
"""관측 자세에서 평면 호모그래피 H (픽셀 -> 베이스 mm) 를 구해 H.npy 로 저장

사용법 (Jetson):  python3 calib_homography.py            # 카메라에서 촬영
        (PC 검증): python3 calib_homography.py image.png  # 저장된 영상 사용

보드: calib_board_A4.pdf (calib_board.py 가 만든 촘촘한 ArUco 보드, id 50~97) 를 A4 가로 100 % 로 인쇄해
      아래 변이 베이스 회전축에서 정면 100 mm, 가운데 눈금이 y = 0 이 되게 놓는다.
      손목 카메라는 LOOK 에서 바닥을 가로 약 135 mm 만 보므로, 화면에 보이는 마커들의 모서리 전부로 H 를 구한다
      (최소 2 개, 화면 전체에 퍼져 보일수록 정확).
      예전 시트(calib_sheet_A4.pdf, id 0~3)도 보이는 만큼 함께 쓴다.

ArUco 를 쓸 수 없으면 --click 으로 WORLD 의 네 마커 중심을 마우스로 찍는다.
SSH 처럼 화면이 없으면 --click 은 calib_frame.png 만 저장한다 ->
  모니터의 화면 번호를 `who` 로 확인 (예: nano8 :1) 후  DISPLAY=:1 python3 calib_homography.py --click
  또는 PC 에서  python calib_homography.py calib_frame.png --click
  또는         python3 calib_homography.py calib_frame.png --pts u0,v0 u1,v1 u2,v2 u3,v3
"""
import os
import sys
import numpy as np
import cv2

import calib_board as B

# --click / --pts / homography_move --check 에 쓰는 네 점: 보드 마커 중심 (베이스 mm). 이 순서로 찍는다
WORLD = {}
for _mid in (60, 84, 87, 63):                # 가까운-왼쪽, 먼-왼쪽, 먼-오른쪽, 가까운-오른쪽
    WORLD[_mid] = B.marker_center(_mid)
# 예전 시트(calib_sheet_A4.pdf) 의 마커 중심
OLD_WORLD = {0: (127.0, 86.5), 1: (283.0, 86.5), 2: (283.0, -86.5), 3: (127.0, -86.5)}

FRAME = "calib_frame.png"                    # 카메라로 찍은 관측 영상 저장 이름
RESULT = "calib_result.png"                  # 검출 + 되돌려 본 결과 그림
RANSAC_MM = 3.0                              # 이보다 어긋나는 점은 버린다 (mm)


def grab(argv):
    if "--pts" in argv:                      # --pts 뒤의 좌표는 파일 이름이 아니다
        argv = argv[:argv.index("--pts")]
    files = [a for a in argv if not a.startswith("--")]
    if files:
        img = cv2.imread(files[0])
        if img is None:
            sys.exit("영상을 읽을 수 없음: %s" % files[0])
        return img
    import dofbot_arm as arm
    arm.move_pose(arm.LOOK)
    cap = None
    for idx in (0, 1):                       # 재부팅하면 카메라가 /dev/video1 로 잡히기도 한다
        if not os.path.exists("/dev/video%d" % idx):
            continue
        cap = cv2.VideoCapture(idx)
        if cap.isOpened():
            print("카메라 /dev/video%d" % idx)
            break
        cap.release()
        cap = None
    if cap is None:
        sys.exit("카메라를 열 수 없음 (/dev/video0, video1). 다른 프로그램이 쓰고 있는지 확인: fuser -v /dev/video*")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    img = None
    for _ in range(10):                      # 노출이 안정될 때까지 몇 장 버린다
        ok, frame = cap.read()
        if ok and frame is not None and frame.ndim == 3:
            img = frame
    cap.release()
    if img is None:
        sys.exit("카메라 프레임을 받지 못함. 다른 프로그램(예: detect_web.py)이 카메라를 쓰고 있으면 종료 후 다시 실행")
    cv2.imwrite(FRAME, img)                  # 나중에 PC 에서 --click 으로 다시 쓸 수 있게
    return img


def detect_aruco(gray):
    """{id: 4x2 모서리 (픽셀)}.  DICT_4X4_100 은 앞 50 개가 DICT_4X4_50 과 같아 예전 시트도 잡힌다"""
    ar = cv2.aruco
    dic_id = getattr(ar, B.DICT_NAME)
    if hasattr(ar, "ArucoDetector"):         # OpenCV 4.7 이상
        det = ar.ArucoDetector(ar.getPredefinedDictionary(dic_id))
        corners, ids, _ = det.detectMarkers(gray)
    else:                                    # OpenCV 3.2 ~ 4.6 (Jetson)
        corners, ids, _ = ar.detectMarkers(gray, ar.Dictionary_get(dic_id))
    if ids is None:
        return {}
    return {int(i): c.reshape(4, 2) for i, c in zip(ids.flatten(), corners)}


def click_points(img):
    pts = []
    order = ["id %d (%g, %g)" % ((m,) + tuple(WORLD[m])) for m in WORLD]
    win = "click: " + ", ".join(str(m) for m in WORLD)
    print("마커 중심을 이 순서로 클릭:", " -> ".join(order))

    def on_mouse(ev, u, v, flags, param):
        if ev == cv2.EVENT_LBUTTONDOWN and len(pts) < 4:
            pts.append((u, v))
            print("%s -> (%d, %d)" % (order[len(pts) - 1], u, v))

    if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
        # SSH 접속처럼 화면이 없으면 창을 띄울 수 없다 -> 영상만 저장하고 안내
        cv2.imwrite(FRAME, img)
        sys.exit("화면(DISPLAY)이 없어 --click 창을 띄울 수 없음. 영상을 %s 로 저장했다.\n"
                 " 방법 1) PC 로 가져와서: python calib_homography.py %s --click  -> 생긴 H.npy 를 Jetson 으로 복사\n"
                 " 방법 2) 픽셀 좌표를 직접 넣기: python3 calib_homography.py %s --pts u0,v0 u1,v1 u2,v2 u3,v3\n"
                 " 방법 3) Jetson 모니터에 띄우기: `who` 로 화면 번호 확인 (예: nano8 :1) 후\n"
                 "         DISPLAY=:1 python3 calib_homography.py --click"
                 % (FRAME, FRAME, FRAME))
    cv2.namedWindow(win)
    cv2.setMouseCallback(win, on_mouse)
    while len(pts) < 4:
        cv2.imshow(win, img)
        if cv2.waitKey(30) == 27:
            break
    cv2.destroyAllWindows()
    return [(np.float32(p), WORLD[m]) for p, m in zip(pts, WORLD)]


def aruco_pairs(img):
    """검출된 마커 -> (픽셀, 베이스 mm) 점 쌍.  새 보드는 모서리 4 개, 예전 시트는 중심"""
    found = detect_aruco(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    pairs, used, unknown = [], [], []
    for mid, c in sorted(found.items()):
        if mid in B.CORNERS:
            pairs += list(zip(c, B.CORNERS[mid]))
        elif mid in OLD_WORLD:
            pairs.append((c.mean(axis=0), OLD_WORLD[mid]))
        else:
            unknown.append(mid)
            continue
        used.append(mid)
    print("찾은 마커 %d 개: %s" % (len(used), used))
    if unknown:
        print("  (보드에 없는 id 무시: %s)" % unknown)
    return pairs, found, used


def draw_result(img, H, found, used, pairs, inl):
    out = img.copy()
    for mid in used:
        c = found[mid].astype(int)
        cv2.polylines(out, [c.reshape(-1, 1, 2)], True, (0, 200, 0), 2)
        cv2.putText(out, str(mid), tuple(c[0]), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 160, 0), 1)
    Hi = np.linalg.inv(H)                    # 베이스 20 mm 격자를 영상에 되돌려 그린다
    for x in range(100, 321, 20):
        for y in range(-140, 141, 20):
            p = Hi @ np.array([x, y, 1.0])
            u, v = p[0] / p[2], p[1] / p[2]
            if 0 <= u < img.shape[1] and 0 <= v < img.shape[0]:
                cv2.circle(out, (int(u), int(v)), 2, (40, 90, 240), -1)
                if x % 40 == 0 and y % 40 == 0:
                    cv2.putText(out, "%d,%d" % (x, y), (int(u) + 3, int(v) - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (40, 90, 240), 1)
    for (p, _), ok in zip(pairs, inl):
        if not ok:
            cv2.drawMarker(out, (int(p[0]), int(p[1])), (0, 0, 255), cv2.MARKER_TILTED_CROSS, 10, 2)
    cv2.imwrite(RESULT, out)


def main(argv):
    img = grab(argv)
    found, used = {}, []
    if "--pts" in argv:
        vals = argv[argv.index("--pts") + 1:argv.index("--pts") + 5]
        pairs = [(np.float32([float(t) for t in s.split(",")]), WORLD[m]) for s, m in zip(vals, WORLD)]
    elif "--click" in argv:
        pairs = click_points(img)
    else:
        pairs, found, used = aruco_pairs(img)
    if len(pairs) < 4:
        print("점이 부족하다 (%d 개). 보드 마커가 화면에 2 개 이상 보여야 한다 (조명, 가림, 보드 위치 확인)" % len(pairs))
        return
    px = np.float32([p for p, _ in pairs])
    wd = np.float32([w for _, w in pairs])
    H, mask = cv2.findHomography(px, wd, cv2.RANSAC, RANSAC_MM)
    if H is None:
        print("H 를 구하지 못함 (점들이 한 줄에 있거나 너무 적다)")
        return
    inl = mask.ravel().astype(bool) if mask is not None else np.ones(len(pairs), bool)
    proj = cv2.perspectiveTransform(px.reshape(-1, 1, 2), H).reshape(-1, 2)
    err = np.linalg.norm(proj - wd, axis=1)
    np.save("H.npy", H)

    print("점 %d 개 중 %d 개 사용,  오차 평균 %.2f mm, 최대 %.2f mm"
          % (len(pairs), inl.sum(), err[inl].mean(), err[inl].max()))
    if (~inl).any():
        print("  버린 점 %d 개 (오차 > %.0f mm)" % ((~inl).sum(), RANSAC_MM))
    if found:
        draw_result(img, H, found, used, pairs, inl)
        print("결과 그림:", RESULT, "(빨간 점 = 베이스 20 mm 격자를 되돌려 그린 것. 종이 위치와 맞아야 함)")
    else:
        for (p, w), e in zip(pairs, err):
            print("pixel (%.0f, %.0f) -> 기준 (%.1f, %.1f) mm, 오차 %.1f mm" % (p[0], p[1], w[0], w[1], e))
    h, w = img.shape[:2]                     # 화면이 덮는 바닥 범위
    c = cv2.perspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2), H).reshape(-1, 2)
    print("화면 네 귀퉁이 -> 바닥 (mm):", "  ".join("(%.0f, %.0f)" % tuple(p) for p in c))
    span = np.ptp(wd[inl], axis=0)
    if span.min() < 60:
        print("주의: 기준점이 %.0f x %.0f mm 범위에만 있다. 이 밖은 외삽이라 오차가 커질 수 있다" % tuple(span))
    print("H.npy 저장 완료")


def pix2base(H, u, v, h=0.0, cam=None):
    """픽셀 -> 베이스 좌표 (mm).
    h   : 픽셀이 가리키는 점의 높이 (예: bbox 중심이면 물체 높이의 절반)
    cam : 관측 자세에서 카메라 렌즈의 베이스 좌표 (cx, cy, cz) mm. 높이 보정에 필요
    """
    p = H @ np.array([u, v, 1.0])
    x, y = p[0] / p[2], p[1] / p[2]
    if h and cam is not None:
        k = (cam[2] - h) / cam[2]            # 닮은 삼각형
        x, y = cam[0] + (x - cam[0]) * k, cam[1] + (y - cam[1]) * k
    return x, y


if __name__ == "__main__":
    main(sys.argv[1:])
