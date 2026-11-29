# -*- coding: utf-8 -*-
"""YOLO(TensorRT) 로 물체를 찾아 그리퍼(손목 카메라)가 물체 쪽을 향하도록 팔을 움직인다.

시각 서보 (캘리브레이션 불필요):
    물체 bbox 중심이 화면 가운데로 오도록
      좌우 오차 -> 서보 1 (베이스 회전)
      상하 오차 -> 서보 4 (손목 굽힘, --yjoint 2 로 어깨 사용 가능)

사용법 (Jetson, ~/vlm):
    python3 yolo_track.py                        # 가장 확실한 물체 추적
    python3 yolo_track.py --cls ping_pong_ball   # 특정 클래스만
    python3 yolo_track.py --once                 # 가운데 맞추면 종료
    python3 yolo_track.py --dry                  # 팔은 안 움직이고 계산만 출력
    방향이 반대로 가면 --flip-x / --flip-y  (servo_dir_test.py 로 먼저 확인)

카메라는 한 프로세스만 쓸 수 있다: detect_web.py / capture_web.py 를 먼저 끌 것.
결과 영상은 /tmp/yolo_track.jpg 에 계속 덮어쓴다 (--show 면 창으로 표시).
"""
import argparse
import os
import sys
import time

import cv2

import dofbot_arm as arm
K = arm.K

YOLO_DIR = os.path.expanduser("~/project/USB-Camera/custom")
START = [90, 120, 0, 30, 90]           # 시작 자세 (LOOK 에서 손목만 30 도 세움: 위/아래 여유)
Z_MIN = 40.0                           # 그리퍼 끝 최저 높이 (mm, 기구학 계산값)
JOINT_RANGE = {1: (20, 160), 2: (100, 160), 4: (0, 80)}   # 추적 중 허용 서보 범위 (deg)


def tip_z(s5):
    return K.fk(K.servo_to_q(s5))[2]


def pick_target(dets, names, cls_name, prev):
    """원하는 클래스 중에서, 이전 목표와 가장 가까운 것 (처음이면 conf 최대)"""
    cand = [d for d in dets if cls_name is None or names[d[0]] == cls_name]
    if not cand:
        return None

    def center(d):
        x1, y1, x2, y2 = d[2]
        return (x1 + x2) / 2.0, (y1 + y2) / 2.0

    if prev is None:
        return max(cand, key=lambda d: d[1])
    return min(cand, key=lambda d: (center(d)[0] - prev[0]) ** 2 + (center(d)[1] - prev[1]) ** 2)


def fresh_frame(cap, drop=4):
    """팔이 움직이는 동안 쌓인 오래된 프레임을 버리고 최신 프레임을 읽는다"""
    for _ in range(drop):
        cap.grab()
    ok, f = cap.read()
    return f if ok else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cls", default=None, help="추적할 클래스 이름 (기본: 모든 클래스)")
    ap.add_argument("--conf", type=float, default=0.5)
    ap.add_argument("--yjoint", type=int, default=4, choices=(2, 4), help="상하 오차에 쓸 서보")
    ap.add_argument("--kx", type=float, default=15.0, help="좌우 이득 (화면 끝 오차일 때 deg)")
    ap.add_argument("--ky", type=float, default=12.0, help="상하 이득")
    ap.add_argument("--max-step", type=float, default=8.0, help="한 번에 움직일 최대 각도 (deg)")
    ap.add_argument("--deadband", type=float, default=0.06, help="이 비율 이내면 가운데로 본다")
    ap.add_argument("--flip-x", action="store_true")
    ap.add_argument("--flip-y", action="store_true")
    ap.add_argument("--once", action="store_true", help="가운데에 맞추면 종료")
    ap.add_argument("--dry", action="store_true", help="팔은 움직이지 않음")
    ap.add_argument("--show", action="store_true", help="화면 창으로 표시 (모니터 연결 시)")
    ap.add_argument("--cam", type=int, default=0)
    ap.add_argument("--yolo-dir", default=YOLO_DIR)
    a = ap.parse_args()

    sys.path.insert(0, a.yolo_dir)
    from trt_yolo import TrtYolo, draw, class_colors   # noqa: E402
    import capture_dataset as cd                       # noqa: E402

    det = TrtYolo(os.path.join(a.yolo_dir, "models", "best.engine"),
                  os.path.join(a.yolo_dir, "models", "data.yaml"), conf_thres=a.conf)
    if a.cls is not None and a.cls not in det.names:
        sys.exit("클래스 '{}' 없음. 가능한 값: {}".format(a.cls, det.names))
    colors = class_colors(det.names)
    print("클래스:", det.names, " 추적 대상:", a.cls or "전체")

    cap = cd.open_camera(a.cam, 640, 480)              # 사용 중이면 PID 안내 후 종료
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    s = list(START)
    if not a.dry:
        arm._send(s + [arm.GRIP_OPEN], 1500)
    sx = 1.0 if a.flip_x else -1.0       # 물체가 화면 오른쪽 -> 베이스를 오른쪽(서보1 감소)으로
    sy = 1.0 if a.flip_y else -1.0       # 물체가 화면 아래쪽 -> 손목을 아래로(서보4 감소)
    yj = a.yjoint
    prev, miss, centered = None, 0, 0
    print("추적 시작 ({}x{}). Ctrl+C 로 종료".format(W, H))
    try:
        while True:
            img = fresh_frame(cap)
            if img is None:
                print("프레임 읽기 실패")
                time.sleep(0.2)
                continue
            dets, _ = det.detect(img)
            tgt = pick_target(dets, det.names, a.cls, prev)
            draw(img, dets, det.names, colors)
            cv2.drawMarker(img, (W // 2, H // 2), (0, 0, 255), cv2.MARKER_CROSS, 30, 2)

            if tgt is None:
                miss += 1
                prev = None if miss > 5 else prev
                if miss % 10 == 1:
                    print("물체 없음")
            else:
                miss = 0
                c, conf, (x1, y1, x2, y2) = tgt
                u, v = (x1 + x2) / 2.0, (y1 + y2) / 2.0
                prev = (u, v)
                ex, ey = (u - W / 2.0) / (W / 2.0), (v - H / 2.0) / (H / 2.0)   # -1 ~ 1
                cv2.line(img, (W // 2, H // 2), (int(u), int(v)), (0, 255, 255), 2)

                if abs(ex) < a.deadband and abs(ey) < a.deadband:
                    centered += 1
                    print("[가운데] {} conf={:.2f}  서보 {}".format(det.names[c], conf, [int(round(x)) for x in s]))
                    if a.once and centered >= 2:
                        break
                else:
                    centered = 0
                    d1 = max(-a.max_step, min(a.max_step, sx * a.kx * ex)) if abs(ex) >= a.deadband else 0.0
                    dy = max(-a.max_step, min(a.max_step, sy * a.ky * ey)) if abs(ey) >= a.deadband else 0.0
                    new = list(s)
                    new[0] = min(max(s[0] + d1, JOINT_RANGE[1][0]), JOINT_RANGE[1][1])
                    lo, hi = JOINT_RANGE[yj]
                    new[yj - 1] = min(max(s[yj - 1] + dy, lo), hi)
                    z = tip_z(new)
                    if z < Z_MIN:                                  # 작업대에 너무 가까우면 상하 이동 취소
                        new[yj - 1] = s[yj - 1]
                        print("  [안전] 그리퍼 높이 {:.0f} mm < {:.0f} mm, 상하 이동 취소".format(z, Z_MIN))
                    step = max(abs(n - o) for n, o in zip(new, s))
                    print("{} conf={:.2f} 오차 x={:+.2f} y={:+.2f} -> 서보1 {:.0f}  서보{} {:.0f}".format(
                        det.names[c], conf, ex, ey, new[0], yj, new[yj - 1]))
                    if step >= 0.5:
                        if not a.dry:
                            arm._send(new + [arm._last[5]], max(150, step / arm.MAX_SPEED * 1000))
                        s = new
                    elif new != s:
                        print("  가동 범위 끝 - 더 움직일 수 없음")

            cv2.imwrite("/tmp/yolo_track.jpg", img)
            if a.show:
                cv2.imshow("yolo_track", img)
                if cv2.waitKey(1) == 27:
                    break
    except KeyboardInterrupt:
        print()
    finally:
        cap.release()
        det.close()
        if a.show:
            cv2.destroyAllWindows()
    print("종료. 마지막 서보:", [int(round(x)) for x in s])


if __name__ == "__main__":
    main()
