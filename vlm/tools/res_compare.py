#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""같은 장면 · 같은 자세에서 카메라 해상도별 실제 관측 범위 · 검출 · FPS 비교 (검출 전용, 모터 사용 안 함)

  cd ~/project/vlm && python3 tools/res_compare.py              # 640x480, 352x288, 320x240
결과: 화면 표 + /tmp/res_compare/ (해상도별 원본 · 검출 그림 · 나란히 비교 그림)

- 요청 해상도와 실제로 받은 프레임 크기를 따로 기록
- 관측 범위: 낮은 해상도 영상을 640x480 영상에 특징점으로 맞춰(영상 정합) 같은 화각을 축소한 것인지,
  가운데를 잘라낸 것인지 판정. 작업대 넓이는 그 결과를 H.npy(640x480 기준) 에 넣어 환산 (좌표 변환에는 쓰지 않음)
- 서보 각도는 시작 · 끝에 '읽기만' 해서 LOOK 인지 기록. dofbot_arm 은 import 하지 않음
- 끝나면 640x480 으로 다시 열어 확인하고 닫는다 (이후 프로그램은 각자 640x480 으로 연다)
"""
import json
import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.expanduser("~/project/USB-Camera/custom"))
from trt_yolo import TrtYolo  # noqa: E402

RES = [(640, 480), (352, 288), (320, 240)]
OUT = "/tmp/res_compare"
ENGINE = os.path.expanduser("~/project/USB-Camera/custom/models/yolo11n_set_v7b_fp16.engine")
YAML = os.path.expanduser("~/project/USB-Camera/custom/models/data_set_v7b.yaml")
LOOK = [90, 120, 0, 0, 90]


def read_servo():
    try:
        from dofbot_i2c import Arm_Device
        a = Arm_Device()
        return [a.Arm_serial_servo_read(i) for i in range(1, 6)]
    except Exception as e:
        return "읽기 실패: %s" % e


def open_cam(w, h):
    try:
        cap = cv2.VideoCapture(0, cv2.CAP_V4L2)          # OpenCV 3.4 이상
    except TypeError:                                    # OpenCV 3.2: 인자 1 개
        cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
    return cap


def fourcc_str(cap):
    v = int(cap.get(cv2.CAP_PROP_FOURCC))
    return "".join(chr((v >> 8 * i) & 0xFF) for i in range(4)) if v else "?"


def register(low, ref):
    """low 영상 -> ref(640x480) 영상 좌표로 가는 닮음 변환 (scale, tx, ty, 정합 점 수). 실패하면 None"""
    g1 = cv2.cvtColor(low, cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY)
    orb = cv2.ORB_create(2000)
    k1, d1 = orb.detectAndCompute(g1, None)
    k2, d2 = orb.detectAndCompute(g2, None)
    if d1 is None or d2 is None:
        return None
    m = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(d1, d2)
    m = sorted(m, key=lambda x: x.distance)[:300]
    if len(m) < 10:
        return None
    p1 = np.float32([k1[x.queryIdx].pt for x in m])
    p2 = np.float32([k2[x.trainIdx].pt for x in m])
    best = None
    # RANSAC: 축척(sx, sy 따로) + 이동 (가로 세로 비율이 다른 해상도(352x288) 도 다룸)
    rng = np.random.RandomState(0)
    for _ in range(500):
        i, j = rng.choice(len(p1), 2, replace=False)
        if abs(p1[i, 0] - p1[j, 0]) < 5 or abs(p1[i, 1] - p1[j, 1]) < 5:
            continue
        sx = (p2[i, 0] - p2[j, 0]) / (p1[i, 0] - p1[j, 0])
        sy = (p2[i, 1] - p2[j, 1]) / (p1[i, 1] - p1[j, 1])
        tx, ty = p2[i, 0] - sx * p1[i, 0], p2[i, 1] - sy * p1[i, 1]
        e = np.hypot(p1[:, 0] * sx + tx - p2[:, 0], p1[:, 1] * sy + ty - p2[:, 1])
        inl = e < 3.0
        if best is None or inl.sum() > best[0].sum():
            best = (inl, sx, sy, tx, ty)
    if best is None or best[0].sum() < 8:
        return None
    inl = best[0]
    A = np.column_stack([p1[inl, 0], np.ones(inl.sum())])
    sx, tx = np.linalg.lstsq(A, p2[inl, 0], rcond=-1)[0]
    A = np.column_stack([p1[inl, 1], np.ones(inl.sum())])
    sy, ty = np.linalg.lstsq(A, p2[inl, 1], rcond=-1)[0]
    return float(sx), float(sy), float(tx), float(ty), int(inl.sum())


def poly_area(P):
    P = np.asarray(P)
    return 0.5 * abs(np.dot(P[:, 0], np.roll(P[:, 1], 1)) - np.dot(P[:, 1], np.roll(P[:, 0], 1)))


def main():
    if not os.path.isdir(OUT):
        os.makedirs(OUT)
    Hm = np.load(os.path.join(HERE, "H.npy"))
    s0 = read_servo()
    print("시작 서보 (읽기만):", s0, " LOOK", LOOK)
    det = TrtYolo(ENGINE, YAML, conf_thres=0.25)
    names = [det.names[k] for k in sorted(det.names)] if isinstance(det.names, dict) else list(det.names)
    det.detect(np.full((480, 640, 3), 114, np.uint8))
    rows, frames = [], {}
    for w, h in RES:
        cap = open_cam(w, h)
        rw, rh = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        for _ in range(30):                                   # 노출 안정화
            cap.read()
        t0, n, shape = time.time(), 0, None
        while n < 60:
            ok, f = cap.read()
            if ok and f is not None:
                n += 1
                shape = f.shape
        fps_cap = n / (time.time() - t0)
        dets_all, t0 = [], time.time()
        last = None
        for _ in range(30):
            ok, f = cap.read()
            if not ok or f is None:
                continue
            d, _ = det.detect(f)
            dets_all.append(d)
            last = f
        fps_det = len(dets_all) / (time.time() - t0)
        fmt = fourcc_str(cap)
        cap.release()
        time.sleep(1.0)
        frames[(w, h)] = last
        cv2.imwrite(os.path.join(OUT, "raw_%dx%d.png" % (w, h)), last)
        vis = last.copy()
        for c, sc, b in dets_all[-1]:
            p1, p2 = (int(b[0]), int(b[1])), (int(b[2]), int(b[3]))
            cv2.rectangle(vis, p1, p2, (0, 255, 0), 1)
            cv2.putText(vis, "%s %.2f" % (names[c], sc), (p1[0], max(10, p1[1] - 3)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.35 if w < 600 else 0.5, (0, 255, 0), 1)
        cv2.imwrite(os.path.join(OUT, "det_%dx%d.jpg" % (w, h)), vis)
        # 프레임별 검출 요약 (conf>=0.5 기준 클래스 개수, conf>=0.25 전체)
        summ = {}
        for d in dets_all:
            for c, sc, b in d:
                k = names[c]
                summ.setdefault(k, []).append(sc)
        rows.append(dict(req="%dx%d" % (w, h), prop="%dx%d" % (rw, rh), got="%dx%d" % (shape[1], shape[0]) if shape else "-",
                         fmt=fmt, fps_cap=fps_cap, fps_det=fps_det, nframes=len(dets_all),
                         det={k: (len(v), float(np.mean(v)), float(np.min(v)), float(np.max(v))) for k, v in summ.items()},
                         per_frame=[len([1 for c, sc, b in d if sc >= 0.5]) for d in dets_all]))
    ref = frames[(640, 480)]
    print("\n%-9s %-13s %-11s %-5s %8s %10s" % ("요청", "드라이버 보고", "실제 프레임", "형식", "캡처FPS", "검출포함FPS"))
    for r in rows:
        print("%-9s %-13s %-11s %-5s %8.1f %10.1f" % (r["req"], r["prop"], r["got"], r["fmt"], r["fps_cap"], r["fps_det"]))
    print("\n관측 범위 (640x480 영상에 특징점 정합 -> 같은 화각을 축소했는지 / 잘라냈는지)")
    area_ref = poly_area([Hm.dot([u, v, 1.0])[:2] / Hm.dot([u, v, 1.0])[2] for u, v in ((0, 0), (639, 0), (639, 479), (0, 479))])
    for r in rows:
        w, h = [int(v) for v in r["got"].split("x")]
        if (w, h) == (640, 480):
            r["view"] = "기준 (H.npy 작업대 %.0f cm2)" % (area_ref / 100)
            print("  %-9s %s" % (r["req"], r["view"]))
            continue
        reg = register(frames[(int(r["req"].split("x")[0]), int(r["req"].split("x")[1]))], ref)
        if reg is None:
            r["view"] = "정합 실패"
            print("  %-9s 정합 실패" % r["req"])
            continue
        sx, sy, tx, ty, ninl = reg
        corners = [(tx, ty), (tx + sx * (w - 1), ty), (tx + sx * (w - 1), ty + sy * (h - 1)), (tx, ty + sy * (h - 1))]
        frac = (sx * w) * (sy * h) / (640.0 * 480.0)
        g = [Hm.dot([u, v, 1.0]) for u, v in corners]
        area = poly_area([p[:2] / p[2] for p in g])
        kind = "같은 화각을 축소" if frac > 0.95 else ("가운데 일부를 잘라냄" if frac < 0.9 else "거의 같은 화각")
        r["view"] = "%s: 640 영상의 %.0f%% 영역, 축척 x%.3f y%.3f, 원점 (%.0f, %.0f) px, 작업대 약 %.0f cm2 (정합 점 %d)" % (
            kind, 100 * frac, sx, sy, tx, ty, area / 100, ninl)
        print("  %-9s %s" % (r["req"], r["view"]))
    print("\n검출 (각 해상도 30 프레임, conf>=0.25 박스: 횟수 / 평균 / 최소~최대 conf)")
    for r in rows:
        print("  %-9s 프레임당 conf>=0.5 박스 수 %s" % (r["req"], sorted(set(r["per_frame"]))))
        for k, (n, m, lo, hi) in sorted(r["det"].items()):
            print("            %-18s %3d 회  평균 %.2f  (%.2f ~ %.2f)" % (k, n, m, lo, hi))
    # 나란히 비교 그림 (같은 높이로)
    tiles = []
    for w, h in RES:
        im = cv2.imread(os.path.join(OUT, "det_%dx%d.jpg" % (w, h)))
        im = cv2.resize(im, (int(im.shape[1] * 360.0 / im.shape[0]), 360))
        cv2.putText(im, "%dx%d" % (w, h), (5, 350), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        tiles.append(im)
    cv2.imwrite(os.path.join(OUT, "side_by_side.jpg"), np.hstack(tiles))
    det.close()
    # 640x480 복귀 확인
    cap = open_cam(640, 480)
    for _ in range(5):
        ok, f = cap.read()
    print("\n복귀: 640x480 요청 -> 실제 프레임 %s" % (("%dx%d" % (f.shape[1], f.shape[0])) if ok and f is not None else "읽기 실패"))
    cap.release()
    s1 = read_servo()
    print("끝 서보 (읽기만):", s1)
    with open(os.path.join(OUT, "result.json"), "w") as fh:
        json.dump(dict(servo_start=s0, servo_end=s1, rows=rows), fh, ensure_ascii=False, indent=1, default=str)
    print("그림:", os.path.join(OUT, "side_by_side.jpg"))


if __name__ == "__main__":
    main()
