#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""원목 큐브 색상 증강 '가능성 검토용' 시제품 (학습에 쓰지 않음, 미리보기만)

  python3 tools/cube_color_aug.py 사진.jpg 라벨.txt --cls 2 --out /tmp/cube_aug
  python3 tools/cube_color_aug.py 사진.jpg --box x1 y1 x2 y2 --out /tmp/cube_aug

방법: 큐브 박스 안을 GrabCut(vision.segment) 으로 물체 마스크를 만든 뒤,
      마스크 안에서 '채도 높은(칠해진)' 픽셀의 색상(H)만 목표 색으로 회전. 채도 낮은 픽셀(흰 수정테이프 · 그림자 ·
      흰 스티커)과 박스 밖(배경 · 다른 물체)은 그대로 -> 결함 영역 보존, 박스 · 라벨 그대로.
결과: 원본 | yellow | red | purple 를 가로로 붙인 미리보기 1장 + 결함 영역 변화량 출력.
"""
import argparse
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import vision as Vi  # noqa: E402

TARGET_H = {"yellow": 27, "red": 2, "purple": 140}       # OpenCV H (0~179)


def recolor(img, mask, target_h, sat_min=70):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = (mask > 0) & (hsv[..., 1] >= sat_min)
    if not m.any():
        return img.copy(), m
    src_h = int(np.median(hsv[..., 0][m]))
    out = hsv.copy()
    h = out[..., 0].astype(np.int32)
    h[m] = (h[m] - src_h + target_h) % 180
    out[..., 0] = h.astype(np.uint8)
    res = cv2.cvtColor(out, cv2.COLOR_HSV2BGR)
    soft = cv2.GaussianBlur(m.astype(np.float32), (5, 5), 0)[..., None]   # 경계 부드럽게
    return (res * soft + img * (1 - soft)).astype(np.uint8), m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("label", nargs="?")
    ap.add_argument("--cls", type=int, default=2, help="큐브 클래스 id (v7b: cube=2, defective item=3)")
    ap.add_argument("--box", nargs=4, type=float)
    ap.add_argument("--out", default="/tmp/cube_aug")
    a = ap.parse_args()
    img = cv2.imread(a.image)
    H, W = img.shape[:2]
    boxes = []
    if a.box:
        boxes = [a.box]
    else:
        for l in open(a.label):
            p = l.split()
            if p and int(p[0]) == a.cls:
                cx, cy, w, h = [float(v) for v in p[1:5]]
                boxes.append([(cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H])
    if not boxes:
        sys.exit("큐브 박스 없음")
    os.makedirs(a.out, exist_ok=True)
    tiles = [img]
    for name, th in TARGET_H.items():
        cur = img.copy()
        for b in boxes:
            m = Vi.segment(cur, b)
            if m is None:
                print("GrabCut 실패:", b)
                continue
            x1, y1, x2, y2 = [int(v) for v in b]
            box_only = np.zeros_like(m)
            box_only[y1:y2, x1:x2] = m[y1:y2, x1:x2]           # 박스 밖은 절대 안 바꿈
            cur, changed = recolor(cur, box_only, th)
            lowsat = (box_only > 0) & ~changed
            diff_low = np.abs(cur.astype(int) - img.astype(int)).sum(2)[lowsat]
            outside = np.ones(m.shape, bool)
            outside[y1:y2, x1:x2] = False
            print("%-7s 바뀐 픽셀 %5d, 저채도(테이프 등) %5d 픽셀 평균 변화 %.1f, 박스 밖 변화 %d" % (
                name, changed.sum(), lowsat.sum(), diff_low.mean() if diff_low.size else 0,
                int(np.abs(cur.astype(int) - img.astype(int))[outside].sum())))
        tiles.append(cur)
    vis = np.hstack([cv2.resize(t, (320, 240)) for t in tiles])
    o = os.path.join(a.out, os.path.splitext(os.path.basename(a.image))[0] + "_aug.jpg")
    cv2.imwrite(o, vis)
    print("미리보기:", o)


if __name__ == "__main__":
    main()
