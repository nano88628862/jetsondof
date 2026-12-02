#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""저장된 원본 사진으로 두 엔진(v7b / v9) 비교 (카메라 · 모터 사용 안 함, 기본 엔진 설정 변경 없음)

  cd ~/project/vlm
  python3 tools/engine_ab_images.py log/view_cmp/objects            # 하위 폴더의 *_raw.jpg 모두
  python3 tools/engine_ab_images.py log/view_cmp/objects/S1 --conf 0.25

결과: 사진마다 두 엔진의 검출 (클래스 conf 박스) + 나란히 그림 <사진>_ab.jpg
"""
import argparse
import glob
import json
import os
import sys

import cv2
import numpy as np

YOLO_DIR = os.path.expanduser("~/project/USB-Camera/custom")
sys.path.insert(0, YOLO_DIR)
from trt_yolo import TrtYolo  # noqa: E402

ENG = [("v7b", "models/yolo11n_set_v7b_fp16.engine", "models/data_set_v7b.yaml"),
       ("v9", "models/yolo11n_set_v9_fp16.engine", "models/data_set_v9.yaml")]


def draw(img, dets, names, title):
    im = img.copy()
    for c, s, b in dets:
        x1, y1, x2, y2 = [int(v) for v in b]
        cv2.rectangle(im, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(im, "%s %.2f" % (names[c], s), (x1, max(14, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    cv2.rectangle(im, (0, 0), (640, 24), (0, 0, 0), -1)
    cv2.putText(im, title, (5, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    return im


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--conf", type=float, default=0.25)
    a = ap.parse_args()
    files = sorted(glob.glob(os.path.join(a.dir, "**", "*_raw.jpg"), recursive=True))
    if not files:
        sys.exit("*_raw.jpg 없음: %s" % a.dir)
    dets = {}
    for tag, e, y in ENG:
        d = TrtYolo(os.path.join(YOLO_DIR, e), os.path.join(YOLO_DIR, y), conf_thres=a.conf)
        names = [d.names[k] for k in sorted(d.names)] if isinstance(d.names, dict) else list(d.names)
        d.detect(np.full((480, 640, 3), 114, np.uint8))
        for f in files:
            dets[(tag, f)] = (d.detect(cv2.imread(f))[0], names)
        d.close()
    out = {}
    for f in files:
        img = cv2.imread(f)
        rel = os.path.relpath(f, a.dir)
        tiles, rec = [], {}
        for tag, _, _ in ENG:
            ds, names = dets[(tag, f)]
            rec[tag] = [dict(cls=names[c], conf=round(float(s), 2), box=[int(v) for v in b]) for c, s, b in sorted(ds, key=lambda x: -x[1])]
            tiles.append(draw(img, ds, names, "%s  %s" % (tag, rel)))
        cv2.imwrite(f.replace("_raw.jpg", "_ab.jpg"), np.hstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 85])
        out[rel] = rec
        print("== %s" % rel)
        for tag, _, _ in ENG:
            print("   %-4s %s" % (tag, ", ".join("%s %.2f" % (r["cls"], r["conf"]) for r in rec[tag]) or "-"))
    json.dump(out, open(os.path.join(a.dir, "engine_ab.json"), "w"), ensure_ascii=False, indent=1)
    print("저장:", os.path.join(a.dir, "engine_ab.json"), "+ 사진마다 *_ab.jpg (왼쪽 v7b / 오른쪽 v9)")


if __name__ == "__main__":
    main()
