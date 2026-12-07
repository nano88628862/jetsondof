#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""LOOK_WIDE 후보 비교용 화면 기록 (모터 없음). 실행 중인 촬영 웹(8090)의 현재 화면 + AI 예측 + 서보(원시 펄스) 를 저장
  python3 tools/wide_snap.py LOOK          -> log/wide_cmp/LOOK_<시각>.jpg / .json
  python3 tools/wide_snap.py sheet         -> log/wide_cmp/sheet.jpg (저장된 것 나란히)
"""
import glob
import json
import os
import sys
import time
import urllib.request

import cv2
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import observe_poses as OP  # noqa: E402

OUT = os.path.join(HERE, "log", "wide_cmp")


def main():
    if not os.path.isdir(OUT):
        os.makedirs(OUT)
    tag = sys.argv[1] if len(sys.argv) > 1 else "snap"
    if tag == "sheet":
        fs = sorted(glob.glob(os.path.join(OUT, "*.jpg")))
        fs = [f for f in fs if not f.endswith("sheet.jpg")]
        tiles = []
        for f in fs:
            im = cv2.resize(cv2.imread(f), (480, 360))
            m = json.load(open(f[:-4] + ".json"))
            cv2.rectangle(im, (0, 0), (480, 44), (0, 0, 0), -1)
            cv2.putText(im, "%s %s" % (m["tag"], m["servo"]), (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.putText(im, ", ".join(m["ai_pred"])[:70], (5, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
            tiles.append(im)
        while len(tiles) % 2:
            tiles.append(np.zeros_like(tiles[0]))
        sheet = np.vstack([np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles), 2)])
        cv2.imwrite(os.path.join(OUT, "sheet.jpg"), sheet)
        print(os.path.join(OUT, "sheet.jpg"))
        return
    ang = OP.Reader(True).read()
    c = OP.classify(ang, OP.load_poses())
    jpg = urllib.request.urlopen("http://127.0.0.1:8090/snapshot.jpg", timeout=5).read()
    st = json.loads(urllib.request.urlopen("http://127.0.0.1:8090/api/raw_state", timeout=5).read().decode())
    name = "%s_%s" % (tag, time.strftime("%H%M%S"))
    open(os.path.join(OUT, name + ".jpg"), "wb").write(jpg)
    rec = dict(tag=tag, servo=ang, pose=c["text"], ai_pred=st["ai_pred"], t=time.strftime("%Y-%m-%dT%H:%M:%S"))
    json.dump(rec, open(os.path.join(OUT, name + ".json"), "w"), ensure_ascii=False)
    print(json.dumps(rec, ensure_ascii=False))
    print(os.path.join(OUT, name + ".jpg"))


if __name__ == "__main__":
    main()
