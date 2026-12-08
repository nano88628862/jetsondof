#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""불량 세부 종류: Gemini /inspect 정확도 · 응답 시간 (실제 손목 카메라 원본 사진 crop, 정답 = 사람이 입력한 종류). 모터 · 카메라 없음
  python3 tools/defect_vlm_eval.py [--n 49] [--out log/defect_vlm_eval.json]"""
from __future__ import print_function
import argparse, collections as C, io, json, os, sys, time
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE); os.chdir(HERE)
import cv2, numpy as np, inspector as IN
KIND = {"dent_ball": "ball", "dent_cup": "cup", "stain_cube": "cube", "no_cap_vita": "vita", "label_damage_vita": "vita"}
ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=0); ap.add_argument("--out", default="log/defect_vlm_eval.json"); a = ap.parse_args()
RAW = os.path.expanduser("~/project/vlm/retrain_raw/images")
items = json.load(io.open("log/defect_eval_set.json", encoding="utf-8"))
items = items[:a.n] if a.n else items
cnt, ts, rows = C.Counter(), [], []
for it in items:
    img = cv2.imread(os.path.join(RAW, it["img"] + ".jpg"))
    if img is None: continue
    t = time.time(); v = IN.inspect(img, it["box"], tag="eval " + it["img"]); dt = time.time() - t; ts.append(dt)
    pred = KIND.get(v.get("defect_kind"), "unknown")
    cnt[(it["truth"], pred)] += 1
    rows.append(dict(img=it["img"], truth=it["truth"], pred=pred, pc=v.get("physical_class"), q=v.get("quality"), kind=v.get("defect_kind"), judgeable=v.get("judgeable"), reason=v.get("reason"), s=round(dt, 2), err=v.get("error")))
io.open(a.out, "w", encoding="utf-8").write(json.dumps(rows, ensure_ascii=False, indent=0))
tot = sum(cnt.values()); ok = sum(v for (t, p), v in cnt.items() if t == p); unk = sum(v for (t, p), v in cnt.items() if p == "unknown")
print(u"Gemini: 정답 %d/%d (%.0f %%), unknown %d, 오분류 %d | 응답 평균 %.1f s, 최대 %.1f s" % (ok, tot, 100.0 * ok / max(1, tot), unk, tot - ok - unk, np.mean(ts), max(ts)))
for tr in ("ball", "cup", "cube", "vita"):
    print(u"   정답 %-5s -> %s" % (tr, dict((p, v) for (t, p), v in cnt.items() if t == tr)))
