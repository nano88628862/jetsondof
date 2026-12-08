#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""불량품 세부 종류 분류 정확도 · 시간 (실제 손목 카메라 원본 사진, 사람이 입력한 불량 종류 = 정답) - 모터 · 카메라 없음
  python3 tools/defect_eval.py            # log/defect_eval_set.json (불량 1 개 · 박스 1 개 사진) 로 v1 / v2 / 실행 경로 비교
"""
from __future__ import print_function
import collections as C, io, json, os, sys, time
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE); os.chdir(HERE)
import cv2, numpy as np
import homography_move as HM, defect_rules_v2 as DR2, vla_bridge as VB
H = np.load("H.npy"); RAW = os.path.expanduser("~/project/vlm/retrain_raw/images")
items = json.load(io.open("log/defect_eval_set.json", encoding="utf-8"))
class D(object):
    def __init__(s, box): s.box, s.name, s.conf = box, "defective item", 0.9
res = C.defaultdict(lambda: C.Counter()); times = C.defaultdict(list); rows = []
for it in items:
    img = cv2.imread(os.path.join(RAW, it["img"] + ".jpg"))
    if img is None: continue
    d = D(it["box"])
    t = time.time(); v1 = HM.label_of.__wrapped__(d, img, H) if hasattr(HM.label_of, "__wrapped__") else VB._ORIG_LABEL_OF(d, img, H); times["v1"].append(time.time() - t)
    t = time.time(); v2, f = DR2.subtype(img, d.box, H); times["v2"].append(time.time() - t)
    t = time.time(); run = VB.label_of_v2(d, img, H); times["run"].append(time.time() - t)
    v1s, runs = v1.split(":")[-1], run.split(":")[-1]
    for k, v in (("v1", v1s), ("v2", v2), ("run", runs)):
        res[k][(it["truth"], v)] += 1
    rows.append(dict(img=it["img"], truth=it["truth"], v1=v1s, v2=v2, run=runs, f={k: (round(x, 3) if isinstance(x, float) else x) for k, x in f.items()}))
io.open("log/defect_eval_rows.json", "w", encoding="utf-8").write(json.dumps(rows, ensure_ascii=False))
for k, name in (("v1", "v1 (팀 기존 규칙)"), ("v2", "v2 (규칙, 불확실 -> unknown)"), ("run", "실행 경로 (v2 -> unknown 이면 v1)")):
    c = res[k]; tot = sum(c.values()); ok = sum(v for (t, p), v in c.items() if t == p); unk = sum(v for (t, p), v in c.items() if p == "unknown")
    print(u"\n%s: 정답 %d/%d (%.0f %%), unknown %d, 오분류 %d | 평균 %.0f ms" % (name, ok, tot, 100.0 * ok / max(1, tot), unk, tot - ok - unk, 1000 * np.mean(times[k])))
    for tr in ("ball", "cup", "cube", "vita"):
        print(u"   정답 %-5s -> %s" % (tr, dict((p, v) for (t, p), v in c.items() if t == tr)))
