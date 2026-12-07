#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""YOLO TensorRT 엔진 비교 (같은 조건): 추론 FPS · 파이프라인 FPS · 정답 라벨 기준 검출 성능 — 카메라 · 모터 없음

  추론 FPS     : 같은 입력 하나로 TrtYolo.infer() 반복 (H2D 복사 + execute_v2 + D2H 복사 = detect_web 의 infer_ms 와 같은 범위)
  파이프라인 FPS: 메모리에 올린 저장 사진마다 전처리 -> 추론 -> 후처리 (NMS) -> 박스 그리기 (detect_web 과 같은 단계, 카메라 캡처 제외)
  검출 성능    : YOLO 라벨 (cls cx cy w h) 과 IoU >= 0.5 · 같은 클래스 매칭 -> 클래스별 TP · FP · FN, 정밀도 · 재현율 · 평균 신뢰도
                 오분류 = 다른 클래스로 IoU >= 0.5 인 검출
  공정성       : 두 모델을 같은 프로세스에서 라운드마다 번갈아 측정 (온도 · 클럭 편향 감소), 같은 사진 · 같은 conf · iou

  python3 tools/fps_bench.py --model v9:ENGINE:YAML --model v11:ENGINE:YAML \
      --images ~/project/datasets/set_v11/test/images --labels ~/project/datasets/set_v11/test/labels
"""
from __future__ import print_function

import argparse
import glob
import io
import json
import os
import sys
import time

import cv2
import numpy as np

YOLO_DIR = os.path.expanduser("~/project/USB-Camera/custom")
sys.path.insert(0, YOLO_DIR)
from trt_yolo import TrtYolo, draw, class_colors  # noqa: E402


def stats(ms):
    a = np.asarray(ms, float)
    return dict(n=len(a), mean_ms=round(float(a.mean()), 2), p50_ms=round(float(np.percentile(a, 50)), 2),
                p95_ms=round(float(np.percentile(a, 95)), 2), fps=round(1000.0 / float(a.mean()), 1))


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def read_labels(path, w, h):
    out = []
    if os.path.exists(path):
        for l in io.open(path, encoding="utf-8"):
            p = l.split()
            if len(p) >= 5:
                c, cx, cy, bw, bh = int(p[0]), float(p[1]) * w, float(p[2]) * h, float(p[3]) * w, float(p[4]) * h
                out.append((c, [cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2]))
    return out


def evaluate(dets_all, gts_all, names, conf):
    """dets_all[i] = [(cls, conf, box)], gts_all[i] = [(cls, box)]"""
    nc = len(names)
    tp, fp, fn, mis = [0] * nc, [0] * nc, [0] * nc, [0] * nc
    tp_conf = [[] for _ in range(nc)]
    for dets, gts in zip(dets_all, gts_all):
        dets = sorted([d for d in dets if d[1] >= conf], key=lambda d: -d[1])
        used = set()
        for c, s, b in dets:
            best, bi = 0.0, -1
            for j, (gc, gb) in enumerate(gts):
                if j in used or gc != c:
                    continue
                v = iou(b, gb)
                if v > best:
                    best, bi = v, j
            if best >= 0.5:
                used.add(bi)
                tp[c] += 1
                tp_conf[c].append(s)
            else:
                fp[c] += 1
                if any(gc != c and iou(b, gb) >= 0.5 for gc, gb in gts):
                    mis[c] += 1
        for j, (gc, _gb) in enumerate(gts):
            if j not in used:
                fn[gc] += 1
    per = {}
    for i, n in enumerate(names):
        per[n] = dict(gt=tp[i] + fn[i], tp=tp[i], fp=fp[i], fn=fn[i], misclass=mis[i],
                      precision=round(tp[i] / float(tp[i] + fp[i]), 4) if tp[i] + fp[i] else None,
                      recall=round(tp[i] / float(tp[i] + fn[i]), 4) if tp[i] + fn[i] else None,
                      mean_conf_tp=round(float(np.mean(tp_conf[i])), 3) if tp_conf[i] else None)
    T, F, N = sum(tp), sum(fp), sum(fn)
    return dict(conf=conf, total=dict(tp=T, fp=F, fn=N, misclass=sum(mis),
                                      precision=round(T / float(T + F), 4) if T + F else None,
                                      recall=round(T / float(T + N), 4) if T + N else None), per_class=per)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", required=True, help="이름:엔진:yaml (경로는 절대 또는 YOLO_DIR 기준)")
    ap.add_argument("--images", required=True)
    ap.add_argument("--labels", default=None)
    ap.add_argument("--n", type=int, default=0, help="사진 수 제한 (0 = 전부)")
    ap.add_argument("--iters", type=int, default=300, help="추론 FPS 반복 수 (라운드당)")
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--conf", type=float, default=0.5, help="속도 측정 · 기본 평가 conf (VLA 기본 0.5)")
    ap.add_argument("--conf2", type=float, default=0.75, help="추가 평가 conf (detect_web 기본 0.75)")
    ap.add_argument("--iou", type=float, default=0.45)
    ap.add_argument("--out", default="log/fps_bench.json")
    a = ap.parse_args()

    files = sorted(glob.glob(os.path.join(os.path.expanduser(a.images), "*.jpg")))
    if a.n:
        files = files[:a.n]
    imgs = [cv2.imread(f) for f in files]
    gts = None
    if a.labels:
        L = os.path.expanduser(a.labels)
        gts = [read_labels(os.path.join(L, os.path.splitext(os.path.basename(f))[0] + ".txt"), im.shape[1], im.shape[0])
               for f, im in zip(files, imgs)]
    print(u"사진 %d 장 (%s), 라벨 %s" % (len(imgs), a.images, "있음" if gts else "없음"))

    models = []
    for spec in a.model:
        name, eng, yml = spec.split(":")
        eng = eng if os.path.isabs(os.path.expanduser(eng)) else os.path.join(YOLO_DIR, eng)
        yml = yml if os.path.isabs(os.path.expanduser(yml)) else os.path.join(YOLO_DIR, yml)
        t0 = time.time()
        det = TrtYolo(os.path.expanduser(eng), os.path.expanduser(yml), conf_thres=a.conf, iou_thres=a.iou)
        models.append(dict(name=name, engine=eng, yaml=yml, det=det, load_s=round(time.time() - t0, 2),
                           names=list(det.names), inf=[], pipe=[], pre=[], post=[], draw=[]))
        print(u"  %s: 로드 %.2f s, 입력 %s, 클래스 %s" % (name, time.time() - t0, (det.in_h, det.in_w), det.names))
    if len(set(tuple(m["names"]) for m in models)) != 1:
        sys.exit(u"클래스 목록이 모델마다 다름 -> 비교 중단")

    for r in range(a.rounds):
        for m in (models if r % 2 == 0 else models[::-1]):          # 라운드마다 순서를 바꿔 번갈아 측정
            det = m["det"]
            det.conf_thres = a.conf
            det.preprocess(imgs[0])
            for _ in range(a.warmup):
                det.infer()
            for _ in range(a.iters):
                t = time.perf_counter()
                det.infer()
                m["inf"].append((time.perf_counter() - t) * 1e3)
            colors = class_colors(det.names)
            for im in imgs:
                t0 = time.perf_counter()
                rr, px, py = det.preprocess(im)
                t1 = time.perf_counter()
                out = det.infer()
                t2 = time.perf_counter()
                dets = det.postprocess(out, rr, px, py, im.shape[1], im.shape[0])
                t3 = time.perf_counter()
                draw(im.copy(), dets, det.names, colors)
                t4 = time.perf_counter()
                m["pre"].append((t1 - t0) * 1e3)
                m["post"].append((t3 - t2) * 1e3)
                m["draw"].append((t4 - t3) * 1e3)
                m["pipe"].append((t4 - t0) * 1e3)
        print(u"  라운드 %d/%d 완료" % (r + 1, a.rounds))

    res = dict(t=time.strftime("%Y-%m-%d %H:%M:%S"), images=a.images, n_images=len(imgs), iters=a.iters, rounds=a.rounds,
               conf=a.conf, iou=a.iou, note=u"파이프라인 = 전처리+추론+후처리+그리기 (저장 사진, 카메라 캡처 제외)", models=[])
    for m in models:
        det = m["det"]
        e = dict(name=m["name"], engine=m["engine"], yaml=m["yaml"], load_s=m["load_s"],
                 input=[int(det.in_h), int(det.in_w)], inference=stats(m["inf"]), pipeline=stats(m["pipe"]),
                 stage_mean_ms=dict(pre=round(float(np.mean(m["pre"])), 2), post=round(float(np.mean(m["post"])), 2),
                                    draw=round(float(np.mean(m["draw"])), 2)))
        if gts is not None:
            det.conf_thres = 0.25                                    # 한 번 검출 후 conf 별로 걸러 평가
            dets_all = []
            for im in imgs:
                d, _t = det.detect(im)
                dets_all.append([(c, s, b) for c, s, b in d])
            e["eval"] = [evaluate(dets_all, gts, det.names, c) for c in (a.conf, a.conf2)]
        res["models"].append(e)
        det.close()
    d = os.path.dirname(os.path.abspath(a.out))
    if not os.path.isdir(d):
        os.makedirs(d)
    with io.open(a.out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)

    print(u"\n모델   추론 FPS (평균/p95 ms)        파이프라인 FPS (평균/p95 ms)   전처리/후처리/그리기 ms")
    for e in res["models"]:
        i, p, s = e["inference"], e["pipeline"], e["stage_mean_ms"]
        print(u"%-5s  %6.1f (%5.2f / %5.2f)        %6.1f (%5.2f / %5.2f)        %.1f / %.1f / %.1f" % (
            e["name"], i["fps"], i["mean_ms"], i["p95_ms"], p["fps"], p["mean_ms"], p["p95_ms"], s["pre"], s["post"], s["draw"]))
    if gts is not None:
        for ci in range(2):
            print(u"\n정답 라벨 기준 (IoU 0.5, conf %.2f)" % res["models"][0]["eval"][ci]["conf"])
            names = res["models"][0]["names"] if "names" in res["models"][0] else list(res["models"][0]["eval"][ci]["per_class"])
            print(u"%-18s " % u"클래스" + u"  ".join(u"%-28s" % (e["name"] + u" P / R / 오분류 / conf") for e in res["models"]))
            for n in list(res["models"][0]["eval"][ci]["per_class"]) + [u"전체"]:
                row = []
                for e in res["models"]:
                    v = e["eval"][ci]["total"] if n == u"전체" else e["eval"][ci]["per_class"][n]
                    row.append(u"%-28s" % (u"%s / %s / %d / %s" % (v["precision"], v["recall"], v["misclass"], v.get("mean_conf_tp", "-"))))
                print(u"%-18s " % n + u"  ".join(row))
            for e in res["models"]:
                t = e["eval"][ci]["total"]
                print(u"   %s: TP %d, FP %d, FN %d" % (e["name"], t["tp"], t["fp"], t["fn"]))
    print(u"\n저장: %s" % a.out)


if __name__ == "__main__":
    main()
