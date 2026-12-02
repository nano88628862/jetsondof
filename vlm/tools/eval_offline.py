#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P0 기준 성능: 저장된 사진(폴더/파일 이름 = 정답 클래스, 한 장에 물체 1개)으로 현재 YOLO 엔진을 오프라인 평가.
모터 · 카메라를 쓰지 않는다. 기존 trt_yolo.TrtYolo 의 전처리 · 추론 · NMS 를 그대로 쓰고,
후처리만 이 스크립트 안에서 클래스 점수 전체를 보관하도록 다시 계산한다 (trt_yolo.py 는 수정하지 않음).

  python3 tools/eval_offline.py                       # raw_images + dataset_defective
  python3 tools/eval_offline.py --engine models/yolo11n_set_v7_fp16.engine --yaml models/data_set_v7.yaml

결과: 화면 표 + log/eval/<시각>_<엔진>.json (사진별 상세)
주의: 이 사진들이 학습 데이터에 들어갔다면 결과는 실제보다 좋게 나온다 (데이터 누수).
"""
import argparse
import glob
import json
import os
import re
import sys
import time

import cv2
import numpy as np

YOLO_DIR = os.path.expanduser("~/project/USB-Camera/custom")
VLM_DIR = os.path.expanduser("~/project/vlm")
sys.path.insert(0, YOLO_DIR)
from trt_yolo import TrtYolo, nms_per_class  # noqa: E402

# 예전 촬영 폴더/파일 이름 -> v7b 클래스 이름 (box = 원목 큐브)
OLD2NEW = {"aa_battery": "battery", "box": "cube", "eraser": "eraser", "mini_paper_cup": "paper cup",
           "ping_pong_ball": "table tennis ball", "vita500_capped": "Vita 500", "defective": "defective item"}
DEFECT_RE = re.compile(r"defective_([a-z]+-[a-z]+)_")   # defective_vita-nocap_2026... -> vita-nocap


def dets_with_scores(det, img, cand=0.25):
    """trt_yolo.postprocess 와 같은 계산 + 상자마다 전체 클래스 점수"""
    r, px, py = det.preprocess(img)
    out = det.infer()
    p = out[0].astype(np.float32)
    if det.out_transpose:
        p = p.T
    scores = p[:, 4:]
    cls = scores.argmax(1)
    conf = scores[np.arange(len(cls)), cls]
    keep = conf >= cand
    p, cls, conf, scores = p[keep], cls[keep], conf[keep], scores[keep]
    if len(p) == 0:
        return []
    cx, cy, w, h = p[:, 0], p[:, 1], p[:, 2], p[:, 3]
    boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)
    idx = nms_per_class(boxes, conf, cls, det.iou_thres)
    boxes, conf, cls, scores = boxes[idx], conf[idx], cls[idx], scores[idx]
    H0, W0 = img.shape[:2]
    boxes[:, [0, 2]] = ((boxes[:, [0, 2]] - px) / r).clip(0, W0)
    boxes[:, [1, 3]] = ((boxes[:, [1, 3]] - py) / r).clip(0, H0)
    res = []
    for b, c, s, sc in zip(boxes, cls, conf, scores):
        o = np.argsort(sc)[::-1]
        res.append(dict(cls=int(c), conf=float(s), box=[round(float(v), 1) for v in b],
                        top2=int(o[1]), top2_conf=float(sc[o[1]]), margin=float(sc[o[0]] - sc[o[1]])))
    return sorted(res, key=lambda d: -d["conf"])


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


skipped = []


def collect(sources):
    items = []
    for d in sources:
        for f in sorted(glob.glob(os.path.join(d, "**", "*.jpg"), recursive=True)):
            base = os.path.basename(f)
            folder = os.path.basename(os.path.dirname(f))
            key = folder if folder in OLD2NEW else None
            if key is None:
                for k in sorted(OLD2NEW, key=len, reverse=True):
                    if base.startswith(k):
                        key = k
                        break
            if key is None:
                continue
            if os.path.getsize(f) == 0:          # 0 바이트 파일: OpenCV 3.2 imread 가 프로세스째 죽는다
                skipped.append(f)
                continue
            m = DEFECT_RE.match(base)
            items.append(dict(file=f, truth=OLD2NEW[key], defect=m.group(1) if m else None,
                              set=os.path.basename(os.path.normpath(d))))
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default="models/yolo11n_set_v7b_fp16.engine")
    ap.add_argument("--yaml", default="models/data_set_v7b.yaml")
    ap.add_argument("--src", nargs="*", default=[os.path.join(YOLO_DIR, "raw_images"),
                                                  os.path.join(VLM_DIR, "dataset_defective", "images")])
    ap.add_argument("--th", nargs="*", type=float, default=[0.25, 0.5, 0.75])
    a = ap.parse_args()
    eng = os.path.join(YOLO_DIR, a.engine)
    det = TrtYolo(eng, os.path.join(YOLO_DIR, a.yaml), conf_thres=0.25)
    names = [det.names[k] for k in sorted(det.names)] if isinstance(det.names, dict) else list(det.names)
    items = collect(a.src)
    print("엔진 %s  클래스 %s\n사진 %d장" % (a.engine, names, len(items)))
    det.detect(np.full((480, 640, 3), 114, np.uint8))          # 워밍업
    t_inf = []
    for it in items:
        img = cv2.imread(it["file"], cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)  # OpenCV 3.2 EXIF 버그 회피
        t0 = time.time()
        ds = dets_with_scores(det, img)
        t_inf.append((time.time() - t0) * 1e3)
        for d in ds:
            d["name"], d["top2_name"] = names[d["cls"]], names[d["top2"]]
        it["dets"] = ds
        it["shape"] = list(img.shape[:2])
        # 서로 다른 클래스 상자가 거의 같은 자리 (같은 물체 중복 검출 의심)
        it["cross"] = [(x["name"], y["name"], round(iou(x["box"], y["box"]), 2))
                       for i, x in enumerate(ds) for y in ds[i + 1:]
                       if x["cls"] != y["cls"] and iou(x["box"], y["box"]) >= 0.5]
    det.close()

    classes = [n for n in names if any(it["truth"] == n for it in items)]
    for th in a.th:
        print("\n== 실행 임계값 conf >= %.2f  (사진의 최고 conf 상자 1개로 판정)" % th)
        print("%-18s %5s %6s %6s %6s  %s" % ("정답", "장수", "정답%", "미검출%", "오분류%", "오분류 내역 / 여분 상자 있는 사진"))
        for c in classes:
            sub = [it for it in items if it["truth"] == c]
            ok = miss = 0
            wrong, extra = {}, 0
            for it in sub:
                ds = [d for d in it["dets"] if d["conf"] >= th]
                if len(ds) > 1:
                    extra += 1
                if not ds:
                    miss += 1
                elif ds[0]["name"] == c:
                    ok += 1
                else:
                    wrong[ds[0]["name"]] = wrong.get(ds[0]["name"], 0) + 1
            n = float(len(sub))
            print("%-18s %5d %6.1f %6.1f %6.1f  %s / 여분 %d" % (
                c, len(sub), 100 * ok / n, 100 * miss / n, 100 * sum(wrong.values()) / n,
                ", ".join("%s %d" % kv for kv in sorted(wrong.items(), key=lambda kv: -kv[1])) or "-", extra))

    print("\n== 정답 클래스로 맞힌 최고 상자의 Top-1 / Top-2 / Margin (conf >= 0.25)")
    print("%-18s %5s %8s %8s %8s  %s" % ("정답", "n", "conf중앙", "margin중앙", "m<0.2비율", "가장 흔한 Top-2"))
    for c in classes:
        ds = [it["dets"][0] for it in items if it["truth"] == c and it["dets"] and it["dets"][0]["name"] == c]
        if not ds:
            print("%-18s %5d" % (c, 0))
            continue
        t2 = {}
        for d in ds:
            t2[d["top2_name"]] = t2.get(d["top2_name"], 0) + 1
        print("%-18s %5d %8.2f %8.2f %8.1f  %s" % (
            c, len(ds), np.median([d["conf"] for d in ds]), np.median([d["margin"] for d in ds]),
            100 * np.mean([d["margin"] < 0.2 for d in ds]), max(t2.items(), key=lambda kv: kv[1])[0]))

    wrong_hi = [(it["truth"], it["dets"][0]["name"], it["dets"][0]["conf"], it["dets"][0]["margin"],
                 os.path.basename(it["file"]))
                for it in items if it["dets"] and it["dets"][0]["name"] != it["truth"]]
    print("\n== 오분류 사진 (최고 상자 기준) %d장, conf 높은 순 10장" % len(wrong_hi))
    for w in sorted(wrong_hi, key=lambda w: -w[2])[:10]:
        print("  정답 %-16s -> %-16s conf %.2f margin %.2f  %s" % w)
    nc = sum(1 for it in items if it["cross"])
    print("\n== 다른 클래스 상자가 IoU>=0.5 로 겹친 사진: %d장 / %d" % (nc, len(items)))
    for it in [it for it in items if it["cross"]][:8]:
        print("  %-16s %s  %s" % (it["truth"], it["cross"], os.path.basename(it["file"])))

    dsub = [it for it in items if it["defect"]]
    if dsub:
        print("\n== 불량 사진 (파일 이름의 불량 종류별) 최고 상자 판정, conf >= 0.25")
        for k in sorted({it["defect"] for it in dsub}):
            s = [it for it in dsub if it["defect"] == k]
            cnt = {}
            for it in s:
                n = it["dets"][0]["name"] if it["dets"] else "(미검출)"
                cnt[n] = cnt.get(n, 0) + 1
            print("  %-14s %3d장  %s" % (k, len(s), ", ".join("%s %d" % kv for kv in sorted(cnt.items(), key=lambda kv: -kv[1]))))

    print("\n추론+후처리 (사진 1장, 카메라 제외): 중앙 %.1f ms, 95%% %.1f ms" % (
        np.median(t_inf), np.percentile(t_inf, 95)))
    od = os.path.join(VLM_DIR, "log", "eval")
    if not os.path.isdir(od):
        os.makedirs(od)
    of = os.path.join(od, "%s_%s.json" % (time.strftime("%Y%m%d_%H%M%S"), os.path.basename(a.engine)))
    with open(of, "w") as f:
        json.dump(dict(engine=a.engine, yaml=a.yaml, names=names, items=items), f, ensure_ascii=False)
    print("상세:", of)


if __name__ == "__main__":
    main()
