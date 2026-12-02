#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""두 YOLO TensorRT 엔진 A/B 비교 (모터 사용 안 함, 기본 모델 설정을 바꾸지 않음)

오프라인 (사람이 입력한 장면 기록 = 정답 개수):
  python3 tools/ab_compare.py offline ~/project/vlm/retrain_raw
실시간 (지금 LOOK 카메라의 같은 프레임에 두 엔진을 번갈아):
  python3 tools/ab_compare.py live --gt "Vita 500=1,defective item=1" --frames 30
  (--gt 를 주면 프레임마다 정답 개수와 비교, 없으면 검출 결과만)
엔진 지정:  --a models/yolo11n_set_v7b_fp16.engine:models/data_set_v7b.yaml  --b models/yolo11n_set_v9_fp16.engine:models/data_set_v9.yaml

채점: 클래스별 개수 비교 (conf >= --conf). 같은 클래스 안에서 min(예측, 정답) = 맞음, 넘치면 오검출, 모자라면 미검출.
      위치(IoU) 는 보지 않는다 (정답 박스가 없으므로). 사진 '완전 일치' = 모든 클래스 개수가 정답과 같음.
주의: 오프라인 사진이 그 모델 학습에 들어갔다면 결과가 실제보다 좋게 나온다 (데이터 누수).
"""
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
from trt_yolo import TrtYolo  # noqa: E402

DEF_A = "models/yolo11n_set_v7b_fp16.engine:models/data_set_v7b.yaml"
DEF_B = "models/yolo11n_set_v9_fp16.engine:models/data_set_v9.yaml"
FOCUS = ["Vita 500", "cube", "defective item", "battery", "eraser", "table tennis ball", "paper cup"]


def load(spec):
    e, y = spec.split(":")
    d = TrtYolo(os.path.join(YOLO_DIR, e), os.path.join(YOLO_DIR, y), conf_thres=0.25)
    names = [d.names[k] for k in sorted(d.names)] if isinstance(d.names, dict) else list(d.names)
    d.detect(np.full((480, 640, 3), 114, np.uint8))
    return d, names, os.path.basename(e)


def counts(dets, names, conf):
    c = {}
    for k, s, b in dets:
        if s >= conf:
            c[names[k]] = c.get(names[k], 0) + 1
    return c


def gt_from_meta(m):
    g = dict((k, int(v)) for k, v in (m.get("normal_objects") or {}).items())
    nd = sum(int(v["count"]) for v in (m.get("defects") or {}).values())
    if nd:
        g["defective item"] = g.get("defective item", 0) + nd
    return g


class Score(object):
    def __init__(self):
        self.tp, self.fp, self.fn, self.n, self.exact = {}, {}, {}, 0, 0
        self.confuse = {}

    def add(self, pred, gt):
        self.n += 1
        ok = True
        for k in set(pred) | set(gt):
            p, g = pred.get(k, 0), gt.get(k, 0)
            self.tp[k] = self.tp.get(k, 0) + min(p, g)
            self.fp[k] = self.fp.get(k, 0) + max(0, p - g)
            self.fn[k] = self.fn.get(k, 0) + max(0, g - p)
            ok = ok and p == g
        self.exact += ok
        # 어떤 정답 클래스가 빠지고 어떤 클래스가 넘쳤는지 (혼동 추정)
        miss = [k for k in gt if pred.get(k, 0) < gt[k]]
        extra = [k for k in pred if pred[k] > gt.get(k, 0)]
        for a in miss:
            for b in extra:
                self.confuse[(a, b)] = self.confuse.get((a, b), 0) + 1

    def table(self, classes):
        rows = []
        for k in classes:
            tp, fp, fn = self.tp.get(k, 0), self.fp.get(k, 0), self.fn.get(k, 0)
            if tp + fp + fn == 0:
                continue
            P = tp / float(tp + fp) if tp + fp else float("nan")
            R = tp / float(tp + fn) if tp + fn else float("nan")
            rows.append((k, tp + fn, tp, fp, fn, P, R))
        return rows


def report(tag, sa, sb, la, lb):
    print("\n== %s  (%s 장)  사진 완전 일치: A %d (%.0f%%)  B %d (%.0f%%)" % (
        tag, sa.n, sa.exact, 100.0 * sa.exact / max(1, sa.n), sb.exact, 100.0 * sb.exact / max(1, sb.n)))
    print("  %-18s %5s | %-26s | %-26s" % ("클래스", "정답", "A " + la, "B " + lb))
    print("  %-18s %5s | %5s %4s %4s %5s %5s | %5s %4s %4s %5s %5s" % ("", "개수", "맞음", "넘침", "빠짐", "정밀", "재현",
                                                                     "맞음", "넘침", "빠짐", "정밀", "재현"))
    ta = dict((r[0], r) for r in sa.table(FOCUS))
    tb = dict((r[0], r) for r in sb.table(FOCUS))
    for k in FOCUS:
        if k not in ta and k not in tb:
            continue
        ra = ta.get(k, (k, 0, 0, 0, 0, float("nan"), float("nan")))
        rb = tb.get(k, (k, 0, 0, 0, 0, float("nan"), float("nan")))
        print("  %-18s %5d | %5d %4d %4d %5.2f %5.2f | %5d %4d %4d %5.2f %5.2f" % (
            k, max(ra[1], rb[1]), ra[2], ra[3], ra[4], ra[5], ra[6], rb[2], rb[3], rb[4], rb[5], rb[6]))
    for tag2, s in (("A", sa), ("B", sb)):
        top = sorted(s.confuse.items(), key=lambda kv: -kv[1])[:5]
        print("  %s 흔한 혼동 (정답 -> 넘친 예측): %s" % (tag2, ", ".join("%s->%s %d" % (a, b, n) for (a, b), n in top) or "-"))


def offline(a, b, d, conf, limit):
    (A, na, la), (B, nb, lb) = a, b
    metas = sorted(glob.glob(os.path.join(d, "meta", "*.json")))[:limit or None]
    sa, sb = Score(), Score()
    by = {}                                   # 날짜별
    for mp in metas:
        m = json.load(io.open(mp, encoding="utf-8"))
        ip = os.path.join(d, "images", os.path.basename(mp)[:-5] + ".jpg")
        img = cv2.imread(ip) if os.path.isfile(ip) and os.path.getsize(ip) else None
        if img is None:
            continue
        g = gt_from_meta(m)
        pa, pb = counts(A.detect(img)[0], na, conf), counts(B.detect(img)[0], nb, conf)
        sa.add(pa, g)
        sb.add(pb, g)
        day = os.path.basename(mp).split("_")[1] if os.path.basename(mp).startswith("raw_") else "1130"
        by.setdefault(day, (Score(), Score()))
        by[day][0].add(pa, g)
        by[day][1].add(pb, g)
    report("오프라인 %s (conf>=%.2f)" % (d, conf), sa, sb, la, lb)
    for day, (x, y) in sorted(by.items()):
        report("  묶음 %s" % day, x, y, la, lb)


def live(a, b, gt_txt, frames, conf, cam):
    (A, na, la), (B, nb, lb) = a, b
    gt = None
    if gt_txt:
        gt = {}
        for kv in gt_txt.split(","):
            k, v = kv.rsplit("=", 1)
            gt[k.strip()] = int(v)
    cap = cv2.VideoCapture(cam)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    for _ in range(20):
        cap.read()
    sa, sb = Score(), Score()
    hist = {"A": {}, "B": {}}
    for i in range(frames):
        ok, f = cap.read()
        if not ok:
            continue
        pa, pb = counts(A.detect(f)[0], na, conf), counts(B.detect(f)[0], nb, conf)
        for tag, p in (("A", pa), ("B", pb)):
            key = json.dumps(p, sort_keys=True, ensure_ascii=False)
            hist[tag][key] = hist[tag].get(key, 0) + 1
        if gt is not None:
            sa.add(pa, gt)
            sb.add(pb, gt)
        if i == frames - 1:
            cv2.imwrite("/tmp/ab_last.jpg", f)
    print("\n== 실시간 %d 프레임 (같은 프레임에 A, B), conf>=%.2f, 정답 %s" % (frames, conf, gt))
    for tag, lab in (("A", la), ("B", lb)):
        print("  %s %s:" % (tag, lab))
        for k, n in sorted(hist[tag].items(), key=lambda kv: -kv[1]):
            print("      %3d 프레임  %s" % (n, k))
    if gt is not None:
        report("실시간 채점", sa, sb, la, lb)
    # 파이프라인 FPS: 카메라 + 전처리 + 추론 + 후처리, 엔진마다 따로 5 초
    for tag, D in (("A " + la, A), ("B " + lb, B)):
        n, t0 = 0, time.time()
        while time.time() - t0 < 5.0:
            ok, f = cap.read()
            if ok:
                D.detect(f)
                n += 1
        print("  파이프라인 FPS (카메라 포함, 그리기 · 웹 전송 제외) %-36s %.1f" % (tag, n / (time.time() - t0)))
    cap.release()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("offline", "live"))
    ap.add_argument("dir", nargs="?")
    ap.add_argument("--a", default=DEF_A)
    ap.add_argument("--b", default=DEF_B)
    ap.add_argument("--conf", type=float, default=0.5)
    ap.add_argument("--gt", default=None)
    ap.add_argument("--frames", type=int, default=30)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--cam", type=int, default=0)
    x = ap.parse_args()
    a, b = load(x.a), load(x.b)
    print("A =", x.a, "\nB =", x.b, "\n클래스 A", a[1], "\n클래스 B", b[1], "\n순서 같음:", a[1] == b[1])
    try:
        if x.mode == "offline":
            offline(a, b, os.path.expanduser(x.dir), x.conf, x.limit)
        else:
            live(a, b, x.gt, x.frames, x.conf, x.cam)
    finally:
        a[0].close()
        b[0].close()


if __name__ == "__main__":
    main()
