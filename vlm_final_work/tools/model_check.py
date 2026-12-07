#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""YOLO 모델 파일 검사 · 비교 (카메라 · 모터 없음)

  python3 tools/model_check.py info  --onnx X.onnx [--yaml Y.yaml] [--engine Z.engine]
      해시 (sha256 · md5), ONNX 메타데이터 (클래스 이름 · 순서, 입력 크기, ultralytics 버전, 학습 데이터 경로),
      yaml 클래스 순서, 기대 7 클래스와 일치 여부, 엔진 파일 크기
  python3 tools/model_check.py engine --engine Z.engine --yaml Y.yaml
      TensorRT 엔진 역직렬화 + 입출력 이름 · 모양 (GPU 메모리 사용, 카메라 없음)
  python3 tools/model_check.py compare --a v9.engine:v9.yaml --b v10.engine:v10.yaml --images DIR [--n 60] [--conf 0.5]
      저장 이미지에서 두 엔진 검출 결과 · 클래스별 conf · 검출 수 · 추론 시간 비교 (사람 기록 meta 가 있으면 수량 비교)
"""
from __future__ import print_function

import argparse
import glob
import hashlib
import io
import json
import os
import re
import sys
import time

EXPECTED = ["Vita 500", "battery", "cube", "defective item", "eraser", "paper cup", "table tennis ball"]
YOLO_DIR = os.path.expanduser("~/project/USB-Camera/custom")


def hashes(path):
    h1, h2 = hashlib.sha256(), hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h1.update(b)
            h2.update(b)
    return h1.hexdigest(), h2.hexdigest()


def onnx_meta(path):
    """onnx 패키지 없이 메타데이터 문자열을 찾는다 (ultralytics export 가 metadata_props 에 기록)"""
    d = open(path, "rb").read()
    out = {}
    for key in ("names", "imgsz", "version", "date", "description", "task", "batch", "stride"):
        m = re.search(key.encode() + rb"\x12.(.{1,400}?)(?:r.\n|\Z)", d, re.S)
        if m:
            v = m.group(1).decode("utf-8", "replace")
            out[key] = re.sub(r"[\x00-\x1f]", "", v)
    names = None
    m = re.search(rb"\{0: '[^}]*\}", d)
    if m:
        names = re.findall(r"\d+: '([^']*)'", m.group(0).decode("utf-8", "replace"))
    out["names_list"] = names
    out["opset_hint"] = "ai.onnx" if b"ai.onnx" in d or b"\x0a\x00" in d else None
    return out


def yaml_names(path):
    t = io.open(path, encoding="utf-8").read()
    pairs = re.findall(r"^\s*(\d+)\s*:\s*(.+?)\s*$", t, re.M)
    if pairs:
        return [n.strip("'\"") for _i, n in sorted(pairs, key=lambda p: int(p[0]))]
    m = re.search(r"names\s*:\s*\[(.*?)\]", t, re.S)
    return [x.strip().strip("'\"") for x in m.group(1).split(",")] if m else None


def cmd_info(a):
    rep = {}
    for k in ("onnx", "yaml", "engine"):
        p = getattr(a, k)
        if p:
            if not os.path.exists(p):
                rep[k] = dict(path=p, exists=False)
                continue
            s, m = hashes(p)
            rep[k] = dict(path=p, exists=True, bytes=os.path.getsize(p), sha256=s, md5=m)
    if a.onnx and os.path.exists(a.onnx):
        rep["onnx_meta"] = onnx_meta(a.onnx)
    if a.yaml and os.path.exists(a.yaml):
        rep["yaml_names"] = yaml_names(a.yaml)
    on = (rep.get("onnx_meta") or {}).get("names_list")
    yn = rep.get("yaml_names")
    rep["check"] = dict(onnx_names_match_expected=on == EXPECTED if on else None,
                        yaml_names_match_expected=yn == EXPECTED if yn else None,
                        onnx_yaml_same_order=(on == yn) if (on and yn) else None)
    print(json.dumps(rep, ensure_ascii=False, indent=1))
    ok = all(v in (True, None) for v in rep["check"].values())
    print("검사:", "통과" if ok else "불일치 있음")
    return 0 if ok else 1


def load_trt(engine, yaml_path, conf):
    sys.path.insert(0, YOLO_DIR)
    from trt_yolo import TrtYolo
    return TrtYolo(engine, yaml_path, conf_thres=conf)


def cmd_engine(a):
    t0 = time.time()
    det = load_trt(a.engine, a.yaml, 0.5)
    info = dict(load_s=round(time.time() - t0, 2), names=det.names)
    for k in ("input_shape", "output_shape", "in_shape", "out_shape", "inp_shape", "imgsz"):
        if hasattr(det, k):
            info[k] = str(getattr(det, k))
    import numpy as np
    img = np.full((480, 640, 3), 114, np.uint8)
    t1 = time.time()
    dets, _ = det.detect(img)
    info["dummy_infer_s"] = round(time.time() - t1, 3)
    info["dummy_dets"] = len(dets)
    det.close()
    print(json.dumps(info, ensure_ascii=False, indent=1, default=str))
    names = det.names if isinstance(det.names, list) else [det.names[k] for k in sorted(det.names)]
    ok = list(names) == EXPECTED
    print("클래스 순서:", "기대 7 클래스와 같음" if ok else "다름 %s" % names)
    return 0 if ok else 1


def cmd_compare(a):
    import cv2
    files = sorted(glob.glob(os.path.join(a.images, "*.jpg")))[: a.n]
    if not files:
        print("이미지 없음:", a.images)
        return 1
    out = {}
    for tag, spec in (("A", a.a), ("B", a.b)):
        eng, ym = spec.split(":")
        det = load_trt(eng, ym, a.conf)
        names = det.names if isinstance(det.names, list) else [det.names[k] for k in sorted(det.names)]
        res, times = {}, []
        for f in files:
            img = cv2.imread(f)
            t = time.time()
            dets, _ = det.detect(img)
            times.append(time.time() - t)
            res[os.path.basename(f)] = [(names[c], round(float(s), 3)) for c, s, _b in dets]
        det.close()
        times = times[3:] or times                        # 앞 몇 장은 워밍업
        out[tag] = dict(engine=eng, per_image=res, infer_ms_mean=round(1000 * sum(times) / len(times), 1),
                        infer_ms_max=round(1000 * max(times), 1))
    meta_dir = os.path.join(os.path.dirname(a.images.rstrip("/")), "meta")
    summ = dict(images=len(files), A=dict(engine=out["A"]["engine"], infer_ms_mean=out["A"]["infer_ms_mean"]),
                B=dict(engine=out["B"]["engine"], infer_ms_mean=out["B"]["infer_ms_mean"]))
    cls_stats = {}
    count_err = {"A": 0, "B": 0}
    n_meta = 0
    for f in files:
        b = os.path.basename(f)
        truth = None
        mp = os.path.join(meta_dir, os.path.splitext(b)[0] + ".json")
        if os.path.exists(mp):
            m = json.load(io.open(mp, encoding="utf-8"))
            truth = dict((k, v) for k, v in (m.get("normal_objects") or {}).items() if v)
            nd = sum(int((v or {}).get("count", 0)) for v in (m.get("defects") or {}).values())
            if nd:
                truth["defective item"] = nd
            n_meta += 1
        for tag in ("A", "B"):
            got = {}
            for n, s in out[tag]["per_image"][b]:
                got[n] = got.get(n, 0) + 1
                st = cls_stats.setdefault(n, {"A": [], "B": []})
                st[tag].append(s)
            if truth is not None:
                keys = set(truth) | set(got)
                count_err[tag] += sum(abs(truth.get(k, 0) - got.get(k, 0)) for k in keys)
    summ["class_conf_mean"] = dict((n, dict((t, (round(sum(v[t]) / len(v[t]), 3), len(v[t])) if v[t] else None)
                                            for t in ("A", "B"))) for n, v in sorted(cls_stats.items()))
    if n_meta:
        summ["count_abs_error_vs_human_meta"] = dict(count_err, images_with_meta=n_meta,
                                                     note=u"사람이 촬영 때 입력한 물체 수 (박스 라벨 아님) 와 검출 수 차이 합")
    diff = [b for b in out["A"]["per_image"] if sorted(x[0] for x in out["A"]["per_image"][b]) !=
            sorted(x[0] for x in out["B"]["per_image"][b])]
    summ["images_with_different_classes"] = len(diff)
    summ["examples"] = dict((b, dict(A=out["A"]["per_image"][b], B=out["B"]["per_image"][b])) for b in diff[:8])
    with io.open(a.out, "w", encoding="utf-8") as f:
        json.dump(dict(summary=summ, detail=out), f, ensure_ascii=False, indent=1)
    print(json.dumps(summ, ensure_ascii=False, indent=1))
    print("저장:", a.out)
    return 0


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd")
    p = sub.add_parser("info")
    p.add_argument("--onnx")
    p.add_argument("--yaml")
    p.add_argument("--engine")
    p = sub.add_parser("engine")
    p.add_argument("--engine", required=True)
    p.add_argument("--yaml", required=True)
    p = sub.add_parser("compare")
    p.add_argument("--a", required=True)
    p.add_argument("--b", required=True)
    p.add_argument("--images", required=True)
    p.add_argument("--n", type=int, default=60)
    p.add_argument("--conf", type=float, default=0.5)
    p.add_argument("--out", default="log/model_compare.json")
    a = ap.parse_args()
    if a.cmd == "info":
        return cmd_info(a)
    if a.cmd == "engine":
        return cmd_engine(a)
    if a.cmd == "compare":
        return cmd_compare(a)
    ap.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
