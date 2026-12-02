#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""데이터셋 도구 (Jetson, Python 3.6, 표준 라이브러리 + OpenCV + numpy 만)

  python3 tools/dataset_tool.py cvat-labels                 # CVAT 프로젝트에 붙여 넣을 라벨 정의(JSON) 출력
  python3 tools/dataset_tool.py pack-cvat  ~/project/datasets/look_v1/test      # CVAT 업로드용 ZIP
  python3 tools/dataset_tool.py import-cvat ~/project/datasets/look_v1/test  내보낸.zip
        CVAT 'CVAT for images 1.1' 내보내기 (annotations.xml) -> labels/*.txt (모델 클래스 순서) + labels_meta/*.json (불량 세부 종류)
  python3 tools/dataset_tool.py roboflow 받은.zip ~/project/datasets/roboflow_v7b   # Roboflow YOLO ZIP 풀기 + 검사
  python3 tools/dataset_tool.py check                       # 모든 데이터 묶음 사이 중복 · 누수 · 라벨 오류 검사

클래스 id 는 항상 이름으로 맞춘다 (모델 yaml: USB-Camera/custom/models/data_set_v7b.yaml 순서).
"""
import glob
import hashlib
import io
import json
import os
import re

import sys
import xml.etree.ElementTree as ET
import zipfile

import cv2
import numpy as np

HOME = os.path.expanduser("~")
YAML = os.path.join(HOME, "project/USB-Camera/custom/models/data_set_v7b.yaml")
DATA = os.path.realpath(os.path.expanduser(os.environ.get("EVAL_DATA_ROOT") or os.path.join(HOME, "project/datasets")))
RETRAIN = os.path.join(HOME, "project/vlm/retrain_data")
DEFECT_TYPES = ["missing_cap", "damaged_label", "dented_ball", "stained_cube", "dented_cup", "unknown"]
VISIBILITY = ["visible", "partial", "hidden", "unknown"]
PHYSICAL = {"missing_cap": "vita", "damaged_label": "vita", "dented_ball": "ball", "stained_cube": "cube",
            "dented_cup": "cup", "unknown": None}
IMG_EXT = (".jpg", ".jpeg", ".png")


def read_names(path=YAML):
    names = {}
    with io.open(path, encoding="utf-8") as f:
        for line in f:
            m = re.match(r"\s+(\d+)\s*:\s*(.+?)\s*$", line)
            if m:
                names[int(m.group(1))] = m.group(2).strip("'\"")
    if not names:                                      # names: [a, b] 형식
        txt = io.open(path, encoding="utf-8").read()
        m = re.search(r"names\s*:\s*\[(.*?)\]", txt, re.S)
        if m:
            return [s.strip().strip("'\"") for s in m.group(1).split(",") if s.strip()]
    return [names[k] for k in sorted(names)]


def safe_extract(zpath, dst):
    """ZIP 을 새 빈 폴더에만 푼다 (경로 탈출 차단)"""
    if os.path.exists(dst) and os.listdir(dst):
        sys.exit("[중지] %s 가 비어 있지 않음 (덮어쓰지 않음)" % dst)
    os.makedirs(dst, exist_ok=True)
    root = os.path.realpath(dst)
    with zipfile.ZipFile(zpath) as z:
        for m in z.infolist():
            p = os.path.realpath(os.path.join(dst, m.filename))
            if not (p == root or p.startswith(root + os.sep)):
                sys.exit("[중지] ZIP 안에 폴더 밖으로 나가는 경로: %s" % m.filename)
        z.extractall(dst)


# ---------------------------------------------------------------- CVAT
def cmd_cvat_labels():
    names = read_names()
    cols = ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#42d4f4", "#f032e6"]
    out = []
    for i, n in enumerate(names):
        lab = {"name": n, "color": cols[i % len(cols)], "type": "rectangle", "attributes": []}
        if n == "defective item":
            lab["attributes"] = [
                {"name": "defect_type", "mutable": False, "input_type": "select", "default_value": "unknown",
                 "values": DEFECT_TYPES},
                {"name": "visibility", "mutable": False, "input_type": "select", "default_value": "unknown",
                 "values": VISIBILITY}]
        out.append(lab)
    print(json.dumps(out, ensure_ascii=False, indent=1))


def cmd_pack_cvat(d):
    imgs = sorted(glob.glob(os.path.join(d, "images", "*.jpg")))
    if not imgs:
        sys.exit("사진 없음: %s/images" % d)
    out_dir = os.path.join(DATA, "cvat_upload")
    os.makedirs(out_dir, exist_ok=True)
    rel = os.path.relpath(os.path.abspath(d), DATA)
    tag = (os.path.basename(os.path.abspath(d)) if rel.startswith("..") else rel).replace(os.sep, "_")
    zp = os.path.join(out_dir, "%s_%d.zip" % (tag, len(imgs)))
    if os.path.exists(zp):
        sys.exit("[중지] 이미 있음 (덮어쓰지 않음): %s" % zp)
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_STORED) as z:
        for f in imgs:
            z.write(f, os.path.basename(f))
    print("CVAT 업로드용: %s (%d 장)" % (zp, len(imgs)))


def cmd_import_cvat(d, src):
    names = read_names()
    if src.endswith(".zip"):
        with zipfile.ZipFile(src) as z:
            xs = [n for n in z.namelist() if n.endswith("annotations.xml")]
            if not xs:
                sys.exit("ZIP 에 annotations.xml 없음 -> CVAT 에서 'CVAT for images 1.1' 형식으로 내보낼 것")
            xml = z.read(xs[0])
    else:
        xml = open(src, "rb").read()
    root = ET.fromstring(xml)
    lab_dir, meta_dir = os.path.join(d, "labels"), os.path.join(d, "labels_meta")
    for x in (lab_dir, meta_dir):
        os.makedirs(x, exist_ok=True)
    skipped = []
    have = {os.path.basename(f) for f in glob.glob(os.path.join(d, "images", "*.jpg"))}
    seen, warns, counts, dcounts = set(), [], {}, {}
    for im in root.iter("image"):
        fn = os.path.basename(im.get("name"))
        if fn not in have:
            warns.append("CVAT 에만 있는 사진: %s" % fn)
            continue
        seen.add(fn)
        if os.path.exists(os.path.join(lab_dir, os.path.splitext(fn)[0] + ".txt")):
            skipped.append(fn)                  # 이미 정답 라벨 있음 (웹 편집기 또는 이전 가져오기) -> 덮어쓰지 않음
            continue
        W, H = float(im.get("width")), float(im.get("height"))
        lines, objs = [], []
        for b in im.iter("box"):
            lab = b.get("label")
            if lab not in names:
                warns.append("%s: 모르는 라벨 %r" % (fn, lab))
                continue
            x1, y1, x2, y2 = [float(b.get(k)) for k in ("xtl", "ytl", "xbr", "ybr")]
            x1, x2 = max(0.0, x1), min(W, x2)
            y1, y2 = max(0.0, y1), min(H, y2)
            if x2 - x1 < 2 or y2 - y1 < 2:
                warns.append("%s: 너무 작은 박스" % fn)
                continue
            attrs = {a.get("name"): (a.text or "").strip() for a in b.iter("attribute")}
            lines.append("%d %.6f %.6f %.6f %.6f" % (names.index(lab), (x1 + x2) / 2 / W, (y1 + y2) / 2 / H,
                                                     (x2 - x1) / W, (y2 - y1) / H))
            o = dict(cls=lab, box=[round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                     occluded=b.get("occluded") == "1")
            if lab == "defective item":
                dt = attrs.get("defect_type", "unknown")
                o.update(defect_type=dt, physical_class=PHYSICAL.get(dt), visibility=attrs.get("visibility", "unknown"),
                         quality="defective")
                dcounts[dt] = dcounts.get(dt, 0) + 1
                if dt == "unknown":
                    warns.append("%s: 불량 박스의 defect_type 미지정" % fn)
            else:
                o.update(physical_class=lab, quality="normal")
            objs.append(o)
            counts[lab] = counts.get(lab, 0) + 1
        stem = os.path.splitext(fn)[0]
        with io.open(os.path.join(lab_dir, stem + ".txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + ("\n" if lines else ""))
        with io.open(os.path.join(meta_dir, stem + ".json"), "w", encoding="utf-8") as f:
            json.dump(dict(image=fn, objects=objs, source="cvat", label_status="human_labeled"), f, ensure_ascii=False, indent=1)
        # 촬영 때 적은 장면 기록과 맞는지
        mp = os.path.join(d, "meta", stem + ".json")
        if os.path.exists(mp):
            m = json.load(io.open(mp, encoding="utf-8"))
            nd = sum(v["count"] for v in m.get("defects", {}).values())
            nn = sum(m.get("normal_objects", {}).values())
            got_d = sum(1 for o in objs if o["cls"] == "defective item")
            if got_d != nd or len(objs) - got_d != nn:
                warns.append("%s: 촬영 기록(정상 %d, 불량 %d) 과 라벨(정상 %d, 불량 %d) 개수가 다름"
                             % (fn, nn, nd, len(objs) - got_d, got_d))
    for fn in sorted(have - seen):
        warns.append("라벨 없는 사진 (CVAT 작업에 빠짐): %s" % fn)
    print("라벨 %d 장 -> %s  (이미 라벨이 있어 건너뜀 %d 장)" % (len(seen) - len(skipped), lab_dir, len(skipped)))
    print("박스:", json.dumps(counts, ensure_ascii=False), " 불량 세부:", json.dumps(dcounts))
    print("경고 %d 개" % len(warns))
    for w in warns[:60]:
        print("  - " + w)


# ---------------------------------------------------------------- Roboflow
def cmd_roboflow(zp, dst):
    safe_extract(zp, dst)
    ys = glob.glob(os.path.join(dst, "**", "data.yaml"), recursive=True)
    if not ys:
        sys.exit("data.yaml 없음 -> Roboflow 에서 'YOLOv8' (또는 YOLO11) 형식으로 받을 것")
    rn = read_names(ys[0])
    mn = read_names()
    print("Roboflow 클래스:", rn)
    print("현재 모델 클래스:", mn)
    print("  -> %s" % ("순서까지 같음" if rn == mn else "[주의] 다름! id 를 이름으로 다시 맞춰야 함"))
    for sp in ("train", "valid", "val", "test"):
        idir = os.path.join(os.path.dirname(ys[0]), sp, "images")
        if not os.path.isdir(idir):
            continue
        imgs = [f for f in os.listdir(idir) if f.lower().endswith(IMG_EXT)]
        cnt, bad, empty = {}, 0, 0
        for f in imgs:
            lp = os.path.join(os.path.dirname(idir), "labels", os.path.splitext(f)[0] + ".txt")
            if not os.path.exists(lp):
                empty += 1
                continue
            ls = [l.split() for l in open(lp) if l.strip()]
            if not ls:
                empty += 1
            for l in ls:
                if len(l) != 5 or not l[0].isdigit() or int(l[0]) >= len(rn) or \
                        not all(0 <= float(v) <= 1.0001 for v in l[1:]):
                    bad += 1
                    continue
                cnt[rn[int(l[0])]] = cnt.get(rn[int(l[0])], 0) + 1
        print("%-6s 사진 %4d  빈 라벨 %3d  잘못된 줄 %d  %s" % (sp, len(imgs), empty, bad, json.dumps(cnt, ensure_ascii=False)))
    print("다음: python3 tools/dataset_tool.py check  (테스트셋 · 학습셋 사이 중복 검사)")


# ---------------------------------------------------------------- 검사
def groups():
    """(묶음 이름, 용도, 사진 경로 목록)"""
    g = []
    if os.path.isdir(RETRAIN):
        g.append(("retrain_data", "train", sorted(glob.glob(os.path.join(RETRAIN, "images", "*.jpg")))))
    raw = os.path.join(os.path.dirname(RETRAIN), "retrain_raw")
    if os.path.isdir(os.path.join(raw, "images")):
        g.append(("retrain_raw", "train", sorted(glob.glob(os.path.join(raw, "images", "*.jpg")))))
    for ds in sorted(glob.glob(os.path.join(DATA, "*"))):
        name = os.path.basename(ds)
        if name in ("cvat_upload",):
            continue
        for sp in ("train", "valid", "val", "test"):
            for idir in glob.glob(os.path.join(ds, "**", sp, "images"), recursive=True) + \
                    ([os.path.join(ds, sp, "images")] if os.path.isdir(os.path.join(ds, sp, "images")) else []):
                fs = sorted(f for f in glob.glob(os.path.join(idir, "*")) if f.lower().endswith(IMG_EXT))
                key = "%s/%s" % (name, os.path.relpath(os.path.dirname(idir), ds))
                if fs and key not in [x[0] for x in g]:
                    g.append((key, "val" if sp in ("valid", "val") else sp, fs))
            for bd in glob.glob(os.path.join(ds, sp, "bursts", "*")):
                fs = sorted(glob.glob(os.path.join(bd, "*.jpg")))
                if fs:
                    g.append(("%s/%s/bursts" % (name, sp), sp, fs[:1]))   # 묶음당 첫 장만 (중복 검사용)
    return g


def cmd_check():
    names = read_names()
    gs = groups()
    print("데이터 묶음:")
    md5, thumbs = {}, []
    for gname, use, fs in gs:
        zero = 0
        for f in fs:
            if os.path.getsize(f) == 0:
                zero += 1
                continue
            h = hashlib.md5(open(f, "rb").read()).hexdigest()
            md5.setdefault(h, []).append((gname, use, f))
            im = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
            if im is not None:
                thumbs.append((gname, use, f, cv2.resize(im, (32, 24), interpolation=cv2.INTER_AREA).astype(np.float32)))
        print("  %-40s %-5s %5d 장%s" % (gname, use, len(fs), "  (0바이트 %d)" % zero if zero else ""))
    print("\n[1] 같은 파일 (md5) 이 서로 다른 용도에:")
    n = 0
    for h, v in md5.items():
        uses = {u for _, u, _ in v}
        if len(uses) > 1:
            n += 1
            if n <= 10:
                print("   ", [(g, os.path.basename(f)) for g, _, f in v])
    print("    %d 건" % n)
    print("[2] 거의 같은 사진 (32x24 평균 차이 < 3) 이 서로 다른 용도에:")
    n = 0
    tests = [t for t in thumbs if t[1] == "test"]
    others = [t for t in thumbs if t[1] != "test"]
    if tests and others:
        O = np.stack([t[3] for t in others])
        for g, u, f, th in tests:
            d = np.abs(O - th).mean(axis=(1, 2))
            j = int(d.argmin())
            if d[j] < 3.0:
                n += 1
                if n <= 15:
                    print("    %s/%s  ~  %s/%s  (차이 %.1f)" % (g, os.path.basename(f), others[j][0],
                                                          os.path.basename(others[j][2]), d[j]))
    print("    %d 건 (테스트 사진 기준)" % n)
    print("[3] 라벨 검사:")
    for gname, use, fs in gs:
        if "bursts" in gname:
            continue
        cnt, bad, nolab, empty = {}, 0, 0, 0
        for f in fs:
            lp = os.path.join(os.path.dirname(os.path.dirname(f)), "labels", os.path.splitext(os.path.basename(f))[0] + ".txt")
            if not os.path.exists(lp):
                nolab += 1
                continue
            ls = [l.split() for l in open(lp) if l.strip()]
            empty += not ls
            for l in ls:
                ok = len(l) == 5 and l[0].isdigit() and int(l[0]) < len(names)
                try:
                    ok = ok and all(0 <= float(v) <= 1.0001 for v in l[1:]) and float(l[3]) > 0 and float(l[4]) > 0
                except ValueError:
                    ok = False
                if not ok:
                    bad += 1
                    continue
                cnt[names[int(l[0])]] = cnt.get(names[int(l[0])], 0) + 1
        print("  %-40s 라벨 없음 %3d  빈 라벨(배경) %3d  잘못된 줄 %d  %s" % (gname, nolab, empty, bad,
                                                                     json.dumps(cnt, ensure_ascii=False)))
    rv = glob.glob(os.path.join(RETRAIN, "meta", "*.json"))
    nrev = 0
    for f in rv:
        try:
            nrev += bool(json.load(io.open(f, encoding="utf-8")).get("reviewed"))
        except Exception:
            pass
    nimg = len(glob.glob(os.path.join(RETRAIN, "images", "*.jpg")))
    print("\nretrain_data: %d 장 중 검수 편집기로 저장(reviewed) %d 장. 나머지는 예전 방식 -> CVAT 검수 전 학습 금지" % (nimg, nrev))


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    c = sys.argv[1]
    if c == "cvat-labels":
        cmd_cvat_labels()
    elif c == "pack-cvat" and len(sys.argv) == 3:
        cmd_pack_cvat(os.path.expanduser(sys.argv[2]))
    elif c == "import-cvat" and len(sys.argv) == 4:
        cmd_import_cvat(os.path.expanduser(sys.argv[2]), os.path.expanduser(sys.argv[3]))
    elif c == "roboflow" and len(sys.argv) == 4:
        cmd_roboflow(os.path.expanduser(sys.argv[2]), os.path.expanduser(sys.argv[3]))
    elif c == "check":
        cmd_check()
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
