#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""raw_images 를 train/val/test (8:1:1) 로 나눠 CVAT 업로드용 폴더와 ZIP 을 만든다.

- 원본(raw_images)은 읽기만 한다. 결과는 복사본.
- 연속 촬영/거의 같은 사진은 같은 '묶음'으로 보고 한 split 에만 넣는다.
    묶음 기준: (촬영 간격 <= BURST_DT 초 이고 MAD <= BURST_MAD)  또는  MAD <= NEAR_MAD (시각 무관)
    MAD = 64x48 흑백 축소+블러 이미지의 평균 절대 차이 (0~255)
- defective 는 파일명 태그(불량 유형)별로 val/test 가 골고루 들어가게 층화한다.
- 결과: cvat_upload/{train,val,test}/, cvat_upload/L1_{train,val,test}.zip, cvat_upload/split_manifest.csv
- 결과가 이미 있으면 새로 만들지 않고(중복 추가 금지) 검증만 한다.

사용법:  python3 make_cvat_split.py          # 생성 + 검증 (이미 있으면 검증만)
         python3 make_cvat_split.py --verify # 검증만
"""
import argparse
import csv
import hashlib
import os
import random
import re
import shutil
import sys
import time
import zipfile

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "raw_images")
OUT = os.path.join(HERE, "cvat_upload")
MANIFEST = os.path.join(OUT, "split_manifest.csv")
SPLITS = ["train", "val", "test"]
ZIPS = {s: os.path.join(OUT, "L1_{}.zip".format(s)) for s in SPLITS}
EXPECTED = ["aa_battery", "box", "eraser", "vita500_capped",
            "ping_pong_ball", "mini_paper_cup", "defective"]
DEFECT_TAGS = ["ball-curshed", "box-sin", "cup-curshed", "vita-nocap", "vita-nolabel"]
MIN_PER_CLASS = 50
BURST_DT, BURST_MAD, NEAR_MAD = 2.0, 2.0, 1.0
SEED = 20261117
PAT = re.compile(r"^X_(?:(?P<tag>[a-z0-9-]+)_)?(?P<ts>\d{8}_\d{6})_(?P<ms>\d{3})(?:_\d+)?\.jpg$")


def md5(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def load_classes():
    with open(os.path.join(HERE, "obj.names"), encoding="utf-8") as f:
        names = [l.strip() for l in f if l.strip()]
    if names != EXPECTED:
        sys.exit("[중지] obj.names 순서가 팀 기준과 다릅니다: {}".format(names))
    return names


def scan(names):
    """원본 스냅샷: 파일 목록, 시각, 태그, md5, 디코딩 확인, 유사도 특징"""
    items, problems = [], []
    for c in names:
        d = os.path.join(RAW, c)
        for fn in sorted(os.listdir(d)) if os.path.isdir(d) else []:
            p = os.path.join(d, fn)
            if not fn.lower().endswith(".jpg") or not fn.startswith(c + "_"):
                problems.append("형식 밖 파일(제외): {}".format(p))
                continue
            m = PAT.match("X_" + fn[len(c) + 1:])
            if not m:
                problems.append("파일명 해석 불가(제외): {}".format(p))
                continue
            tag = m.group("tag") or ""
            if c == "defective" and tag not in DEFECT_TAGS:
                problems.append("defective 태그 없음/모호(제외): {}".format(fn))
                continue
            img = cv2.imread(p, cv2.IMREAD_COLOR)
            if img is None:
                problems.append("깨진 이미지(제외): {}".format(p))
                continue
            g = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (64, 48),
                           interpolation=cv2.INTER_AREA).astype(np.float32)
            t = time.mktime(time.strptime(m.group("ts"), "%Y%m%d_%H%M%S")) + int(m.group("ms")) / 1000.0
            items.append({"cls": c, "file": fn, "src": p, "tag": tag, "t": t, "md5": md5(p),
                          "shape": img.shape, "feat": cv2.GaussianBlur(g, (3, 3), 0)})
    return items, problems


def make_groups(items):
    """같은 md5 / 연속 촬영 / 거의 같은 사진을 union-find 로 묶는다 (클래스 안에서, md5 는 전체)"""
    n = len(items)
    par = list(range(n))

    def find(a):
        while par[a] != a:
            par[a] = par[par[a]]
            a = par[a]
        return a

    def union(a, b):
        par[find(a)] = find(b)

    by_md5 = {}
    for i, it in enumerate(items):
        by_md5.setdefault(it["md5"], []).append(i)
    for idx in by_md5.values():
        for j in idx[1:]:
            union(idx[0], j)
    for i in range(n):
        for j in range(i + 1, n):
            a, b = items[i], items[j]
            if a["cls"] != b["cls"]:
                continue
            mad = float(np.mean(np.abs(a["feat"] - b["feat"])))
            if (abs(a["t"] - b["t"]) <= BURST_DT and mad <= BURST_MAD) or mad <= NEAR_MAD:
                union(i, j)
    roots = {}
    for i in range(n):
        roots.setdefault(find(i), []).append(i)
    groups = []
    for c in EXPECTED:
        cg = sorted([g for g in roots.values() if items[g[0]]["cls"] == c],
                    key=lambda g: min(items[i]["t"] for i in g))
        for k, g in enumerate(cg):
            gid = "{}_g{:03d}".format(c, k)
            for i in g:
                items[i]["group"] = gid
            groups.append((gid, sorted(g, key=lambda i: items[i]["t"])))
    return groups, [v for v in by_md5.values() if len(v) > 1]


def split_targets(n):
    v = int(round(n * 0.1))
    t = int(round(n * 0.1))
    return {"train": n - v - t, "val": v, "test": t}


def stratum_targets(sizes, class_t):
    """class 전체 val/test 목표를 층(불량 유형)별로 최대잔여법 배분. val 에서 덜 받은 층이 test 에서 먼저 받는다."""
    out = {s: {"val": 0, "test": 0} for s in sizes}
    bonus = {s: 0 for s in sizes}
    for split in ("val", "test"):
        exact = {s: sizes[s] * class_t[split] / float(sum(sizes.values())) for s in sizes}
        for s in sizes:
            out[s][split] = int(exact[s])
        left = class_t[split] - sum(out[s][split] for s in sizes)
        order = sorted(sizes, key=lambda s: (bonus[s], -(exact[s] - int(exact[s])), s))
        for s in order[:left]:
            out[s][split] += 1
            bonus[s] += 1
    for s in sizes:
        out[s]["train"] = sizes[s] - out[s]["val"] - out[s]["test"]
    return out


def assign(items, groups):
    """층마다 묶음을 섞은 뒤, val/test 에 '딱 들어가는' 묶음을 넣고 나머지는 train"""
    rng = random.Random(SEED)
    plan = {}
    for c in EXPECTED:
        cgroups = [(gid, g) for gid, g in groups if items[g[0]]["cls"] == c]
        n = sum(len(g) for _, g in cgroups)
        class_t = split_targets(n)
        strata = {}
        for gid, g in cgroups:
            key = items[g[0]]["tag"] if c == "defective" else ""
            strata.setdefault(key, []).append((gid, g))
        sizes = {k: sum(len(g) for _, g in v) for k, v in strata.items()}
        st = stratum_targets(sizes, class_t) if len(strata) > 1 else {"": class_t}
        for key in sorted(strata):
            gl = strata[key][:]
            rng.shuffle(gl)
            left = dict(st[key])
            for gid, g in gl:
                cand = [s for s in ("val", "test") if left[s] >= len(g)]
                s = max(cand, key=lambda s: left[s]) if cand else "train"
                left[s] -= len(g)
                plan[gid] = s
        for it in items:
            if it["cls"] == c:
                it["split"] = plan[it["group"]]
        plan.setdefault("_targets", {})[c] = (class_t, st if c == "defective" else None)
    return plan["_targets"]


def build(items):
    os.makedirs(OUT, exist_ok=True)
    for s in SPLITS:
        os.makedirs(os.path.join(OUT, s))          # 이미 있으면 에러 -> 중복 생성 방지
    for it in items:
        dst = os.path.join(OUT, it["split"], it["file"])
        if os.path.exists(dst):
            sys.exit("[중지] 이름 충돌: {}".format(dst))
        shutil.copy2(it["src"], dst)
        it["dst"] = dst
    with open(MANIFEST, "x", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["split", "class", "class_id", "defect_tag", "group", "file", "source", "md5",
                    "shot_time"])
        for it in sorted(items, key=lambda x: (SPLITS.index(x["split"]), EXPECTED.index(x["cls"]), x["t"])):
            w.writerow([it["split"], it["cls"], EXPECTED.index(it["cls"]), it["tag"], it["group"],
                        it["file"], it["src"], it["md5"],
                        time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(it["t"]))])
    for s in SPLITS:
        with zipfile.ZipFile(ZIPS[s], "x", zipfile.ZIP_STORED) as z:
            for it in sorted((x for x in items if x["split"] == s), key=lambda x: x["file"]):
                z.write(it["dst"], it["file"])


def verify():
    """ZIP 을 실제로 열어 검사. 결과 표 출력. 문제 있으면 exit 1"""
    errs = []
    with open(MANIFEST, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    man = {r["file"]: r for r in rows}
    if len(man) != len(rows):
        errs.append("manifest 에 같은 파일명이 여러 번 있음")
    # 1) 원본 하나가 정확히 한 split, 한 묶음에만
    src_cnt = {}
    for r in rows:
        src_cnt[r["source"]] = src_cnt.get(r["source"], 0) + 1
    errs += ["원본이 여러 번 배정됨: {}".format(s) for s, k in src_cnt.items() if k > 1]
    g_split = {}
    for r in rows:
        g_split.setdefault(r["group"], set()).add(r["split"])
    errs += ["묶음이 여러 split 에 걸침: {} {}".format(g, s) for g, s in g_split.items() if len(s) > 1]
    md5_split = {}
    for r in rows:
        md5_split.setdefault(r["md5"], set()).add(r["group"])
    errs += ["같은 내용(md5)이 다른 묶음에: {}".format(g) for g in md5_split.values() if len(g) > 1]
    # 2) ZIP 실제 열기
    table = {c: {s: 0 for s in SPLITS} for c in EXPECTED}
    tags = {t: {s: 0 for s in SPLITS} for t in DEFECT_TAGS}
    seen = {}
    zip_info = {}
    for s in SPLITS:
        with zipfile.ZipFile(ZIPS[s]) as z:
            bad = z.testzip()
            if bad:
                errs.append("{} CRC 오류: {}".format(ZIPS[s], bad))
            names = z.namelist()
            zip_info[s] = (len(names), os.path.getsize(ZIPS[s]))
            folder = set(os.listdir(os.path.join(OUT, s)))
            if folder != set(names):
                errs.append("{} 폴더와 ZIP 내용이 다름".format(s))
            for nm in names:
                if "/" in nm:
                    errs.append("ZIP 안에 하위 폴더: {}".format(nm))
                if nm in seen:
                    errs.append("파일명 중복: {} ({} / {})".format(nm, seen[nm], s))
                seen[nm] = s
                r = man.get(nm)
                if r is None or r["split"] != s:
                    errs.append("manifest 와 다름: {} in {}".format(nm, s))
                    continue
                data = z.read(nm)
                if hashlib.md5(data).hexdigest() != r["md5"]:
                    errs.append("원본과 내용 다름: {}".format(nm))
                img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                if img is None:
                    errs.append("깨진 이미지: {}".format(nm))
                if not nm.startswith(r["class"] + "_"):
                    errs.append("파일명에 클래스 없음: {}".format(nm))
                table[r["class"]][s] += 1
                if r["class"] == "defective":
                    if r["defect_tag"] not in DEFECT_TAGS or ("_" + r["defect_tag"] + "_") not in nm:
                        errs.append("불량 태그 누락: {}".format(nm))
                    else:
                        tags[r["defect_tag"]][s] += 1
    if set(seen) != set(man):
        errs.append("manifest 파일 {}개 중 ZIP 에 없는 것 {}개".format(len(man), len(set(man) - set(seen))))
    # 3) 원본 보존 확인
    for r in rows:
        if not os.path.exists(r["source"]) or md5(r["source"]) != r["md5"]:
            errs.append("원본이 바뀌었거나 없음: {}".format(r["source"]))
    raw_now = sum(len([f for f in os.listdir(os.path.join(RAW, c)) if f.lower().endswith(".jpg")])
                  for c in EXPECTED if os.path.isdir(os.path.join(RAW, c)))
    # 출력
    print("\n== ZIP 실제 열어서 센 장수 ==")
    for s in SPLITS:
        print("  {}  {}장  {:.1f} MB".format(ZIPS[s], zip_info[s][0], zip_info[s][1] / 1e6))
    print("\n| ID | 클래스 | train | val | test | 합계 | 목표(8:1:1) |")
    print("|---|---|---|---|---|---|---|")
    tot = {s: 0 for s in SPLITS}
    for i, c in enumerate(EXPECTED):
        n = sum(table[c].values())
        t = split_targets(n)
        mark = "" if all(table[c][s] == t[s] for s in SPLITS) else " ← 차이"
        print("| {} | {} | {} | {} | {} | {} | {}/{}/{}{} |".format(
            i, c, table[c]["train"], table[c]["val"], table[c]["test"], n,
            t["train"], t["val"], t["test"], mark))
        for s in SPLITS:
            tot[s] += table[c][s]
    print("| | 합계 | {} | {} | {} | {} | |".format(tot["train"], tot["val"], tot["test"], sum(tot.values())))
    print("\n| defective 유형 | train | val | test | 합계 |")
    print("|---|---|---|---|---|")
    for t in DEFECT_TAGS:
        print("| {} | {} | {} | {} | {} |".format(t, tags[t]["train"], tags[t]["val"], tags[t]["test"],
                                              sum(tags[t].values())))
    multi = sorted(((g, sum(1 for r in rows if r["group"] == g)) for g in g_split), key=lambda x: -x[1])
    multi = [(g, k) for g, k in multi if k > 1]
    print("\n묶음: 전체 {}개, 2장 이상 묶음 {}개 (최대 {}장), 여러 split 에 걸친 묶음 {}개".format(
        len(g_split), len(multi), multi[0][1] if multi else 1, sum(1 for s in g_split.values() if len(s) > 1)))
    low = [(c, sum(table[c].values())) for c in EXPECTED if sum(table[c].values()) < MIN_PER_CLASS]
    print("50장 미만 클래스: {}".format(low if low else "없음"))
    print("raw_images 현재 jpg {}장 / manifest {}장{}".format(
        raw_now, len(rows), "" if raw_now == len(rows) else "  ← 분류 후 원본 폴더 장수가 달라짐(새 촬영 등)"))
    if errs:
        print("\n[검증 실패] {}건".format(len(errs)))
        for e in errs[:50]:
            print("  -", e)
        sys.exit(1)
    print("\n[검증 통과] 깨진 이미지 0, 파일명 중복 0, 묶음/원본 중복 배정 0, ZIP=폴더=manifest, 원본 md5 일치")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true", help="생성 없이 검증만")
    args = ap.parse_args()
    exists = [p for p in [os.path.join(OUT, s) for s in SPLITS] + list(ZIPS.values()) + [MANIFEST]
              if os.path.exists(p)]
    if args.verify or exists:
        if exists and not args.verify:
            print("기존 결과가 있어 새로 만들지 않습니다(중복 추가 방지). 검증만 합니다:")
            for p in exists:
                print("  ", p)
        if not os.path.exists(MANIFEST):
            sys.exit("[중지] {} 가 없어 검증할 수 없습니다. 기존 결과를 확인하세요.".format(MANIFEST))
        verify()
        return
    names = load_classes()
    print("원본 스캔:", RAW)
    items, problems = scan(names)
    for p in problems:
        print("  [제외]", p)
    groups, dup = make_groups(items)
    print("  사용 {}장, 묶음 {}개, 완전 동일 파일 세트 {}개".format(len(items), len(groups), len(dup)))
    for c in names:
        sz = sorted((len(g) for gid, g in groups if items[g[0]]["cls"] == c), reverse=True)
        print("  {:<15} {}장 -> 묶음 {}개 (2장 이상: {})".format(c, sum(sz), len(sz), [s for s in sz if s > 1]))
    targets = assign(items, groups)
    dt = targets["defective"][1]
    if dt:
        print("  defective 유형별 목표 train/val/test:",
              ", ".join("{} {}/{}/{}".format(k, v["train"], v["val"], v["test"]) for k, v in sorted(dt.items())))
    build(items)
    print("생성 완료:", OUT)
    verify()


if __name__ == "__main__":
    main()
