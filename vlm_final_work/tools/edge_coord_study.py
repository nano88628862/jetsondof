#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""잘린 물체 좌표 보정 실측 비교 (모터 · 카메라 없음: 이미 한 '전체 탐색' 기록만 읽음)

  물체를 보정판 마커 중심 (calib_board: x 정면 · y 왼쪽, 33 mm 간격) 또는 자로 잰 위치에 놓고 웹 '전체 탐색' 1 회 ->
  python3 tools/edge_coord_study.py --truth "Vita 500@78" --grip 70          # 마지막 탐색 기록, 마커 78 = (217, -16)
  python3 tools/edge_coord_study.py --truth "paper cup=210,42" --scan -2       # 끝에서 두 번째 탐색, 직접 잰 좌표
  비교: 기존 bbox 중심 좌표 (자세별) / 원기둥 맞춤 (자세별) / 여러 자세 함께 맞춤 / 다중 관측 통합 (현재 실행기가 쓰는 값)
  허용 오차 = (그리퍼 열린 안쪽 폭 - 물체 폭) / 2  (--grip 을 주면)
  결과는 log/edge_coord_study.jsonl 에 쌓임 (물체 · 위치 여러 번 -> --summary 로 종합)
"""
from __future__ import print_function

import argparse
import io
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
os.chdir(HERE)
import numpy as np  # noqa: E402
import calib_board as CB  # noqa: E402
import dofbot_kin as K  # noqa: E402
import edge_fit as EF  # noqa: E402
import homography_move as HM  # noqa: E402
import view_planner as V  # noqa: E402

OUT = "log/edge_coord_study.jsonl"


def base(n):
    return n.split(":")[0]


def parse_truth(s):
    name, pos = (s.split("@", 1) if "@" in s else s.split("=", 1))
    if "@" in s:
        x, y = CB.marker_center(int(pos))
        src = u"마커 %s" % pos
    else:
        x, y = [float(v) for v in pos.split(",")]
        src = u"직접 측정"
    return name.strip(), float(x), float(y), src


def width_of(name):
    prof = EF.shape_of(name)
    return 2.0 * max(r for _z, r in prof) if prof else None


def study(rec, name, tx, ty, grip, H, cam):
    dets = [q for q in rec.get("dets") or [] if base(q["name"]) == base(name) and math.hypot(q["x"] - tx, q["y"] - ty) <= 80]
    rows, views = [], []
    for q in dets:
        box = [float(b) for b in q["box"][:4]]
        f = EF.fit([(box, q["view"])], name, H, cam, HM.BASE_GAIN, (q["x"], q["y"]))
        rows.append(dict(view=q.get("vname"), s1=q["view"], round=q.get("round"), conf=q.get("conf"), cut=EF.cut_sides(box),
                         center_err=round(math.hypot(q["x"] - tx, q["y"] - ty), 1),
                         fit_err=round(math.hypot(f["x"] - tx, f["y"] - ty), 1) if f["ok"] else None,
                         fit_why=f.get("why"), fit_rms=f.get("rms_px")))
        views.append((box, q["view"]))
    joint = EF.fit(views, name, H, cam, HM.BASE_GAIN, (float(np.mean([q["x"] for q in dets])), float(np.mean([q["y"] for q in dets])))) \
        if views else dict(ok=False, why=u"검출 없음")
    objs = [o for o in rec.get("objects") or [] if base(o["name"]) == base(name)]
    fused = min(objs, key=lambda o: math.hypot(o["x"] - tx, o["y"] - ty)) if objs else None
    w = width_of(name)
    tol = round((grip - w) / 2.0, 1) if grip and w else None
    return dict(t=rec.get("t"), name=name, truth=[tx, ty], dets=rows, tol_mm=tol,
                joint_err=round(math.hypot(joint["x"] - tx, joint["y"] - ty), 1) if joint.get("ok") else None,
                joint_xy=[joint.get("x"), joint.get("y")], joint_why=joint.get("why"),
                fused_err=round(math.hypot(fused["x"] - tx, fused["y"] - ty), 1) if fused else None,
                fused_hold=bool(fused and fused.get("hold")))


def show(r):
    print(u"\n== %s 실제 (%.0f, %.0f) | 탐색 %s | 허용 오차 %s" % (r["name"], r["truth"][0], r["truth"][1], r["t"],
                                                         u"%.1f mm" % r["tol_mm"] if r["tol_mm"] is not None else u"미정 (--grip 필요)"))
    print(u"   자세        회차 conf   잘림            기존 중심 오차   원기둥 맞춤 오차")
    for d in r["dets"]:
        print(u"   %-11s %-4s %.2f  %-15s %6.1f mm       %s" % (d["view"], d["round"], d["conf"] or 0, ",".join(d["cut"]) or "-",
              d["center_err"], (u"%6.1f mm (rms %.1f px)" % (d["fit_err"], d["fit_rms"])) if d["fit_err"] is not None else d["fit_why"]))
    print(u"   여러 자세 함께 맞춤: %s | 현재 다중 관측 통합 좌표: %s%s" % (
        (u"%.1f mm" % r["joint_err"]) if r["joint_err"] is not None else r["joint_why"],
        (u"%.1f mm" % r["fused_err"]) if r["fused_err"] is not None else u"없음", u" (보류됨)" if r["fused_hold"] else u""))
    if r["tol_mm"] is not None and r["joint_err"] is not None:
        print(u"   -> 함께 맞춤 %s 허용 오차" % (u"이내" if r["joint_err"] <= r["tol_mm"] else u"초과"))


def summary():
    L = [json.loads(l) for l in io.open(OUT, encoding="utf-8")] if os.path.exists(OUT) else []
    print(u"누적 %d 건" % len(L))
    by = {}
    for r in L:
        for d in r["dets"]:
            k = (r["name"], "잘림" if d["cut"] else "온전")
            by.setdefault(k, {"center": [], "fit": []})
            by[k]["center"].append(d["center_err"])
            if d["fit_err"] is not None:
                by[k]["fit"].append(d["fit_err"])
    for k, v in sorted(by.items()):
        c, f = np.array(v["center"]), np.array(v["fit"] or [np.nan])
        print(u"%-12s %-3s 장 %3d | 기존 중심 median %5.1f p90 %5.1f | 맞춤 median %5.1f p90 %5.1f mm (맞춤 가능 %d)" % (
            k[0], k[1], len(c), np.median(c), np.percentile(c, 90), np.nanmedian(f), np.nanpercentile(f, 90), len(v["fit"])))
    for r in L:
        print(u"  %s %-10s (%.0f,%.0f) 함께 맞춤 %s / 통합 %s / 허용 %s" % (r["t"], r["name"], r["truth"][0], r["truth"][1],
              r["joint_err"], r["fused_err"], r["tol_mm"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--truth", action="append", default=[], help='"이름@마커번호" 또는 "이름=x,y" (여러 개 가능)')
    ap.add_argument("--scan", type=int, default=-1, help="multi_view.jsonl 의 몇 번째 기록 (-1 = 마지막)")
    ap.add_argument("--grip", type=float, default=None, help="그리퍼 열린 안쪽 폭 mm (허용 오차 계산)")
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    if a.summary:
        return summary()
    H = np.load("H.npy")
    cam = tuple(float(v) for v in V.chain(K.servo_to_q([90.0, 120.0, 0.0, 0.0, 90.0]))["cam"])
    recs = [json.loads(l) for l in io.open("log/multi_view.jsonl", encoding="utf-8") if l.strip()]
    rec = recs[a.scan]
    print(u"탐색 기록: %s (상태 %s, 자세 %d 장)" % (rec.get("t"), rec.get("status"), len(rec.get("views") or [])))
    with io.open(OUT, "a", encoding="utf-8") as f:
        for s in a.truth:
            name, tx, ty, src = parse_truth(s)
            r = study(rec, name, tx, ty, a.grip, H, cam)
            r["truth_src"] = src
            r["recorded"] = time.strftime("%Y-%m-%d %H:%M:%S")
            show(r)
            f.write(json.dumps(r, ensure_ascii=False) + u"\n")


if __name__ == "__main__":
    main()
