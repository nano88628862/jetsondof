#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""기존 다중 관측 로그 (log/multi_view.jsonl) 를 개선 전 (multi_view_orig) / 후 (multi_view) 로직에 다시 넣어 비교
모터 · 카메라 · 검출기 사용 안 함 (로그에 남은 YOLO 원본 검출만 사용)

  cd 작업본 && python3 tools/class_replay.py            # 요약 출력 + log/class_replay.jsonl
  python3 tools/class_replay.py --show 50 54           # 특정 로그 줄의 물체별 상세
비교 1 (LOOK 투표, L3 장면과 같은 경로): 회차마다 LOOK 검출을 한 '장' 으로 vote_groups
비교 2 (다중 관측 병합): 자세 · 회차별 검출을 그대로 fuse
"""
from __future__ import print_function

import argparse
import copy
import io
import json
import os
import sys
import types

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
os.chdir(HERE)
import numpy as np  # noqa: E402
import dofbot_kin as K  # noqa: E402
import homography_move as HM  # noqa: E402
import multi_view as NEW  # noqa: E402
import multi_view_orig as OLD  # noqa: E402
import view_planner as V  # noqa: E402

LOOK = [90.0, 120.0, 0.0, 0.0, 90.0]


def setup():
    H = np.load("H.npy")
    cam = tuple(float(v) for v in V.chain(K.servo_to_q(LOOK))["cam"])
    a = types.SimpleNamespace(**{"cli_" + k: None for k in HM.PARAM_KEYS})
    a.store, _ = HM.load_params(HM.PARAMS_FILE)
    return H, cam, a


def views_of(rec):
    """로그 한 줄 -> fuse 입력 (자세 · 회차마다 dets). 로그의 det 는 VOTE_SHOTS=1 투표 결과 = 그 장의 원본 검출"""
    out = {}
    for d in rec["dets"]:
        k = (float(d["view"]), int(d.get("round", 1)))
        out.setdefault(k, dict(s1=k[0], name=d.get("vname"), round=k[1], dets=[]))["dets"].append(d)
    return [out[k] for k in sorted(out, key=lambda k: (k[1], -k[0]))]


def raw_shot(d):
    return dict(box=d["box"], label=d["name"], name=d["name"], base=d["base"], conf=float(d["conf"]),
                x=float(d["x"]), y=float(d["y"]), h=float(d["h"]), edge=int(d.get("edge") or 0), view=float(d["view"]),
                edge_sides=d.get("edge_sides") or [], edge_severe=bool(d.get("edge_severe")))


def obj_key(o):
    return (round(o["x"] / 20.0), round(o["y"] / 20.0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default="log/multi_view.jsonl")
    ap.add_argument("--show", type=int, nargs="*", default=[])
    a0 = ap.parse_args()
    H, cam, a = setup()
    lines = io.open(a0.log, encoding="utf-8").readlines()
    out = io.open("log/class_replay.jsonl", "w", encoding="utf-8")
    stat = dict(runs=0, look_groups=0, look_changed=0, look_conflict=0, look_weak=0,
                fuse_old=0, fuse_new=0, fuse_class_changed=0, fuse_conflict=0, fuse_weak=0, fuse_cut_only=0,
                old_mixed_vote_objs=0, new_mixed_merge_objs=0)
    for ln, l in enumerate(lines):
        try:
            rec = json.loads(l)
        except ValueError:
            continue
        if rec.get("status") != "ok" or not rec.get("dets"):
            continue
        stat["runs"] += 1
        vs = views_of(rec)
        # ---- 비교 1: LOOK 투표 (회차 = 장)
        look_shots = [[raw_shot(d) for d in v["dets"]] for v in vs if abs(v["s1"] - 90.0) < 0.5]
        lo = OLD.vote_groups(copy.deepcopy(look_shots)) if look_shots else []
        ln_ = NEW.vote_groups(copy.deepcopy(look_shots)) if look_shots else []
        look_rows = []
        for gn in ln_:
            go = min(lo, key=lambda g: abs(g["x"] - gn["x"]) + abs(g["y"] - gn["y"])) if lo else None
            stat["look_groups"] += 1
            changed = go is not None and go["base"] != gn["base"]
            stat["look_changed"] += changed
            stat["look_conflict"] += gn["class_status"] == "conflict"
            stat["look_weak"] += gn["class_status"] == "weak"
            look_rows.append(dict(x=round(gn["x"]), y=round(gn["y"]), old=go and go["base"], old_votes=go and go["votes"],
                                  new=gn["base"], status=gn["class_status"], scores=gn["class_scores"],
                                  reason=gn["class_reason"], evidence=NEW._ev_compact(gn["evidence"])))
        # ---- 비교 2: 다중 관측 병합
        fo = OLD.fuse(copy.deepcopy(vs), H, cam, a)["objects"]
        fn = NEW.fuse(copy.deepcopy(vs), H, cam, a)["objects"]
        stat["fuse_old"] += len(fo)
        stat["fuse_new"] += len(fn)
        fuse_rows = []
        for o in fn:
            p = min(fo, key=lambda q: abs(q["x"] - o["x"]) + abs(q["y"] - o["y"])) if fo else None
            ch = p is not None and abs(p["x"] - o["x"]) + abs(p["y"] - o["y"]) < 30 and p["final"] != o["final"]
            stat["fuse_class_changed"] += ch
            stat["fuse_conflict"] += o["class_status"] == "conflict"
            stat["fuse_weak"] += o["class_status"] == "weak"
            stat["fuse_cut_only"] += bool(o["edge"])
            stat["new_mixed_merge_objs"] += any(u"다른 클래스" in m for m in o["merge"])
            fuse_rows.append(dict(x=o["x"], y=o["y"], old=p and dict(final=p["final"], votes=p["votes"], x=p["x"], y=p["y"],
                                                                     graspable=p["graspable"]),
                                  new=o["final"], status=o["class_status"], scores=o["class_scores"], reason=o["class_reason"],
                                  graspable=o["graspable"], block=o["block"], evidence=o["evidence"], merge=o["merge"],
                                  hold=o.get("hold"), hold_reason=o.get("hold_reason"), dup_fragments=o.get("dup_fragments"),
                                  distinct_note=o.get("distinct_note"), rep_view=o.get("rep_view"), edge=o.get("edge")))
        stat["old_mixed_vote_objs"] += sum(1 for p in fo if len(p["votes"]) > 1)
        out.write(json.dumps(dict(line=ln, t=rec.get("t"), look=look_rows, fuse=fuse_rows,
                                  n_old=len(fo), n_new=len(fn)), ensure_ascii=False) + u"\n")
        if ln in a0.show:
            print(u"\n==== 로그 %d줄 (%s)" % (ln, rec.get("t")))
            print(u" [LOOK 투표]")
            for r in look_rows:
                print(u"  (%s,%s) 전 %s %s -> 후 %s [%s] %s" % (r["x"], r["y"], r["old"], r["old_votes"], r["new"], r["status"], r["reason"]))
                for e in r["evidence"]:
                    print(u"      근거 %s conf %.2f %s 장 %s  가중치 %.2f" % (e[0], e[1], (u"온전", u"가벼운 잘림", u"심한 잘림")[e[2]],
                                                                   e[4], NEW.ev_weight(e[1], e[2])))
            print(u" [다중 관측 병합]")
            for r in fuse_rows:
                print(u"  (%.0f,%.0f) 전 %s -> 후 %s [%s] 파지 %s  %s" % (
                    r["x"], r["y"], r["old"] and (r["old"]["final"], r["old"]["votes"]), r["new"], r["status"],
                    u"가능" if r["graspable"] else u"보류", r["reason"]))
                for m in r["merge"]:
                    print(u"      병합: " + m)
                for b in r["block"]:
                    print(u"      보류: " + b)
    out.close()
    print(json.dumps(stat, ensure_ascii=False))
    print(u"기록: log/class_replay.jsonl")


if __name__ == "__main__":
    main()
