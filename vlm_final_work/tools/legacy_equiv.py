#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""운영본 vs 개선본 (legacy 경로 모드) 이동 경로 동등성 검사 — 모터 · 카메라 없음

실제 로그 (운영본 log/vlm_runs.jsonl) 의 모든 계획 단계에 대해, 지정한 코드 폴더의 robot_executor 로
  plan_motion -> 기록 전용 팔로 seq_pick / seq_place (또는 들고 LOOK) -> check_prims
를 계산해 서보 명령 순서와 사전 점검 결과를 JSON 으로 저장한다. 두 폴더 결과를 --compare 로 대조.

  python3 tools/legacy_equiv.py dump --impl ~/project/vlm            --out /tmp/eq_ops.json
  python3 tools/legacy_equiv.py dump --impl ~/project/vlm_final_work --out /tmp/eq_fin.json --legacy
  python3 tools/legacy_equiv.py compare /tmp/eq_ops.json /tmp/eq_fin.json
"""
from __future__ import print_function

import argparse
import io
import json
import os
import sys
import types


def block_hw():
    stub = types.ModuleType("Arm_Lib")

    def _no(*a, **k):
        raise RuntimeError("하드웨어 접근 금지")
    stub.Arm_Device = _no
    sys.modules["Arm_Lib"] = stub
    try:
        import cv2
        cv2.VideoCapture = _no
    except ImportError:
        pass


def dump(a):
    block_hw()
    impl = os.path.abspath(os.path.expanduser(a.impl))
    sys.path.insert(0, impl)
    os.chdir(impl)
    import homography_move as HM
    import robot_executor as RE
    if a.legacy:
        assert getattr(RE, "PATH_MODE", None) == "legacy", "개선본 PATH_MODE 가 legacy 가 아님: %r" % getattr(RE, "PATH_MODE", None)
    arm = types.SimpleNamespace(LOOK=[90.0, 120.0, 0.0, 0.0, 90.0], WORKSPACE=dict(x=(0, 300), y=(-260, 260), z=(5, 300)),
                                MARGIN=3.0, GRIP_OPEN=30, GRIP_CLOSE=135)
    A = types.SimpleNamespace(**{"cli_" + k: None for k in HM.PARAM_KEYS})
    A.store, _ = HM.load_params(HM.PARAMS_FILE)
    boxes = {"left": tuple(HM.BOX_LEFT), "right": tuple(HM.BOX_RIGHT)}
    out = {}
    with io.open(os.path.expanduser(a.log), encoding="utf-8") as f:
        runs = [json.loads(l) for l in f if l.strip()]
    for r in runs:
        objs = r.get("objects") or []
        rows = [(None, o["name"], HM.params_for(o["name"], A), float(o["x"]), float(o["y"]), {}) for o in objs]
        by_id = {o["id"]: i for i, o in enumerate(objs)}
        for si, st in enumerate((r.get("plan") or {}).get("steps") or []):
            key = u"%.3f/%d" % (r["t"], si)
            if st.get("object_id") not in by_id:
                out[key] = dict(status="no_object")
                continue
            row = rows[by_id[st["object_id"]]]
            place = None if st.get("action") == "hold" or st.get("box") in (None, "none") else boxes.get(st.get("box"))
            k, err = RE.plan_motion(arm, row, rows, place)
            if k is None:
                out[key] = dict(status="plan_fail", why=err)
                continue
            sim = RE.ArmProxy(arm, False, start=arm.LOOK)
            if place:
                ok = RE.seq_pick(sim, k) and RE.seq_place(sim, k)
            else:
                ok = RE.seq_pick(sim, k)
                if ok:
                    sim.move_pose(arm.LOOK)
            prims = [[kind, [round(x, 3) for x in v] if isinstance(v, (list, tuple)) else round(float(v), 3)] for kind, v in sim.prims]
            if not ok:
                out[key] = dict(status="ik_fail", prims=prims)
                continue
            ok, why = RE.check_prims(arm.LOOK, sim.prims)
            out[key] = dict(status="ok" if ok else "check_fail", why=why, prims=prims)
    with io.open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)
    print(u"%s: 단계 %d 개 -> %s" % (impl, len(out), a.out))


def compare(a):
    A = json.load(io.open(a.a, encoding="utf-8"))
    B = json.load(io.open(a.b, encoding="utf-8"))
    same = diff_status = diff_prims = 0
    examples = []
    from collections import Counter
    st = Counter()
    for k in sorted(set(A) | set(B)):
        x, y = A.get(k), B.get(k)
        st[(x or {}).get("status")] += 1
        if x is None or y is None or x.get("status") != y.get("status"):
            diff_status += 1
            examples.append((k, (x or {}).get("status"), (y or {}).get("status"), (y or {}).get("why") or (x or {}).get("why")))
        elif x.get("prims") != y.get("prims"):
            diff_prims += 1
            examples.append((k, "prims 다름", len(x.get("prims") or []), len(y.get("prims") or [])))
        else:
            same += 1
    print(u"단계 %d 개: 같음 %d, 판정 다름 %d, 명령 순서 다름 %d" % (len(set(A) | set(B)), same, diff_status, diff_prims))
    print(u"운영본 판정 분포:", dict(st))
    for e in examples[:10]:
        print(u"  다름:", e)
    sys.exit(0 if diff_status == 0 and diff_prims == 0 else 1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd")
    d = sp.add_parser("dump")
    d.add_argument("--impl", required=True)
    d.add_argument("--out", required=True)
    d.add_argument("--log", default="~/project/vlm/log/vlm_runs.jsonl")
    d.add_argument("--legacy", action="store_true", help="개선본: PATH_MODE == legacy 확인")
    c = sp.add_parser("compare")
    c.add_argument("a")
    c.add_argument("b")
    a = ap.parse_args()
    dump(a) if a.cmd == "dump" else compare(a)
