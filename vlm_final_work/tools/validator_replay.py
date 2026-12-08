#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""저장된 실제 계획 (Gemini · 규칙) 을 기존 / 새 검증기에 다시 넣어 비교 — API · 모터 · 카메라 없음
  1. log/plan_eval_*.jsonl : 실제 Gemini 계획 + 사람이 정한 기대 (match) -> 맞는 계획 거부 (과잉) / 틀린 계획 통과 (놓침)
  2. log/vlm_runs.jsonl    : 실제 운영 명령 (command_web) 의 계획 -> 판단이 바뀐 명령 목록
  cd ~/project/vlm_final_work && python3 tools/validator_replay.py
"""
from __future__ import print_function

import glob
import io
import json
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "tests"))
os.chdir(HERE)
import validator as NEW  # noqa: E402
import _validator_orig as OLD  # noqa: E402
sys.path.insert(0, os.path.join(HERE, "tools"))
import plan_eval as PE  # noqa: E402


def load(p):
    with io.open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


print(u"== 1. plan_eval (실제 Gemini 계획, 기대 결과 있음)")
for p in sorted(glob.glob("log/plan_eval_*.jsonl")):
    rows = load(p)
    n = dict(ok_pass_old=0, ok_pass_new=0, bad_rej_old=0, bad_rej_new=0, ok=0, bad=0)
    diff = []
    for r in rows:
        if not isinstance(r.get("plan"), dict) or r["plan"].get("status") != "ok":
            continue
        scene = [o for o in PE.SCENE if o["id"] in r["scene"]] if r.get("scene") else PE.SCENE
        eo = OLD.validate(r["plan"], scene, PE.BOXES, r["command"])
        en = NEW.validate(r["plan"], scene, PE.BOXES, r["command"])
        k = "ok" if r.get("match") else "bad"
        n[k] += 1
        if k == "ok":
            n["ok_pass_old"] += not eo
            n["ok_pass_new"] += not en
        else:
            n["bad_rej_old"] += bool(eo)
            n["bad_rej_new"] += bool(en)
        if bool(eo) != bool(en):
            diff.append((k, r["command"], eo[:1], en[:1]))
    print(u"%s: 맞는 계획 %d 중 통과 기존 %d / 새 %d | 틀린 계획 %d 중 거부 기존 %d / 새 %d" % (
        os.path.basename(p), n["ok"], n["ok_pass_old"], n["ok_pass_new"], n["bad"], n["bad_rej_old"], n["bad_rej_new"]))
    for d in diff:
        print(u"   바뀜 [%s] %s\n        기존 %s\n        새   %s" % d)

print(u"\n== 2. 실제 운영 명령 (log/vlm_runs.jsonl, command_web)")
rows = [r for r in load("log/vlm_runs.jsonl") if r.get("src") == "command_web" and r.get("command")
        and isinstance(r.get("plan"), dict) and r["plan"].get("status") == "ok" and r.get("objects")]
ch = []
for r in rows:
    boxes = ("left", "right")
    eo = OLD.validate(r["plan"], r["objects"], boxes, r["command"])
    en = NEW.validate(r["plan"], r["objects"], boxes, r["command"])
    if bool(eo) != bool(en):
        ch.append((r["command"], [(s.get("object_id"), s.get("box")) for s in r["plan"]["steps"]], eo[:1], en[:1]))
print(u"ok 계획 %d 개 중 판단이 바뀐 명령 %d 개" % (len(rows), len(ch)))
for c in ch:
    print(u"   %s  계획 %s\n        기존 %s\n        새   %s" % c)
