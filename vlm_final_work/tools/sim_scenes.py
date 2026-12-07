#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""200 개 가상 장면: 충돌 회피 설정별 안전성 · 실용성 비교 (모터 · 카메라 없음, 재현 가능한 시드)

가상 정답 (가정값 - 실측 아님, 결과 해석 시 주의)
  TRUE_ARM_R  : 실제 팔 · 그리퍼 축 반폭 (가정 18 mm)
  좌표 오차   : 검출 좌표 = 실제 + N(0, 4 mm), 10 % 는 N(0, 10 mm)
  물체 크기   : make_zone_map.SIZE (실측 표), 높이 = max(SIZE, 파지 파라미터 h)
  가림        : OCCLUDE_P 확률로 장애물 하나가 검출에서 빠짐 (실제로는 있음)
비교 설정 (같은 장면 · 같은 후보 경로에서 판정만 다름)
  baseline : 기존 코드 (check_prims: 서보 범위 · 작업대 · 베이스만, 장애물 검사 없음, 기존 경로 하나)
  guard_33 : 현재 기본 ARM_R 25 + COORD_ERR 8
  guard_25 : 완화 ARM_R 20 + COORD_ERR 5
  guard_40 : 강화 ARM_R 30 + COORD_ERR 10
지표
  unsafe_approved : 승인한 경로가 가상 정답에서 충돌 (위험 승인)
  over_block      : 차단했지만 후보 중 가상 정답에서 안전한 경로가 있었음 (과잉 차단)
  completed       : 승인 + 가상 정답에서 안전 (작업 완료 가능)
  alt_found       : 기존 경로가 (정답에서) 위험했는데 안전한 대체 경로를 골라 완료
  plan_s          : 후보 판정 시간 (Jetson 실측, 이 스크립트 안에서)
  exec_s_est      : 동작 시간 추정 = 이동마다 max(0.5, 관절 최대 이동/60도/s) + 0.1 (dofbot_arm._send 공식) + 관측 2 s (가정)

  python3 tools/sim_scenes.py [--n 200] [--seed 20261207]   -> log/sim_scenes.json + 표
"""
from __future__ import print_function

import argparse
import io
import json
import math
import os
import random
import sys
import time
import types

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
os.chdir(HERE)
import collision_guard as CG  # noqa: E402
import homography_move as HM  # noqa: E402
import robot_executor as RE  # noqa: E402

TRUE_ARM_R = 18.0
NOISE, NOISE_BIG, BIG_P, OCCLUDE_P = 4.0, 10.0, 0.10, 0.10
OBS_S = 2.0
CONFIGS = [("guard_33", 25.0, 8.0), ("guard_25", 20.0, 5.0), ("guard_40", 30.0, 10.0)]
LOW = ["table tennis ball", "cube", "battery", "eraser"]
TALL = ["Vita 500", "paper cup"]
ARM = types.SimpleNamespace(LOOK=[90.0, 120.0, 0.0, 0.0, 90.0], WORKSPACE=dict(x=(0, 300), y=(-260, 260), z=(5, 300)),
                            MARGIN=3.0, GRIP_OPEN=30, GRIP_CLOSE=135)
A = types.SimpleNamespace(**{"cli_" + k: None for k in HM.PARAM_KEYS})
A.store, _ = HM.load_params(HM.PARAMS_FILE)
BOX = {"left": tuple(HM.BOX_LEFT), "right": tuple(HM.BOX_RIGHT)}


def row(label, x, y):
    return (None, label, HM.params_for(label, A), float(x), float(y), {})


def gen_scene(rng, kind):
    """(종류, 실제 물체 [(label, x, y)], 대상 index)"""
    def pos(xr=(170, 270), yr=(-110, 110)):
        return rng.uniform(*xr), rng.uniform(*yr)
    n = {"single": 1, "multi": rng.randint(2, 6), "tall_mix": rng.randint(3, 5), "dense": rng.randint(4, 6),
         "edge": rng.randint(2, 4), "noise": rng.randint(2, 5), "defect_mix": rng.randint(3, 5),
         "moved": rng.randint(2, 4), "occlude": rng.randint(3, 5), "nopath": 3}[kind]
    objs = []
    for i in range(n):
        lab = rng.choice(LOW + TALL) if kind not in ("tall_mix",) else rng.choice(TALL if i % 2 else LOW)
        if kind == "defect_mix" and i % 2:
            lab = rng.choice(["defective item:ball", "defective item:cup", "defective item:vita"])
        for _ in range(60):
            if kind == "dense":
                x, y = pos((190, 240), (-40, 40))
            elif kind == "edge":
                x, y = pos((170, 270), (85, 130) if rng.random() < 0.5 else (-130, -85))
            else:
                x, y = pos()
            if all(math.hypot(x - ox, y - oy) >= (34 if kind != "dense" else 30) for _l, ox, oy in objs):
                break
        objs.append((lab, x, y))
    if kind == "nopath":                                   # 대상 양옆에 가까운 큐브 (경로 없음 기대)
        tx, ty = 210.0, 0.0
        objs = [("cube", tx, ty), ("cube", tx, ty + 36.0), ("cube", tx, ty - 36.0)]
    return objs, 0


def detect(rng, objs, kind):
    """검출 결과 (좌표 오차 · 가림). 대상 (0) 은 항상 검출"""
    out = []
    for i, (lab, x, y) in enumerate(objs):
        if i > 0 and kind in ("occlude",) and rng.random() < 0.5:
            continue
        if i > 0 and rng.random() < OCCLUDE_P * (kind == "multi"):
            continue
        s = NOISE_BIG if (rng.random() < BIG_P or kind == "noise") else NOISE
        dx, dy = rng.gauss(0, s), rng.gauss(0, s)
        if kind == "moved" and i == 0:
            dx, dy = dx + rng.uniform(-6, 6), dy + rng.uniform(-6, 6)   # 재검출로 따라간 뒤 남는 오차
        out.append(row(lab, x + dx, y + dy))
    return out


def exec_time(start, prims):
    cur, t = list(start), OBS_S
    for kind, v in prims:
        if kind == "move":
            d = max(abs(a - b) for a, b in zip(cur, v))
            t += max(0.5, d / 60.0) + 0.1
            cur = list(v)
        else:
            t += 0.5
    return t


def with_params(arm_r, err, fn):
    old = CG.ARM_R, CG.COORD_ERR_MM
    CG.ARM_R, CG.COORD_ERR_MM = arm_r, err
    try:
        return fn()
    finally:
        CG.ARM_R, CG.COORD_ERR_MM = old


def truth_check(start, prims, obs, held, gap):
    if gap is None:
        return CG.check_collision(start, prims, obs, held)[0]
    old = CG.HELD_GAP_MM
    CG.HELD_GAP_MM = gap
    try:
        return CG.check_collision(start, prims, obs, held)[0]
    finally:
        CG.HELD_GAP_MM = old


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=20261207)
    ap.add_argument("--true-arm-r", type=float, default=TRUE_ARM_R, help="가상 정답 팔 반폭 (민감도)")
    ap.add_argument("--true-held-gap", type=float, default=None, help="가상 정답 쥔 물체 간격 (기본 = 설정값)")
    ap.add_argument("--out", default="log/sim_scenes.json")
    a0 = ap.parse_args()
    rng = random.Random(a0.seed)
    kinds = ["single", "multi", "tall_mix", "dense", "edge", "noise", "defect_mix", "moved", "occlude", "nopath"]
    names = ["baseline"] + [c[0] for c in CONFIGS]
    agg = dict((n, dict(scenes=0, approved=0, unsafe_approved=0, over_block=0, completed=0, alt_found=0,
                        plan_s=0.0, plan_max=0.0, exec_s=0.0, blocked=0, truly_impossible=0)) for n in names)
    per_kind = {}
    t_all = time.time()
    for si in range(a0.n):
        kind = kinds[si % len(kinds)]
        objs, ti = gen_scene(rng, kind)
        dets = detect(rng, objs, kind)
        target = dets[0]
        box = BOX["left" if rng.random() < 0.5 else "right"]
        k, err = RE.plan_motion(ARM, target, dets, box)
        if k is None:
            continue
        start = ARM.LOOK
        true_obs = CG.obstacles([row(l, x, y) for l, x, y in objs], row(*objs[0]))
        r_t, h_t, _ = CG.obj_size(target[1], target[2])
        held = dict(r=r_t, h=h_t, tz=k["tz"])
        judged_obs = CG.obstacles(dets, target)
        cands = []
        for name, k2, nwp in CG.candidates(ARM, k, CG._tcp(ARM.LOOK)):
            sim = RE.ArmProxy(ARM, False, start=start)
            ok = RE.seq_pick(sim, k2) and RE.seq_place(sim, k2)
            if not ok:
                continue
            ok, _ = RE.check_prims(start, sim.prims, len(k2.get("via_pick") or []))
            if not ok:
                continue
            truth = with_params(a0.true_arm_r, 0.0, lambda: truth_check(start, sim.prims, true_obs, held, a0.true_held_gap))
            cands.append(dict(name=name, nwp=nwp, prims=list(sim.prims), truth=truth,
                              cost=CG.joint_cost(start, sim.prims) + CG.WAYPOINT_COST * nwp))
        if not cands:
            continue
        any_safe = any(c["truth"] for c in cands)
        for n in names:
            g = agg[n]
            g["scenes"] += 1
            pk = per_kind.setdefault(kind, dict((m, dict(n=0, completed=0, unsafe=0, over=0)) for m in names))
            pk[n]["n"] += 1
            t0 = time.time()
            if n == "baseline":
                chosen = cands[0] if cands[0]["name"] == u"기존 경로" else None
            else:
                _, ar, er = [c for c in CONFIGS if c[0] == n][0]
                chosen, best_tier = None, None
                for c in sorted(cands, key=lambda c: c["nwp"]):
                    if best_tier is not None and c["nwp"] > best_tier:
                        break
                    ok = with_params(ar, er, lambda: CG.check_collision(start, c["prims"], judged_obs, held)[0])
                    if ok and (chosen is None or c["cost"] < chosen["cost"]):
                        chosen, best_tier = c, c["nwp"]
            g["plan_s"] += time.time() - t0
            g["plan_max"] = max(g["plan_max"], time.time() - t0)
            if chosen is None:
                g["blocked"] += 1
                if any_safe:
                    g["over_block"] += 1
                    pk[n]["over"] += 1
                else:
                    g["truly_impossible"] += 1
                continue
            g["approved"] += 1
            if not chosen["truth"]:
                g["unsafe_approved"] += 1
                pk[n]["unsafe"] += 1
                continue
            g["completed"] += 1
            pk[n]["completed"] += 1
            g["exec_s"] += exec_time(start, chosen["prims"])
            if chosen["name"] != u"기존 경로" and not cands[0]["truth"] and cands[0]["name"] == u"기존 경로":
                g["alt_found"] += 1
        if (si + 1) % 20 == 0:
            print(u"  %d/%d 장면 (%.0f s)" % (si + 1, a0.n, time.time() - t_all))
            sys.stdout.flush()
    res = dict(seed=a0.seed, n=a0.n, assumptions=dict(TRUE_ARM_R=a0.true_arm_r, TRUE_HELD_GAP=a0.true_held_gap, NOISE=NOISE, NOISE_BIG=NOISE_BIG, BIG_P=BIG_P,
                                                       OCCLUDE_P=OCCLUDE_P, OBS_S=OBS_S),
               configs=CONFIGS, aggregate=agg, per_kind=per_kind, elapsed_s=round(time.time() - t_all, 1))
    with io.open(a0.out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print(u"\n설정        장면  완료율  위험승인율  과잉차단율  대체경로  경로없음  평균판정ms  최대판정ms  평균동작s(추정)")
    for n in names:
        g = agg[n]
        s = float(max(1, g["scenes"]))
        print(u"%-10s %5d  %5.1f%%  %7.1f%%  %8.1f%%  %6d  %6d  %8.0f  %8.0f  %8.1f" % (
            n, g["scenes"], 100 * g["completed"] / s, 100 * g["unsafe_approved"] / s, 100 * g["over_block"] / s,
            g["alt_found"], g["truly_impossible"], 1000 * g["plan_s"] / s, 1000 * g["plan_max"], g["exec_s"] / max(1, g["completed"])))
    print(u"\n장면 종류별 (완료 / 위험 승인 / 과잉 차단)")
    for kind, d in per_kind.items():
        print(u"  %-10s " % kind + u"  ".join(u"%s %d/%d/%d (n=%d)" % (m, d[m]["completed"], d[m]["unsafe"], d[m]["over"], d[m]["n"])
                                             for m in names))
    print(u"저장: %s (%.0f s)" % (a0.out, res["elapsed_s"]))


if __name__ == "__main__":
    main()
