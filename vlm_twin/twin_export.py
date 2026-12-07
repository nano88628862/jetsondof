#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""응팔 Digital Twin & Mission Control — 기존 실행 로그 -> 관제 페이지 (HTML 한 파일)

Jetson 은 '계산 · 묶기' 만 한다 (CPU 몇 분, nice 권장). 그림은 Host PC 브라우저가 SVG 로 그린다.
  - 모터 · 카메라 · 서버 없음. Arm_Lib / cv2.VideoCapture 를 막은 상태로 import (접근하면 바로 예외)
  - 운영본 로그 (~/project/vlm/log) 는 읽기만. vlm_final_work 의 FK · IK · 호모그래피 · 충돌 검사 함수를 재사용 (로그 기록 끔)
  - 데이터 출처를 항목마다 표시: log (실제 로그) / recomputed (개선본 코드로 다시 계산, 당시 실제 궤적 아님) /
    example (가상 예시) / test (단위 시험 기록) / unknown (기록 없음 = 미확인)

  python3 twin_export.py                 # 최근 60 회 -> build/mission_control.html
  python3 twin_export.py --runs 20 --no-paths   # 경로 재계산 없이 (수 초)
"""
from __future__ import print_function

import argparse
import io
import json
import math
import os
import re
import sys
import time
import types

HERE = os.path.dirname(os.path.abspath(__file__))
FINAL = os.path.expanduser(os.environ.get("TWIN_FINAL", "~/project/vlm_final_work"))
OPLOG = os.path.expanduser(os.environ.get("TWIN_LOGDIR", "~/project/vlm/log"))
TEMPLATE = os.path.join(HERE, "mission_control.template.html")


# ---------------------------------------------------------------- 하드웨어 차단 (import 전에)
class HardwareBlocked(RuntimeError):
    pass


def _blocked(*a, **k):
    raise HardwareBlocked(u"twin: 하드웨어 접근 금지 (카메라 · 모터)")


def install_hw_guard():
    stub = types.ModuleType("Arm_Lib")
    stub.Arm_Device = _blocked
    sys.modules["Arm_Lib"] = stub
    try:
        import cv2
        cv2.VideoCapture = _blocked
    except ImportError:
        pass


install_hw_guard()
_cwd = os.getcwd()
sys.path.insert(0, FINAL)
os.chdir(FINAL)                               # H.npy · grasp_params.json 등 상대 경로
import numpy as np  # noqa: E402
import dofbot_kin as K  # noqa: E402
import homography_move as HM  # noqa: E402
import view_planner as V  # noqa: E402
import collision_guard as CG  # noqa: E402
import robot_executor as RE  # noqa: E402
import validator as VAL  # noqa: E402
os.chdir(_cwd)
CG.LOG = os.devnull                           # 충돌 계획 로그에 쓰지 않음

ARM = types.SimpleNamespace(LOOK=[90.0, 120.0, 0.0, 0.0, 90.0], WORKSPACE=dict(x=(0, 300), y=(-260, 260), z=(5, 300)),
                            MARGIN=3.0, GRIP_OPEN=30, GRIP_CLOSE=135)
_A = types.SimpleNamespace(**{"cli_" + k: None for k in HM.PARAM_KEYS})
os.chdir(FINAL)
_A.store, _ = HM.load_params(HM.PARAMS_FILE)
os.chdir(_cwd)
BOX = {"left": [float(v) for v in HM.BOX_LEFT], "right": [float(v) for v in HM.BOX_RIGHT]}
FK_KEYS = ("shoulder", "elbow", "wrist", "tcp", "cam")


def r1(v):
    return [round(float(x), 1) for x in v]


def fk(s):
    c = V.chain(K.servo_to_q(s))
    return [r1(c[k]) for k in FK_KEYS]


def frames_of(start, prims, max_sub=5):
    """서보 순서 -> 화면용 FK 프레임 [{s, p (FK 점), seg, ev}] (관절 공간 직선 보간, 실제 서보 내부 궤적은 미검증)"""
    cur = [float(v) for v in start]
    out = [dict(s=r1(cur), p=fk(cur), seg=0, ev=None)]
    seg = 0
    for kind, v in prims:
        if kind == "move":
            v = [float(x) for x in v]
            d = max(abs(a - b) for a, b in zip(cur, v))
            n = max(1, min(max_sub, int(math.ceil(d / 12.0))))
            for i in range(1, n + 1):
                t = float(i) / n
                s = [a + t * (b - a) for a, b in zip(cur, v)]
                out.append(dict(s=r1(s), p=fk(s), seg=seg, ev=None))
            seg += 1
            cur = v
        else:
            out[-1] = dict(out[-1], ev=u"그리퍼 %.0f" % float(v))
    return out


def size_row(label):
    p = HM.params_for(label, _A)
    r, h, why = CG.obj_size(label, p)
    return p, r, h, why


def to_row(o):
    p, _r, _h, _w = size_row(o["name"])
    return (None, o["name"], p, float(o["x"]), float(o["y"]), {})


SEG_RE = re.compile(u"(\\d+)->(\\d+) 구간(?: (\\d+)%)?")
XY_RE = re.compile(u"\\((-?\\d+), (-?\\d+), 높이")


def plan_step(objs, step):
    """한 단계 (물체 → 박스) 의 경로 후보 · 충돌 판정을 개선본 코드로 재계산. 실행기와 같은 '단계별 선택' 규칙"""
    t0 = time.time()
    by_id = {o["id"]: o for o in objs}
    o = by_id.get(step.get("object_id"))
    if o is None:
        return dict(status="unknown", why=u"계획의 물체 id %s 가 장면에 없음" % step.get("object_id"))
    rows = [to_row(x) for x in objs]
    target = rows[objs.index(o)]
    action = step.get("action", "place")
    place = BOX.get(step.get("box")) if action == "place" else None
    k, err = RE.plan_motion(ARM, target, rows, place)
    if k is None:
        return dict(status="ik_fail", why=err)
    obs = CG.obstacles(rows, target)
    r_t, h_t, _ = CG.obj_size(target[1], target[2])
    held = dict(r=r_t, h=h_t, tz=k["tz"])
    start = ARM.LOOK
    need = CG.ARM_R + CG.COORD_ERR_MM
    cands, best = [], None
    for name, k2, nwp in sorted(CG.candidates(ARM, k, CG._tcp(ARM.LOOK)), key=lambda c: c[2]):
        c = dict(name=name, tier=nwp)
        if best is not None and nwp > best["tier"]:
            c.update(ok=None, why=u"실행기 미평가 (앞 단계에 안전 후보 있음)")
            cands.append(c)
            continue
        sim = RE.ArmProxy(ARM, False, start=start)
        ok = RE.seq_pick(sim, k2) and (place is None or RE.seq_place(sim, k2))
        if not ok:
            c.update(ok=False, stage="IK", why=u"IK · 작업 영역 거부")
            cands.append(c)
            continue
        ok, why = RE.check_prims(start, sim.prims, len(k2.get("via_pick") or []))
        if not ok:
            c.update(ok=False, stage=u"기존 점검", why=why, frames=frames_of(start, sim.prims))
            cands.append(c)
            continue
        ok, why, margin = CG.check_collision(start, sim.prims, obs, held)
        cost = CG.joint_cost(start, sim.prims) + CG.WAYPOINT_COST * nwp
        c.update(ok=bool(ok), stage=u"충돌 검사", why=why, cost=round(cost, 1),
                 margin=None if margin is None else round(margin, 1), frames=frames_of(start, sim.prims))
        if not ok:
            m = SEG_RE.search(why or u"")
            if m:
                c["hit_seg"] = int(m.group(1))
                c["hit_pct"] = int(m.group(3)) if m.group(3) else None
            m = XY_RE.search(why or u"")
            if m:
                c["hit_xy"] = [int(m.group(1)), int(m.group(2))]
        cands.append(c)
        if ok and (best is None or cost < best["cost"]):
            best = c
    for c in cands:
        if c.get("frames") and c is not best and c.get("name") != u"기존 경로":
            c["tcp"] = [f["p"][3] for f in c["frames"]]     # 나머지 후보는 끝점 궤적만 (용량)
            c["evs"] = [i for i, f in enumerate(c["frames"]) if f["ev"]]
            del c["frames"]
    return dict(status="ok" if best else "blocked", chosen=best["name"] if best else None,
                target=o["id"], label=o["name"], target_xy=[round(o["x"], 1), round(o["y"], 1)], place=place,
                action=action, held=dict(r=round(r_t, 1), h=round(h_t, 1)), zt=round(k["zt"], 1),
                obstacles=[dict(label=b["label"], x=round(b["x"], 1), y=round(b["y"], 1), r=round(b["r"], 1),
                                h=round(b["h"], 1), src=b.get("src")) for b in obs],
                need_mm=need, held_need_mm=CG.HELD_GAP_MM + CG.COORD_ERR_MM, candidates=cands,
                plan_s=round(time.time() - t0, 2), text=k.get("text"))


# ---------------------------------------------------------------- 로그 읽기
def read_jsonl(path):
    out = []
    if not os.path.exists(path):
        return out
    with io.open(path, encoding="utf-8") as f:
        for i, l in enumerate(f):
            l = l.strip()
            if not l:
                continue
            try:
                out.append(json.loads(l))
            except ValueError:
                pass
    return out


def match_mv(objs, mvs):
    """같은 장면의 다중 관측 기록 찾기 (좌표가 3 mm 안에서 일치하는 물체 비율)"""
    best, bs = None, 0.0
    for m in mvs:
        mo = m.get("objects") or []
        if not mo or not objs:
            continue
        hit = sum(1 for o in objs if any(abs(o["x"] - p["x"]) <= 3 and abs(o["y"] - p["y"]) <= 3 for p in mo))
        sc = float(hit) / max(len(objs), len(mo))
        if sc > bs:
            best, bs = m, sc
    return (best, bs) if bs >= 0.6 else (None, bs)


FAIL_RULES = [(u"찾지 못", u"재검출 실패 (인식)"), (u"빈손", u"파지 실패"), (u"못 잡", u"파지 실패"), (u"놓쳤", u"파지 실패"),
              (u"IK", u"도달 불가 (IK)"), (u"경로", u"경로 차단"), (u"충돌", u"경로 차단"), (u"정지", u"사용자 정지"),
              (u"보류", u"클래스 보류"), (u"시간", u"시간 초과"), (u"카메라", u"센서 오류"), (u"모터", u"모터 명령 실패"),
              (u"작업 영역", u"작업 영역 밖")]


def fail_kind(text):
    for k, v in FAIL_RULES:
        if k in (text or u""):
            return v
    return u"기타"


def events_of(run, mv, paths):
    """Mission Blackbox 타임라인. t = 시작 기준 초 (기록된 값만), 없으면 None (순서만)"""
    ev = []
    if mv:
        t = 0.0
        for v in mv.get("views") or []:
            ev.append(dict(kind="observe", t=round(t, 2), dur=v.get("t_total"), src="log",
                           title=u"관측 %s" % v.get("name"), text=u"%s장, 이동 %.1f s, 합 %.1f s" % (
                               v.get("n"), v.get("t_move") or 0, v.get("t_total") or 0), view=v.get("name")))
            t += float(v.get("t_total") or 0)
        ev.append(dict(kind="observe", t=round(t, 2), src="log", title=u"다중 관측 통합",
                       text=u"물체 %d개, 관측 면적 %s %%" % (len(mv.get("objects") or []), mv.get("coverage", {}).get("observed_pct"))))
        t_obs = t
    else:
        ev.append(dict(kind="observe", t=None, src="log" if run.get("scene_source") else "unknown", title=u"장면 관측",
                       text=run.get("scene_source") or u"관측 방식 미기록"))
        t_obs = None
    lat = run.get("latency_s")
    plan = run.get("plan") or {}
    ev.append(dict(kind="plan", t=t_obs, dur=lat, src="log", title=u"계획 (%s)" % (run.get("model") or u"모델 미기록"),
                   text=u"%s — %s (%.2f s)" % (plan.get("status"), plan.get("message") or u"", lat or 0) if lat is not None
                   else u"%s — %s" % (plan.get("status"), plan.get("message") or u"")))
    errs = run.get("errors") or []
    ev.append(dict(kind="validate", t=None, src="log", ok=not errs, title=u"검증 (당시)",
                   text=u"통과" if not errs else u"; ".join(errs)))
    rv = run.get("_revalidate")
    if rv is not None:
        ev.append(dict(kind="validate", t=None, src="recomputed", ok=not rv, title=u"검증 (개선 검증기로 재검사)",
                       text=u"통과" if not rv else u"; ".join(rv)))
    ex = run.get("exec") if isinstance(run.get("exec"), dict) else None
    tasks = (ex or {}).get("tasks") or []
    steps = plan.get("steps") or []
    for i, st in enumerate(steps):
        p = paths[i] if paths and i < len(paths) else None
        if p:
            ev.append(dict(kind="path", t=None, src="recomputed", step=i, ok=p.get("status") == "ok",
                           title=u"경로 계획 %d (재계산)" % (i + 1),
                           text=(u"'%s' 선택, 후보 %d개" % (p["chosen"], len(p["candidates"])) if p.get("status") == "ok"
                                 else u"차단: " + (p.get("why") or u"; ".join(
                                     u"%s - %s" % (c["name"], c.get("why")) for c in p.get("candidates", []) if c.get("ok") is False)[:300]))))
        tk = tasks[i] if i < len(tasks) else None
        if tk:
            state = tk.get("state") or u""
            bad = state in (u"실패", u"중단", u"차단", u"정지")
            if (tk.get("attempt") or 1) > 1:
                ev.append(dict(kind="recover", t=None, src="log", step=i, title=u"재시도 %d회차" % tk["attempt"],
                               text=u"이전 시도 실패 후 다시 집기"))
            ev.append(dict(kind="exec", t=None, src="log", step=i, ok=not bad, state=state,
                           title=u"실행 %d: %s → %s [%s]" % (i + 1, tk.get("target"), tk.get("box"), state),
                           text=u" | ".join(x for x in (tk.get("detail"), tk.get("hold")) if x),
                           fail=fail_kind(tk.get("detail")) if bad else None,
                           plan_xy=tk.get("plan_xy"), xy=tk.get("xy")))
        elif ex is None:
            ev.append(dict(kind="exec", t=None, src="unknown", step=i, ok=None,
                           title=u"실행 %d: 단계별 기록 없음" % (i + 1), text=u"이 로그 형식에는 물체별 실행 상태가 없음 (미확인)"))
    if ex:
        res = ex.get("result")
        ev.append(dict(kind="result", t=None, src="log", ok=res == "ok", title=u"결과: %s (%s)" % (res, ex.get("level")),
                       text=ex.get("reason") or ex.get("phase") or u"", fail=fail_kind(ex.get("reason")) if res != "ok" else None))
    elif run.get("results"):
        rs = run["results"]
        ok = all(r == "ok" for r in rs)
        ev.append(dict(kind="result", t=None, src="log", ok=ok if rs != ["dry"] else None, title=u"결과: %s" % u", ".join(rs),
                       text=u"실제 구동" if run.get("go") else u"Dry-run (구동 안 함)"))
    else:
        ev.append(dict(kind="result", t=None, src="unknown", ok=None, title=u"결과 미기록",
                       text=u"계획만 기록된 실행 (구동 여부 %s)" % (u"구동" if run.get("go") else u"Dry-run")))
    return ev


def build_run(run, mvs, do_paths, max_steps):
    objs = [dict(id=o["id"], name=o["name"], x=float(o["x"]), y=float(o["y"]), conf=o.get("conf"),
                 seen_in=o.get("seen_in"), edge_cut=o.get("edge_cut"), graspable=o.get("graspable"),
                 block=o.get("block"), votes=o.get("votes"), h=o.get("h"), quality=o.get("quality"),
                 defect_kind=o.get("defect_kind")) for o in run.get("objects") or []]
    for o in objs:
        _p, r, h, why = size_row(o["name"])
        o["r"], o["hh"], o["size_src"] = round(r, 1), round(h, 1), why
    mv, score = match_mv(objs, mvs)
    plan = run.get("plan") or {}
    try:
        run["_revalidate"] = VAL.validate(plan, [dict(o, name=o["name"]) for o in run.get("objects") or []],
                                          ["left", "right"], run.get("command")) if plan else None
    except Exception as e:                                      # 형식이 달라 재검사 불가 -> 미확인
        run["_revalidate"] = [u"재검사 불가 (%s)" % type(e).__name__]
    paths = []
    if do_paths and plan.get("status") == "ok":
        for st in (plan.get("steps") or [])[:max_steps]:
            try:
                paths.append(plan_step(objs, st))
            except Exception as e:
                paths.append(dict(status="error", why=u"%s: %s" % (type(e).__name__, e)))
    ex = run.get("exec") if isinstance(run.get("exec"), dict) else None
    level = (ex or {}).get("level") or (u"L5" if any(o.get("quality") for o in objs) else None)
    return dict(id=u"%.3f" % run["t"], t=run["t"], when=time.strftime("%m-%d %H:%M:%S", time.localtime(run["t"])),
                src=run.get("src") or u"run_command", command=run.get("command"), mode=run.get("mode") or (u"go" if run.get("go") else u"dry"),
                go=bool(run.get("go")), level=level, model=run.get("model"), latency_s=run.get("latency_s"),
                scene_source=run.get("scene_source"), objects=objs, plan=plan, errors=run.get("errors") or [],
                revalidate=run.get("_revalidate"), exec=ex, results=run.get("results"),
                mv=None if mv is None else dict(match=round(score, 2), seq=mv.get("seq"), views=mv.get("views"),
                                                 t_total=mv.get("t_total"), polys=(mv.get("coverage") or {}).get("polys"),
                                                 observed_pct=(mv.get("coverage") or {}).get("observed_pct"),
                                                 objects=[dict(id=p.get("id"), name=p.get("name"), x=p.get("x"), y=p.get("y"),
                                                               block=p.get("block"), n_views=p.get("n_views"), edge=p.get("edge"),
                                                               ambiguous=p.get("ambiguous"), classes=p.get("classes"))
                                                          for p in mv.get("objects") or []]),
                paths=paths, events=events_of(run, mv, paths), example=False)


EXAMPLES = [   # 가상 예시 (실제 로그 아님). 배치는 '기존 경로 위험 -> 대체 경로' / '모든 후보 차단' 이 나오도록 계산으로 고름
    (u"example-1", u"큐브는 왼쪽, 탁구공은 오른쪽 박스에 넣어 (예시: 대체 경로)",
     [("cube", 215.0, 0.0, 0.93), ("Vita 500", 180.0, 70.0, 0.90), ("table tennis ball", 255.0, -70.0, 0.86)],
     [dict(object_id=0, box="left", action="place"), dict(object_id=2, box="right", action="place")]),
    (u"example-2", u"큐브를 왼쪽 박스에 넣어 (예시: 경로 차단)",
     [("cube", 215.0, 0.0, 0.93), ("paper cup", 190.0, 55.0, 0.91), ("table tennis ball", 255.0, -70.0, 0.86)],
     [dict(object_id=0, box="left", action="place")]),
]


def example_runs(do_paths):
    out = []
    for eid, cmd, objs, steps in EXAMPLES:
        objs = [dict(id=i, name=n, x=x, y=y, conf=c, seen_in=["LOOK"]) for i, (n, x, y, c) in enumerate(objs)]
        plan = dict(status="ok", steps=steps, message=u"예시 계획 (가짜 JSON)")
        run = dict(t=time.time(), src=u"예시", command=cmd, objects=objs, plan=plan, errors=[], latency_s=None, go=False,
                   mode="dry", model=u"예시 (가짜 JSON)", scene_source=u"예시 장면 (가상)")
        r = build_run(run, [], do_paths, 2)
        r.update(example=True, id=eid, when=u"예시")
        for e in r["events"]:
            if e["src"] in ("log", "unknown"):
                e["src"] = "example"
        out.append(r)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=60, help="최근 몇 회 (vlm_runs.jsonl)")
    ap.add_argument("--no-paths", action="store_true", help="경로 재계산 생략 (빠름)")
    ap.add_argument("--max-steps", type=int, default=3)
    ap.add_argument("--log", default=os.path.join(OPLOG, "vlm_runs.jsonl"))
    ap.add_argument("--mv", default=os.path.join(OPLOG, "multi_view.jsonl"))
    ap.add_argument("--out", default=os.path.join(HERE, "build", "mission_control.html"))
    ap.add_argument("--json", default=None, help="데이터 JSON 도 따로 저장")
    a = ap.parse_args()
    t0 = time.time()
    runs = sorted(read_jsonl(a.log), key=lambda d: d.get("t", 0))[-a.runs:]
    mvs = read_jsonl(a.mv)
    out = []
    for i, run in enumerate(runs):
        out.append(build_run(run, mvs, not a.no_paths, a.max_steps))
        if (i + 1) % 10 == 0:
            print(u"  %d/%d (%.0f s)" % (i + 1, len(runs), time.time() - t0))
            sys.stdout.flush()
    exs = example_runs(not a.no_paths)
    tests = read_jsonl(os.path.join(FINAL, "log", "collision_plan.jsonl"))[-30:]
    sim = None
    sp = os.path.join(FINAL, "log", "sim_scenes.json")
    if os.path.exists(sp):
        with io.open(sp, encoding="utf-8") as f:
            sim = json.load(f)
    data = dict(
        generated=time.strftime("%Y-%m-%d %H:%M:%S"), export_s=None,
        sources=dict(runs=a.log, multi_view=a.mv, final=FINAL),
        config=dict(ARM_R=CG.ARM_R, COORD_ERR_MM=CG.COORD_ERR_MM, HELD_GAP_MM=CG.HELD_GAP_MM, cfg_used=getattr(CG, "CFG_USED", None),
                    box_wall=CG.BOX_WALL, base_r=V.BASE_R, look=ARM.LOOK, look_fk=fk(ARM.LOOK), boxes=BOX,
                    workspace=ARM.WORKSPACE, job_limit_s=getattr(RE, "JOB_TIME_LIMIT", None)),
        runs=out, examples=exs,
        tests=[dict(t=r.get("t"), tag=r.get("tag"), target=r.get("target"), target_xy=r.get("target_xy"), chosen=r.get("chosen"),
                    plan_s=r.get("plan_s"), candidates=[dict(name=c.get("name"), ok=c.get("ok"), why=c.get("why"))
                                                        for c in r.get("candidates") or []]) for r in tests],
        sim=None if sim is None else dict(seed=sim.get("seed"), n=sim.get("n"), assumptions=sim.get("assumptions"),
                                          aggregate=sim.get("aggregate"), per_kind=sim.get("per_kind")))
    data["export_s"] = round(time.time() - t0, 1)
    js = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace(u"</", u"<\\/")
    with io.open(TEMPLATE, encoding="utf-8") as f:
        html = f.read()
    assert u"/*__TWIN_DATA__*/null" in html
    html = html.replace(u"/*__TWIN_DATA__*/null", js)
    d = os.path.dirname(os.path.abspath(a.out))
    if not os.path.isdir(d):
        os.makedirs(d)
    with io.open(a.out, "w", encoding="utf-8") as f:
        f.write(html)
    if a.json:
        with io.open(a.json, "w", encoding="utf-8") as f:
            f.write(js)
    n_paths = sum(len(r["paths"]) for r in out)
    print(u"완료: 실행 %d 회, 경로 재계산 %d 단계, %.1f s -> %s (%.0f KB)" % (
        len(out), n_paths, data["export_s"], a.out, os.path.getsize(a.out) / 1024.0))


if __name__ == "__main__":
    main()
