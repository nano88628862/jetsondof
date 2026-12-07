# 과잉 차단 진단: guard_25 가 막았지만 너그러운 정답 (반폭 12, 쥔 간격 5) 에선 안전 경로가 있던 장면의 차단 사유 · 통과 가능한 최대 여유
import sys, os, random, collections as C, json
sys.path.insert(0, os.path.expanduser("~/project/vlm_final_work/tools"))
sys.argv = ["x"]
import sim_scenes as S
CG, RE = S.CG, S.RE
N = int(os.environ.get("N", "50"))
rng = random.Random(20261207)
kinds = ["single", "multi", "tall_mix", "dense", "edge", "noise", "defect_mix", "moved", "occlude", "nopath"]
def chk(start, prims, obs, held, arm_r, err, gap):
    old = CG.ARM_R, CG.COORD_ERR_MM, CG.HELD_GAP_MM
    CG.ARM_R, CG.COORD_ERR_MM, CG.HELD_GAP_MM = arm_r, err, gap
    try:
        return CG.check_collision(start, prims, obs, held)
    finally:
        CG.ARM_R, CG.COORD_ERR_MM, CG.HELD_GAP_MM = old
reasons = C.Counter(); passes = C.Counter(); rows = []
for si in range(N):
    kind = kinds[si % 10]
    objs, _ = S.gen_scene(rng, kind)
    dets = S.detect(rng, objs, kind)
    target = dets[0]
    box = S.BOX["left" if rng.random() < 0.5 else "right"]
    k, err = RE.plan_motion(S.ARM, target, dets, box)
    if k is None:
        continue
    start = S.ARM.LOOK
    true_obs = CG.obstacles([S.row(l, x, y) for l, x, y in objs], S.row(*objs[0]))
    r_t, h_t, _ = CG.obj_size(target[1], target[2])
    held = dict(r=r_t, h=h_t, tz=k["tz"])
    judged = CG.obstacles(dets, target)
    cands = []
    for name, k2, nwp in CG.candidates(S.ARM, k, CG._tcp(S.ARM.LOOK)):
        sim = RE.ArmProxy(S.ARM, False, start=start)
        if not (RE.seq_pick(sim, k2) and RE.seq_place(sim, k2)):
            continue
        if not RE.check_prims(start, sim.prims, len(k2.get("via_pick") or []))[0]:
            continue
        cands.append((name, list(sim.prims)))
    if not cands:
        continue
    truth = [chk(start, p, true_obs, held, 12.0, 0.0, 5.0)[0] for _n, p in cands]
    g25 = [chk(start, p, judged, held, 20.0, 5.0, 10.0) for _n, p in cands]
    if any(ok for ok, _w, _m in g25) or not any(truth):
        continue
    why = g25[0][1]
    part = u"쥔 물체" if u"쥔 물체" in why else (u"박스 벽" if u"벽" in why else u"팔/그리퍼")
    seg = why.split(u" 구간")[0]
    reasons[(kind, part)] += 1
    # 통과하는 최대 총 여유 (팔: ARM_R+ERR, 쥔: HELD_GAP+ERR)
    best = None
    for need in (30, 28, 26, 24, 22, 20, 18, 16, 14, 12):
        for gap in (10.0, 5.0, 0.0):
            if any(chk(start, p, judged, held, need, 0.0, gap)[0] for _n, p in cands):
                best = (need, gap); break
        if best: break
    passes[best] += 1
    rows.append(dict(si=si, kind=kind, why=why, best=best))
print(json.dumps(rows, ensure_ascii=False, indent=0)[:3500])
print("사유:", dict(reasons))
print("통과 가능한 (팔 여유 합, 쥔 간격) :", dict(passes))
