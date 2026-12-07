# -*- coding: utf-8 -*-
"""충돌 회피 비구동 검증 (모터 · 카메라 없음, 가상 좌표).  cd 작업본 && python3 tests/test_collision.py"""
import os, sys, types
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, HERE); os.chdir(HERE)
import homography_move as HM, robot_executor as RE, collision_guard as CG
arm = types.SimpleNamespace(LOOK=[90.0, 120.0, 0.0, 0.0, 90.0], WORKSPACE=dict(x=(0, 300), y=(-260, 260), z=(5, 300)),
                            MARGIN=3.0, GRIP_OPEN=30, GRIP_CLOSE=135)
a = types.SimpleNamespace(**{"cli_" + k: None for k in HM.PARAM_KEYS}); a.store, _ = HM.load_params("grasp_params.json")
BOX = {"left": tuple(HM.BOX_LEFT), "right": tuple(HM.BOX_RIGHT)}
def row(label, x, y): return (None, label, HM.params_for(label, a), float(x), float(y), {})
def run(name, target, others, box, expect=None):
    rows = [target] + others
    place = BOX[box] if box else None
    k, err = RE.plan_motion(arm, target, rows, place)
    if k is None:
        print("%-28s 계획 불가: %s" % (name, err)); return
    start = arm.LOOK
    def simulate(k2):
        sim = RE.ArmProxy(arm, False, start=start)
        ok = RE.seq_pick(sim, k2) and (RE.seq_place(sim, k2) if place else (RE.go_look(sim, k2) or True))
        return sim.prims if ok else None
    obs = CG.obstacles(rows, target)
    r_t, h_t, _ = CG.obj_size(target[1], target[2])
    held = dict(r=r_t, h=h_t, tz=k["tz"])
    base = simulate(k); ok0, why0 = RE.check_prims(start, base)
    c0, why_c0, _m = CG.check_collision(start, base, obs, held)
    try:
        k2, prims, rec = CG.choose(arm, k, start, obs, simulate, RE.check_prims, held, tag=name)
        res = "선택: %s" % rec["chosen"]
    except CG.CollisionBlocked as e:
        res, rec = "차단 (실행 안 함)", e.rec
    print("%-28s 기존 점검 %s | 기존 경로 충돌검사 %s | %s" % (name, "통과" if ok0 else "실패", "안전" if c0 else "충돌", res))
    if not c0: print("    기존 경로 문제: %s" % why_c0)
    if rec:
        for c in rec["candidates"]: print("    - %-22s %s %s" % (c["name"], "OK " if c.get("ok") else "NO ", (c.get("why") or "")[:110] + ("" if c.get("cost") is None else " cost %s margin %s" % (c["cost"], c.get("margin")))))
    if expect is not None:
        got = "blocked" if (rec is None or rec["chosen"] is None) else ("orig" if rec["chosen"] == u"기존 경로" else "detour")
        print("    기대 %s -> %s %s" % (expect, got, "PASS" if (got == expect or (expect == "safe" and got != "blocked")) else "FAIL"))
print("SIZE 표:", sorted(CG.SIZE))
run("1 단일 큐브", row("cube", 200, 0), [], "left", "orig")
run("2 높은 병 옆", row("cube", 200, 0), [row("Vita 500", 200, 70)], "left", "safe")
run("3 좌우 양쪽 큐브(좁음)", row("cube", 200, 0), [row("cube", 200, 38), row("cube", 200, -38)], "left", "blocked")
run("4 좌우 양쪽 넉넉", row("cube", 200, 0), [row("cube", 200, 75), row("cube", 200, -75)], "left", "safe")
run("5 LOOK 끝 아래 낮은 물체", row("cube", 230, 60), [row("eraser", 140, 0)], "left", "safe")
run("6 비타 들고 이동(컵 경로)", row("Vita 500", 200, -40), [row("paper cup", 150, -110), row("table tennis ball", 220, 60)], "right", "safe")
run("7 밀집 배치", row("table tennis ball", 210, 0), [row("cube", 170, 40), row("cube", 250, 40), row("battery", 170, -45), row("eraser", 250, -45), row("paper cup", 210, 90)], "left", "blocked")   # 지우개 외접원(45 mm 폭, 방향 미확인)과 그리퍼 축 33 mm < 필요 33
run("8 불량 종류 불명 장애물", row("cube", 200, 0), [row("defective item", 200, 60)], "left", "blocked")   # 종류 불명 -> 가장 큰 후보(비타 128 mm)로 보수적
run("9 들고 정지(hold)", row("cube", 200, 0), [row("paper cup", 170, 50)], None, "blocked")   # LOOK 그리퍼 끝(126,0,55) 바로 옆 컵 70 mm: 출발 구간에서 31 mm
run("10 경로 위 높은 병들", row("cube", 230, 20), [row("Vita 500", 150, 90), row("Vita 500", 120, 140)], "left", "safe")
