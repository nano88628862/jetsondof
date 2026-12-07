# 실제 구동 로그 (vlm_runs.jsonl) 의 단계를 충돌 설정별로 재계산: 실제 완료 단계를 몇 개 막는지 (과잉 차단 실측 근거)
# python3 tools/real_guard_check.py   (CPU 약 5 분, 모터 · 카메라 없음)
import sys, json, os, collections as C
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.argv = ["x"]
import twin_export as T
CG = T.CG
runs = T.read_jsonl(os.path.join(T.OPLOG, "vlm_runs.jsonl"))
items = []
for r in runs:
    ex = r.get("exec") if isinstance(r.get("exec"), dict) else None
    if not ex or not r.get("go"): continue
    objs = [dict(id=o["id"], name=o["name"], x=float(o["x"]), y=float(o["y"])) for o in r.get("objects") or []]
    for i, st in enumerate((r.get("plan") or {}).get("steps") or []):
        t = (ex.get("tasks") or [])[i] if i < len(ex.get("tasks") or []) else None
        if t: items.append((t["state"], objs, st))
res = C.Counter()
for name, ar, er, hg in (("33 (기본 25+8, 쥔 10)", 25, 8, 10), ("25 (20+5, 쥔 10)", 20, 5, 10), ("15 (12+3, 쥔 5)", 12, 3, 5), ("8 (5+3, 쥔 끔)", 5, 3, -1000), ("0 (0+0, 쥔 끔)", 0, 0, -1000)):
    CG.ARM_R, CG.COORD_ERR_MM, CG.HELD_GAP_MM = ar, er, hg
    for state, objs, st in items:
        p = T.plan_step(objs, st)
        k = "완료" if state == "완료" else "실패/중단"
        res[(name, k, p["status"])] += 1
for k in sorted(res): print(k, res[k])
