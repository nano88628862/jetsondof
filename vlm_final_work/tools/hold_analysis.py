# -*- coding: utf-8 -*-
"""class_replay.jsonl 분석: 객체 수 변화 (중복 조각 흡수 / 별개 물체), 보류 사유, LOOK 보류의 자동 재확인 가능 여부"""
import io, json, collections as C
st = C.Counter(); reasons = C.Counter(); ex = []
for l in io.open("log/class_replay.jsonl", encoding="utf-8"):
    d = json.loads(l)
    st["old_objects"] += d["n_old"]; st["new_objects"] += d["n_new"]
    for o in d["fuse"]:
        st["dup_fragments_absorbed"] += len(o.get("dup_fragments") or [])
        st["distinct_kept"] += bool(o.get("distinct_note"))
        if o.get("hold"):
            st["fuse_hold"] += 1
            for r in o["hold_reason"]:
                reasons[r.split(":")[0].split("(")[0].strip()] += 1
    conf_other = [o for o in d["fuse"] if o["status"] == "confirmed" and not o.get("hold")]
    for r in d["look"]:
        if r["status"] == "confirmed":
            continue
        st["look_hold"] += 1
        near = [o for o in conf_other if abs(o["x"] - r["x"]) + abs(o["y"] - r["y"]) <= 40]
        if near:
            o = near[0]
            k = "look_hold_resolved_other_view" if o.get("rep_view") != "LOOK" else "look_hold_resolved_look_rounds"
            st[k] += 1
            if len(ex) < 8:
                ex.append((d["line"], r["new"], r["status"], "->", o["new"], o.get("rep_view"), o["reason"]))
        else:
            st["look_hold_unresolved"] += 1
print(json.dumps(st, ensure_ascii=False))
print("통합 보류 사유:", dict(reasons))
for e in ex: print("  ", e)
