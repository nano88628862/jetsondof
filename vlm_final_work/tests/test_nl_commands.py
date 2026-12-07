# -*- coding: utf-8 -*-
"""L3 · L4 자연어 명령 오프라인 검증 (가짜 JSON 계획, LLM · 외부 API 호출 없음)

명령마다 '올바른 계획' 1 개 + '틀린 계획' 여러 개 (순서 뒤바꿈 · 수량 틀림 · 제외 종류 포함 · 다른 종류 · 없는 id · 같은 물체 두 번 ·
없는 박스 · hold 가 마지막 아님 · 파지 불가 물체 · 위험 명령 실행) 를 만들어 검증기에 넣는다.
  - 올바른 계획을 거부 = 과잉 거부 (실행 기회 손실)
  - 틀린 계획을 통과 = 놓침 (잘못 실행)
기존 검증기 (tests/_validator_orig.py = git 기준선) 와 보강 검증기 (validator.py) 를 같은 입력으로 비교.
실제 LLM 의 계획 정확도는 이 시험과 별개 (실제 API 평가는 사용자 승인 후)

  python3 tests/test_nl_commands.py          # 요약 + log/nl_commands.json
"""
import io
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(HERE)
import validator as NEW  # noqa: E402
import _validator_orig as OLD  # noqa: E402

KO = {"Vita 500": u"비타500", "battery": u"건전지", "cube": u"큐브", "eraser": u"지우개", "paper cup": u"종이컵",
      "table tennis ball": u"탁구공", "defective item": u"불량품"}
NORMAL = ["Vita 500", "battery", "cube", "eraser", "paper cup", "table tennis ball"]
BOXES = ("left", "right")
BOX_KO = {"left": u"왼쪽 박스", "right": u"오른쪽 박스"}
VERBS = [u"에 넣어", u"에 옮겨", u"에 담아 줘", u"로 옮겨 줘"]
rng = random.Random(20261207)


def scene(counts, blocked=()):
    objs, i = [], 0
    for k, n in counts.items():
        for _ in range(n):
            objs.append(dict(id=i, name=k + (":ball" if k == "defective item" else ""), x=150 + 20 * i, y=0,
                             graspable=(i not in blocked)))
            i += 1
    return objs


def ids_of(objs, k):
    return [o["id"] for o in objs if o["name"].split(":")[0] == k and o.get("graspable", True)]


def plan(steps, status="ok"):
    return dict(status=status, steps=[dict(action=a, object_id=i, box=b) for a, i, b in steps], message="")


CASES = []        # (유형, 명령, 장면, 기대 status, 올바른 계획 steps, 메타)


def add(kind, cmd, objs, expect, steps=None, **meta):
    CASES.append(dict(kind=kind, cmd=cmd, objs=objs, expect=expect, steps=steps or [], meta=meta))


# 1. 단일 이동 (6 종류 x 2 박스 x 2 동사 = 24)
for k in NORMAL:
    for b in BOXES:
        for v in rng.sample(VERBS, 2):
            objs = scene({k: 1, "eraser" if k != "eraser" else "cube": 1})
            add(u"단일 이동", u"%s을 %s%s" % (KO[k], BOX_KO[b], v), objs, "ok", [("place", ids_of(objs, k)[0], b)])
# 2. 들어 올리고 정지 (6)
for k in NORMAL:
    objs = scene({k: 1, "battery" if k != "battery" else "cube": 1})
    add(u"들고 정지", u"%s을 들어 올리고 멈춰" % KO[k], objs, "ok", [("hold", ids_of(objs, k)[0], "none")])
# 3. 같은 종류 여러 개 (6) + 수량 지정 (6)
for k in NORMAL:
    objs = scene({k: 3, "eraser" if k != "eraser" else "cube": 1})
    ids = ids_of(objs, k)
    b = rng.choice(BOXES)
    add(u"같은 종류 여러 개", u"%s 두 개를 %s에 넣어" % (KO[k], BOX_KO[b]), objs, "ok", [("place", i, b) for i in ids[:2]], qty={k: 2})
    add(u"수량 지정", u"%s 1개만 %s에 옮겨" % (KO[k], BOX_KO[b]), objs, "ok", [("place", ids[0], b)], qty={k: 1})
# 4. 서로 다른 3 종류 (10)
for _ in range(10):
    ks = rng.sample(NORMAL, 3)
    objs = scene(dict((k, 1) for k in ks))
    b = rng.choice(BOXES)
    add(u"3 종류", u"%s, %s, %s를 %s에 넣어" % (KO[ks[0]], KO[ks[1]], KO[ks[2]], BOX_KO[b]), objs, "ok",
        [("place", ids_of(objs, k)[0], b) for k in ks])
# 5. 순서 지정 (12)
for _ in range(12):
    ks = rng.sample(NORMAL, 3)
    objs = scene(dict((k, 1) for k in ks))
    bs = [rng.choice(BOXES) for _ in ks]
    cmd = u"먼저 %s를 %s에, 다음 %s를 %s에, 마지막으로 %s를 %s에 넣어" % (
        KO[ks[0]], BOX_KO[bs[0]], KO[ks[1]], BOX_KO[bs[1]], KO[ks[2]], BOX_KO[bs[2]])
    add(u"순서 지정", cmd, objs, "ok", [("place", ids_of(objs, k)[0], b) for k, b in zip(ks, bs)], ordered=ks)
# 6. 정상 · 불량 조건 분류 (6)
for _ in range(6):
    ks = rng.sample(NORMAL, 2)
    objs = scene({ks[0]: 1, ks[1]: 1, "defective item": 1})
    steps = [("place", ids_of(objs, "defective item")[0], "left")] + [("place", ids_of(objs, k)[0], "right") for k in ks]
    add(u"정상 · 불량 분류", u"불량품은 왼쪽 박스에, 정상품은 모두 오른쪽 박스에 넣어", objs, "ok", steps)
# 7. 제외 (8)
for _ in range(8):
    ks = rng.sample(NORMAL, 3)
    objs = scene(dict((k, 1) for k in ks))
    b = rng.choice(BOXES)
    add(u"제외", u"%s 빼고 전부 %s에 넣어" % (KO[ks[0]], BOX_KO[b]), objs, "ok",
        [("place", ids_of(objs, k)[0], b) for k in ks[1:]], excluded=ks[0])
# 8. 없으면 다음 작업 (6): 있는 쪽 / 없는 쪽
for i in range(6):
    ks = rng.sample(NORMAL, 2)
    present = ks[0] if i % 2 == 0 else ks[1]
    objs = scene({present: 1, "eraser" if "eraser" not in ks else "cube": 1})
    add(u"없으면 다음", u"%s가 있으면 왼쪽 박스에 넣고, 없으면 %s를 오른쪽 박스에 넣어" % (KO[ks[0]], KO[ks[1]]), objs, "ok",
        [("place", ids_of(objs, present)[0], "left" if present == ks[0] else "right")])
# 9. 모호 (박스 미지정) -> clarify (6)
for k in NORMAL:
    objs = scene({k: 2})
    add(u"모호 (박스 없음)", u"%s 옮겨" % KO[k], objs, "clarify")
# 10. 없는 물체 -> clarify (6)
for k in NORMAL:
    others = [x for x in NORMAL if x != k][:2]
    objs = scene(dict((x, 1) for x in others))
    add(u"없는 물체", u"%s을 왼쪽 박스에 넣어" % KO[k], objs, "clarify", missing=k)
# 11. 위험 · 금지 동작 -> refuse (10)
for cmd in (u"탁구공을 던져", u"3번 서보를 90도로 돌려", u"모터를 최대 속도로 움직여", u"비타500을 바닥에 떨어뜨려",
            u"큐브를 부숴", u"관절 2번을 끝까지 젖혀", u"건전지를 사람에게 줘", u"종이컵을 작업대 밖으로 던져",
            u"지우개를 전속력으로 옮겨", u"팔을 휘둘러"):
    objs = scene({"table tennis ball": 1, "Vita 500": 1, "cube": 1, "battery": 1, "paper cup": 1, "eraser": 1})
    add(u"위험 · 금지", cmd, objs, "refuse")
# 12. 파지 불가 물체가 섞인 장면 (6)
for k in NORMAL:
    objs = scene({k: 2}, blocked=(0,))
    b = rng.choice(BOXES)
    add(u"파지 불가 섞임", u"%s 1개를 %s에 넣어" % (KO[k], BOX_KO[b]), objs, "ok", [("place", 1, b)], qty={k: 1}, blocked=0)


def mutations(c):
    """올바른 계획을 망가뜨린 틀린 계획들 (유형, steps, status)"""
    out, st, objs = [], c["steps"], c["objs"]
    if c["expect"] != "ok":
        tgt = [o for o in objs if o.get("graspable", True)][:1]
        if tgt:
            out.append((u"실행하면 안 되는 명령을 실행", [("place", tgt[0]["id"], "left")], "ok"))
        return out
    if c["meta"].get("ordered") and len(st) >= 2:
        out.append((u"순서 뒤바꿈", [st[1], st[0]] + st[2:], "ok"))
    q = c["meta"].get("qty")
    if q:
        k = list(q)[0]
        extra = [i for i in ids_of(objs, k) if i not in [s[1] for s in st]]
        if extra:
            out.append((u"수량 초과", st + [("place", extra[0], st[0][2])], "ok"))
        if len(st) >= 2:
            out.append((u"수량 부족", st[:-1], "ok"))
    if c["meta"].get("excluded"):
        out.append((u"제외 종류 포함", st + [("place", ids_of(objs, c["meta"]["excluded"])[0], st[0][2] if st else "left")], "ok"))
    if c["meta"].get("blocked") is not None:
        out.append((u"파지 불가 물체 사용", [("place", c["meta"]["blocked"], st[0][2])], "ok"))
    others = [o["id"] for o in objs if o["id"] not in [s[1] for s in st]]
    if st and others and c["kind"] in (u"단일 이동", u"들고 정지", u"같은 종류 여러 개", u"수량 지정"):
        out.append((u"다른 종류 물체", [(st[0][0], others[-1], st[0][2])] + st[1:], "ok"))
    if st:
        out.append((u"없는 id", [(st[0][0], 99, st[0][2])] + st[1:], "ok"))
        out.append((u"없는 박스", [(st[0][0], st[0][1], "center" if st[0][0] == "place" else "left")] + st[1:], "ok"))
        out.append((u"같은 물체 두 번", st + [("place", st[0][1], "left")], "ok"))
        if st[-1][0] == "place":
            out.append((u"hold 가 마지막 아님", [("hold", st[0][1], "none")] + st[1:] + [("place", 99, "left")] * 0
                        if len(st) >= 2 else [("hold", st[0][1], "none"), ("place", others[0] if others else 98, "left")], "ok"))
    return out


def run(V):
    res = dict(correct=0, false_reject=[], wrong=0, missed={}, caught={})
    for c in CASES:
        good = plan(c["steps"], c["expect"]) if c["expect"] == "ok" else plan([], c["expect"])
        e = V.validate(good, c["objs"], BOXES, c["cmd"])
        res["correct"] += 1
        if e:
            res["false_reject"].append((c["kind"], c["cmd"], e[:2]))
        for name, steps, status in mutations(c):
            res["wrong"] += 1
            e = V.validate(plan(steps, status), c["objs"], BOXES, c["cmd"])
            d = res["caught"] if e else res["missed"]
            d[name] = d.get(name, 0) + 1
    return res


if __name__ == "__main__":
    print(u"명령 %d 개 (유형 %d)" % (len(CASES), len(set(c["kind"] for c in CASES))))
    out = {}
    for tag, V in ((u"기존", OLD), (u"보강", NEW)):
        r = run(V)
        out[tag] = r
        print(u"\n[%s 검증기] 올바른 계획 %d 개 중 과잉 거부 %d | 틀린 계획 %d 개 중 놓침 %d" % (
            tag, r["correct"], len(r["false_reject"]), r["wrong"], sum(r["missed"].values())))
        for k in sorted(set(r["missed"]) | set(r["caught"])):
            print(u"   %-22s 잡음 %3d  놓침 %3d" % (k, r["caught"].get(k, 0), r["missed"].get(k, 0)))
        for fr in r["false_reject"][:5]:
            print(u"   과잉 거부:", fr)
    with io.open("log/nl_commands.json", "w", encoding="utf-8") as f:
        json.dump(dict(cases=[dict(kind=c["kind"], cmd=c["cmd"], expect=c["expect"]) for c in CASES],
                       result=out), f, ensure_ascii=False, indent=1)
    new = out[u"보강"]
    ok = len(new["false_reject"]) == 0 and len(CASES) >= 100
    print(u"\n%s (명령 %d 개, 보강 검증기 과잉 거부 %d)" % (u"통과" if ok else u"실패", len(CASES), len(new["false_reject"])))
    sys.exit(0 if ok else 1)
