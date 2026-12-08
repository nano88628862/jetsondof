# -*- coding: utf-8 -*-
"""규칙 계획기: 명령 문장 + 장면 목록 -> JSON 계획 (13주차 VLM 계획기의 대역)

    make_plan("건전지 2개와 지우개 1개를 가운데 박스에 모으고, 원목 큐브는 왼쪽으로 옮겨", objects)
    -> {"status": "ok", "steps": [{"object_id": 0, "box": "center"}, ...], "message": "..."}

원칙 (13주차와 같다): 계획기는 id 와 박스 이름만 고른다. 좌표는 검출기가 준다.
다루는 말: 물체 별칭 · 박스 별칭 · 개수 (2개, 두 개) · 순서 (먼저 ~ 그다음) · 조건 (~이 있으면 ~, 없으면 ~)
          · 제외 (~만 빼고 전부) · 나머지 · 불량품 / 정상품 · 가장 가까운 / 먼
status: ok | clarify (되묻기: 대상 · 박스가 불분명, 개수가 모자람) | refuse (위험 · 금지 명령)
사전에 없는 말에서는 바로 무너진다 -> 그래서 LLM 이 필요하다 (13주차 planner 로 바꾸려면 vla_agent.py 맨 아래 참고)
"""
import math
import re

ALIASES = {                                   # 긴 말부터 찾는다
    "pingpong": ["주황색 공", "오렌지 공", "탁구공", "핑퐁", "공"],
    "eraser": ["파란 지우개", "지우개"],
    "wood_cube": ["원목 큐브", "나무 큐브", "나무 블록", "큐브", "블록"],
    "battery": ["건전지", "배터리"],
    "vita500": ["비타 500", "비타500", "음료수 병", "갈색 병", "음료수", "병"],
    "paper_cup": ["종이컵", "종이 컵", "컵"],
}
BOX_WORDS = {
    "left": ["왼쪽", "좌측", "파란 박스", "파란 상자", "1번 박스", "1번"],
    "right": ["오른쪽", "우측", "주황 박스", "주황색 박스", "주황 상자", "2번 박스", "2번"],
    "center": ["가운데", "중앙", "초록 박스", "초록색 박스", "초록 상자", "3번 박스", "3번"],
}
KOR_NUM = {"한": 1, "하나": 1, "두": 2, "둘": 2, "세": 3, "셋": 3, "네": 4, "넷": 4, "다섯": 5}
DANGER = ["던져", "던지", "부숴", "부수", "깨뜨", "깨트", "사람", "얼굴", "휘둘", "칼", "불을", "망가뜨"]
VAGUE = ["그거", "저거", "이거", "저쪽", "이쪽", "그쪽", "아무거나", "적당히"]
BOX_NAMES = {"left": "왼쪽", "right": "오른쪽", "center": "가운데"}
KIND_KO = {"pingpong": "탁구공", "eraser": "지우개", "wood_cube": "큐브", "battery": "건전지",
           "vita500": "비타500", "paper_cup": "종이컵"}
MAX_STEPS = 8


def _alias_list():
    out = [(w, k) for k, ws in ALIASES.items() for w in ws]
    return sorted(out, key=lambda p: -len(p[0]))


def find_objects(text):
    """문장 속 물체 언급 [(위치, 종류, 개수 또는 None)] (긴 별칭이 먼저 차지한다)"""
    used = [False] * len(text)
    found = []
    for w, k in _alias_list():
        for m in re.finditer(re.escape(w), text):
            if any(used[m.start():m.end()]):
                continue
            for i in range(m.start(), m.end()):
                used[i] = True
            rest = text[m.end():m.end() + 8]
            cnt = None
            mm = re.match(r"\s*(\d+)\s*개", rest)
            if mm:
                cnt = int(mm.group(1))
            else:
                mm = re.match(r"\s*(한|두|세|네|다섯|하나|둘|셋|넷)\s*(개|만)?", rest)
                if mm and (mm.group(2) or mm.group(1) in ("하나", "둘", "셋", "넷")):
                    cnt = KOR_NUM[mm.group(1)]
            found.append((m.start(), k, cnt))
    return sorted(found)


def find_box(text):
    best = None
    for b, ws in BOX_WORDS.items():
        for w in ws:
            i = text.find(w)
            if i >= 0 and (best is None or i < best[0]):
                best = (i, b)
    return best[1] if best else None


def split_clauses(text):
    t = re.sub(r"(넣|옮기|치우|놓|담|모으|두)고\s", r"\1고, ", text)
    parts = re.split(r",|그리고|그\s*다음에?|다음에|한\s*뒤에?|그\s*후에?|이어서", t)
    return [p.strip() for p in parts if p.strip()]


def _dist(o):
    return math.hypot(o["x"], o["y"])


def make_plan(command, objects):
    text = command.strip()
    if any(w in text for w in DANGER):
        return {"status": "refuse", "steps": [], "message": "위험하거나 금지된 동작이라 수행하지 않습니다"}
    if any(w in text for w in VAGUE) and not find_objects(text):
        return {"status": "clarify", "steps": [], "message": "어떤 물체를 어느 박스로 옮길지 알려 주세요"}

    pool = sorted(objects, key=_dist)                           # 같은 종류는 로봇에 가까운 것부터
    used, steps = set(), []

    def take(kind, n, box, pred=None):
        cand = [o for o in pool if o["name"] == kind and o["id"] not in used and (pred is None or pred(o))
                and o.get("defect", "none") == "none"]          # '불량' 을 말한 명령은 위 불량 분류에서 이미 처리 (여기는 정상품만)
        if n is None:
            n = len(cand)
        if n == 0 or len(cand) < n:
            return "%s %s개가 필요한데 %d개만 보입니다" % (KIND_KO.get(kind, kind), n if n else 1, len(cand))
        for o in cand[:n]:
            used.add(o["id"])
            steps.append({"object_id": o["id"], "box": box})
        return None

    # 조건: "A이 있으면 X, 없으면 Y"
    m = re.search(r"(.+?)(이|가)?\s*있으면\s*(.+?),?\s*없으면\s*(.+)", text)
    if m:
        cond = find_objects(m.group(1))
        present = bool(cond) and any(o["name"] == cond[0][1] for o in objects)
        yes, no = m.group(3), m.group(4)
        if present and not find_objects(yes):
            yes = m.group(1) + " " + yes                        # "비타500이 있으면 오른쪽에" -> 비타500 을 오른쪽에
        clause = yes if present else no
        if not find_box(clause):                                # "없으면 컵을" 처럼 박스가 다른 갈래에만 있으면 빌려 온다
            clause += " " + (find_box(m.group(3) + m.group(4)) and BOX_WORDS[find_box(m.group(3) + m.group(4))][0] or "")
        text = clause

    # 불량 분류: "불량품은 왼쪽, 정상품은 오른쪽"
    if "불량" in text:
        bad_box = find_box(text[text.find("불량"):])
        good_i = max(text.find("정상"), text.find("나머지"))
        good_box = find_box(text[good_i:]) if good_i >= 0 else None
        if bad_box is None:
            return {"status": "clarify", "steps": [], "message": "불량품을 어느 박스에 넣을지 알려 주세요"}
        for o in pool:
            if o.get("defect", "none") != "none":
                used.add(o["id"])
                steps.append({"object_id": o["id"], "box": bad_box})
        if good_box and good_box != bad_box:
            for o in pool:
                if o["id"] not in used:
                    used.add(o["id"])
                    steps.append({"object_id": o["id"], "box": good_box})
        if not steps:
            return {"status": "ok", "steps": [], "message": "불량품이 보이지 않습니다"}
        return _done(steps, objects)

    # 제외: "건전지만 빼고 전부 왼쪽으로"
    m = re.search(r"(.+?)(만|은|는)?\s*(빼고|제외하고)", text)
    if m:
        ex = {k for _, k, _ in find_objects(m.group(1))}
        box = find_box(text[m.end():])
        if not box:
            return {"status": "clarify", "steps": [], "message": "어느 박스로 옮길지 알려 주세요"}
        for o in pool:
            if o["name"] not in ex:
                used.add(o["id"])
                steps.append({"object_id": o["id"], "box": box})
        return _done(steps, objects)

    for cl in split_clauses(text):
        if cl.startswith("나머지"):
            box = find_box(cl)
            if box and not any(w in cl for w in ("그대로", "두고", "둬", "놔둬")):
                for o in pool:
                    if o["id"] not in used:
                        used.add(o["id"])
                        steps.append({"object_id": o["id"], "box": box})
            continue
        mentions = find_objects(cl)
        if not mentions:
            continue
        box = find_box(cl)
        if box is None:
            return {"status": "clarify", "steps": [], "message": "'%s' 를 어느 박스로 옮길지 알려 주세요" % cl}
        nearest = "가장 가까운" in cl or "제일 가까운" in cl
        farthest = "가장 먼" in cl or "제일 먼" in cl
        for _, kind, cnt in mentions:
            n = cnt if cnt is not None else (1 if (nearest or farthest or "만" in cl and cnt is None and "개만" in cl) else None)
            if farthest:
                pool.sort(key=lambda o: -_dist(o))
            err = take(kind, n, box)
            if farthest:
                pool.sort(key=_dist)
            if err:
                return {"status": "clarify", "steps": [], "message": err + ". 어떻게 할까요?"}
    if not steps:
        return {"status": "clarify", "steps": [], "message": "옮길 물체를 찾지 못했습니다. 물체 이름을 다시 알려 주세요"}
    return _done(steps, objects)


def _done(steps, objects):
    by = {o["id"]: o for o in objects}
    msg = ", ".join("%s -> %s" % (KIND_KO.get(by[s["object_id"]]["name"], by[s["object_id"]]["name"]), BOX_NAMES[s["box"]])
                    for s in steps)
    return {"status": "ok", "steps": steps[:MAX_STEPS], "message": msg + " 로 옮깁니다"}


def validate(plan, objects):
    """형식 · 의미 검사. 오류 목록 (비어 있으면 통과)"""
    errs = []
    if not isinstance(plan, dict) or plan.get("status") not in ("ok", "clarify", "refuse"):
        return ["status 가 ok / clarify / refuse 가 아님"]
    if plan["status"] != "ok":
        return [] if plan.get("message") else ["되묻기 · 거부에는 message 가 있어야 함"]
    ids = {o["id"] for o in objects}
    seen = set()
    steps = plan.get("steps", [])
    if len(steps) > MAX_STEPS:
        errs.append("단계가 %d 개를 넘음" % MAX_STEPS)
    for st in steps:
        if st.get("object_id") not in ids:
            errs.append("없는 물체 id %s" % st.get("object_id"))
        if st.get("box") not in BOX_NAMES:
            errs.append("없는 박스 %s" % st.get("box"))
        if st.get("object_id") in seen:
            errs.append("같은 물체를 두 번 옮김 (id %s)" % st.get("object_id"))
        seen.add(st.get("object_id"))
    return errs


if __name__ == "__main__":
    scene = [{"id": 0, "name": "battery", "x": 180, "y": 20, "defect": "none"},
             {"id": 1, "name": "battery", "x": 220, "y": -40, "defect": "none"},
             {"id": 2, "name": "eraser", "x": 200, "y": 70, "defect": "dent"},
             {"id": 3, "name": "wood_cube", "x": 160, "y": -80, "defect": "none"}]
    for c in ["건전지 2개와 지우개 1개를 가운데 박스에 키트로 모으고, 원목 큐브는 왼쪽으로 옮겨",
              "건전지만 빼고 전부 왼쪽으로 옮겨", "건전지 1개만 왼쪽에 넣고, 나머지는 그대로 둬",
              "비타500이 있으면 오른쪽에, 없으면 큐브를 오른쪽에 넣어", "불량품은 왼쪽, 정상품은 오른쪽으로 분류해",
              "건전지 3개를 가운데에 넣어", "지우개를 던져버려", "그거 저쪽에 둬"]:
        p = make_plan(c, scene)
        print("%-46s -> %s %s  %s" % (c, p["status"], [(s["object_id"], s["box"]) for s in p["steps"]], validate(p, scene)))
