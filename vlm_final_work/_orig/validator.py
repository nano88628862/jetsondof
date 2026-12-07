# -*- coding: utf-8 -*-
"""계획 검증기 (13주차 코드 4) - VLM 의 출력은 제안일 뿐이다.  실행 전 '의미' 를 검사한다.

형식(스키마)은 계획기 서버가 묶고, 물리(IK · 서보 범위 · 작업 영역)는 dofbot_arm 안전 계층이 막는다.
"""
MAX_STEPS = 8

# 명령 속 물체 이름 -> 검출 클래스.  명령이 종류를 말했으면 계획의 물체도 그 종류여야 한다
# (소형 VLM 이 장면에 없는 '건전지' 대신 다른 물체 id 를 고르는 환각을 여기서 막는다)
CLASS_WORDS = {
    "battery": (u"건전지", u"배터리", "battery"),
    "Vita 500": (u"비타500", u"비타 500", u"비타", "vita"),
    "paper cup": (u"종이컵", u"컵", "cup"),
    "table tennis ball": (u"탁구공", u"공", "ball"),
    "cube": (u"큐브", u"블록", u"나무", "cube"),
    "eraser": (u"지우개", "eraser"),
    "defective item": (u"불량", "defective"),
}


def mentioned_classes(command):
    c = (command or u"").lower()
    return {cls for cls, words in CLASS_WORDS.items() if any(w in c for w in words)}


EXCLUDE_WORDS = (u"빼고", u"제외", u"말고")
ALL_WORDS = (u"나머지", u"정상", u"전부", u"모두", u"모든", u"다 ", u"전체", u"남은")


def excluded_classes(command):
    """'건전지 빼고 전부', '비타500 말고 나머지' 처럼 제외어 바로 앞 구절에서 말한 종류 (L4 제외 명령)"""
    import re
    c = (command or u"").lower()
    out = set()
    for w in EXCLUDE_WORDS:
        for m in re.finditer(re.escape(w), c):
            seg = re.split(u",|그리고|고\s|하고", c[:m.start()])[-1]
            out |= mentioned_classes(seg)
    return out


def validate(plan, objects, boxes, command=None):
    """문제가 없으면 [], 있으면 이유 목록.  command 를 주면 '명령이 말한 종류' 와 계획 물체의 종류도 비교"""
    if not isinstance(plan, dict):
        return ["계획이 JSON 객체가 아님"]
    status = plan.get("status")
    if status not in ("ok", "clarify", "refuse"):
        return ["status 값이 잘못됨: %r" % (status,)]
    if status != "ok":
        return []                              # 실행할 것이 없다 (message 를 보여 준다)
    errs, used = [], set()
    ids = {o["id"] for o in objects}
    names = {o["id"]: o.get("name", "") for o in objects}
    excluded = excluded_classes(command)
    wanted = mentioned_classes(command) - excluded
    if any(w in (command or u"") + u" " for w in ALL_WORDS):
        wanted = set()                         # 전부 · 나머지 · 정상품 -> 종류 제한 없음 (제외 종류만 검사)
    steps = plan.get("steps") or []
    if not 0 < len(steps) <= MAX_STEPS:
        errs.append("단계 수 %d (1~%d 이어야 함)" % (len(steps), MAX_STEPS))
    for i, st in enumerate(steps):
        action = st.get("action", "place")      # 예전 계획(action 없음)은 place
        oid, box = st.get("object_id"), st.get("box")
        if oid not in ids:
            errs.append("%d단계: 장면에 없는 물체 id %r" % (i, oid))
        elif names[oid].split(":")[0] in excluded:
            errs.append("%d단계: 명령이 제외한 종류(%s)의 물체 id %r" % (i, names[oid], oid))
        elif wanted and names[oid].split(":")[0] not in wanted:
            errs.append("%d단계: 명령이 말한 종류(%s)가 아닌 물체 id %r (%s)"
                        % (i, ", ".join(sorted(wanted)), oid, names[oid]))
        if oid in used:
            errs.append("%d단계: 같은 물체(id %r)를 두 번 옮김" % (i, oid))
        if action == "place":
            if box not in boxes:
                errs.append("%d단계: 없는 박스 %r (가능: %s)" % (i, box, ", ".join(boxes)))
        elif action == "hold":                  # 집어 들고 멈춤: 그리퍼는 하나만 쥘 수 있다
            if i != len(steps) - 1:
                errs.append("%d단계: hold(들고 멈춤)는 마지막 단계에만 올 수 있음" % i)
            if box not in (None, "none"):
                errs.append("%d단계: hold 인데 박스 %r 가 지정됨" % (i, box))
        else:
            errs.append("%d단계: 없는 동작 %r (place / hold)" % (i, action))
        used.add(oid)
    return errs


if __name__ == "__main__":                    # 자가 시험
    objs = [{"id": 0}, {"id": 1}]
    bx = ("left", "right")
    cases = [
        ({"status": "ok", "steps": [{"object_id": 0, "box": "right"}], "message": ""}, 0),
        ({"status": "ok", "steps": [{"object_id": 7, "box": "right"}], "message": ""}, 1),
        ({"status": "ok", "steps": [{"object_id": 0, "box": "left"}, {"object_id": 0, "box": "right"}], "message": ""}, 1),
        ({"status": "ok", "steps": [{"object_id": 1, "box": "center"}], "message": ""}, 1),
        ({"status": "ok", "steps": [], "message": ""}, 1),
        ({"status": "clarify", "steps": [], "message": "어느 박스?"}, 0),
        ({"status": "maybe", "steps": [], "message": ""}, 1),
        ({"status": "ok", "steps": [{"action": "hold", "object_id": 1, "box": "none"}], "message": ""}, 0),
        ({"status": "ok", "steps": [{"action": "place", "object_id": 0, "box": "left"},
                                    {"action": "hold", "object_id": 1, "box": "none"}], "message": ""}, 0),
        ({"status": "ok", "steps": [{"action": "hold", "object_id": 1, "box": "none"},
                                    {"action": "place", "object_id": 0, "box": "left"}], "message": ""}, 1),
        ({"status": "ok", "steps": [{"action": "hold", "object_id": 1, "box": "right"}], "message": ""}, 1),
        ({"status": "ok", "steps": [{"action": "throw", "object_id": 1, "box": "none"}], "message": ""}, 1),
    ]
    bad = 0
    for plan, n_err in cases:
        e = validate(plan, objs, bx)
        ok = (len(e) > 0) == (n_err > 0)
        bad += not ok
        print("%-4s %s -> %s" % ("OK" if ok else "FAIL", plan["status"], e))
    # 종류 일치 검사 (명령을 함께 줄 때)
    scene = [{"id": 0, "name": "paper cup"}, {"id": 1, "name": "defective item:vita"}, {"id": 2, "name": "battery"}]
    hold = lambda oid: {"status": "ok", "steps": [{"action": "hold", "object_id": oid, "box": "none"}], "message": ""}
    place = lambda *s: {"status": "ok", "steps": [{"action": "place", "object_id": o, "box": b} for o, b in s],
                        "message": ""}
    kind_cases = [
        (u"건전지를 들어서 멈춰", hold(1), 1),          # 건전지라 했는데 비타500 -> 막음
        (u"건전지를 들어서 멈춰", hold(2), 0),
        (u"컵을 들어서 멈춰", hold(0), 0),
        (u"불량품은 왼쪽, 건전지는 오른쪽", place((1, "left"), (2, "right")), 0),
        (u"불량품은 왼쪽에", place((1, "left"), (0, "left")), 1),   # 컵은 불량 아님
        (u"전부 오른쪽에", place((0, "right"), (2, "right")), 0),    # 종류를 말하지 않음 -> 검사 안 함
    ]
    for cmd, plan, n_err in kind_cases:
        e = validate(plan, scene, bx, cmd)
        ok = (len(e) > 0) == (n_err > 0)
        bad += not ok
        print("%-4s %s -> %s" % ("OK" if ok else "FAIL", plan["status"], e))
    print("자가 시험:", "통과" if not bad else "%d 건 실패" % bad)
