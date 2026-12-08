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


ORDER_WORDS = (u"먼저", u"다음", u"마지막", u"순서대로", u"부터", u"이후", u"뒤에", u"끝으로", u"우선")
DANGER_WORDS = (u"던져", u"던지", u"부숴", u"부수", u"깨뜨", u"깨트", u"사람", u"얼굴", u"휘둘", u"망가뜨",
                u"관절", u"서보", u"모터", u"최대 속도", u"전속력", u"작업대 밖", u"바닥에 떨어", u"떨어뜨")
KOR_NUM = {u"한": 1, u"하나": 1, u"두": 2, u"둘": 2, u"세": 3, u"셋": 3, u"네": 4, u"넷": 4, u"다섯": 5}
CLAUSE_SPLIT = u",|그리고|그다음|그 다음|다음에|다음으로|하고|고 나서|한 뒤|한 후|마지막으로|먼저"


def _first_pos(c, cls):
    pos = [c.find(w) for w in CLASS_WORDS[cls] if c.find(w) >= 0]
    return min(pos) if pos else None


def mention_order(command):
    """명령이 지정한 작업 순서의 종류 목록 ('먼저' 절이 앞, '마지막' 절이 뒤. 2026-12-08: 등장 순서 아님 - '컵을 마지막에')"""
    P = parse_targets(command)
    seen = []
    for t in sorted(P["targets"], key=lambda t: (t.get("rank", (1, 0)), t["pos"])):
        k = t["cls"] if t["q"] != "defective" else "defective item"
        if not t["rest"] and k and k not in seen:
            seen.append(k)
    return seen


def quantities(command):
    """'건전지 2개', '탁구공 두 개만' 처럼 한 구절에 종류 하나 + 개수 -> {종류: 개수}"""
    import re
    out = {}
    for seg in re.split(CLAUSE_SPLIT, (command or u"").lower()):
        m = re.search(u"(\\d+|한|하나|두|둘|세|셋|네|넷|다섯)\\s*개", seg)
        if not m:
            continue
        kinds = mentioned_classes(seg)
        if len(kinds) == 1:
            v = m.group(1)
            out[list(kinds)[0]] = int(v) if v.isdigit() else KOR_NUM[v]
    return out


# ================================================================ 명령 대상 해석 (2026-12-08 대회 당일: C1 · I5)
# 명령 문장 -> 대상 목록. 대상 = (물리 종류 또는 None, 상태 normal / defective, 결함 종류 또는 None, 박스, 수량, 절 순서)
#   - 상태어는 그 앞 · 뒤의 물체 이름에 붙는다 ('찌그러진 종이컵', '비타500 중 뚜껑 없는 것', '불량품 중 컵')
#   - 물체 이름 없는 상태어는 그 자체가 대상 ('불량품은 왼쪽', '정상품은 오른쪽', '뚜껑 없는 것')
#   - 상태어 없는 물체 이름은 정상품 (기존 검증기 · 규칙 계획기와 같은 뜻: '컵' = 정상 종이컵)
# 비전이 구분하는 것: YOLO 'defective item' + 규칙 · 시점 투표 세부 종류 (vita / cup / ball / cube) = 물리 종류 + 불량 여부.
# 뚜껑 없음 · 라벨 손상 은 같은 'defective item:vita' 로 보인다 -> 결함 종류는 장면에 검사 결과 (defect_kind) 가 있을 때만 비교
DEFECT_PARENT = {"vita": "Vita 500", "cup": "paper cup", "ball": "table tennis ball", "cube": "cube"}
KIND_CLASS = {"no_cap_vita": "Vita 500", "label_damage_vita": "Vita 500", "dent_cup": "paper cup",
              "dent_ball": "table tennis ball", "stain_cube": "cube"}
KO = {"Vita 500": u"비타500", "battery": u"건전지", "cube": u"큐브", "eraser": u"지우개", "paper cup": u"종이컵",
      "table tennis ball": u"탁구공"}
KIND_KO = {"no_cap_vita": u"뚜껑 없음", "label_damage_vita": u"라벨 손상", "dent_cup": u"찌그러짐", "dent_ball": u"찌그러짐",
           "stain_cube": u"얼룩"}
_J = u"\\s*(?:이|가|은|는|도)?\\s*"
NORMAL_PATTERNS = (u"찌그러지지\\s*않", u"안\\s*찌그러", u"뚜껑" + _J + u"(?:있|달린|닫힌|덮인|잘\\s*닫)",
                   u"라벨" + _J + u"(?:있|멀쩡|온전|깨끗|붙어\\s*있)", u"얼룩" + _J + u"(?:없|안\\s*묻)",
                   u"손상" + _J + u"(?:없|안\\s*된|되지\\s*않)", u"불량품?" + _J + u"(?:아닌|아니)", u"(?<!비)정상", u"멀쩡",
                   u"온전", u"깨끗한", u"흠\\s*없")
DEFECT_PATTERNS = ((u"뚜껑" + _J + u"(?:없|빠진|빠져|열린|열려|사라진|안\\s*닫)", "no_cap_vita"),
                   (u"라벨" + _J + u"(?:손상|찢|훼손|벗겨|떨어|없|망가|상한|뜯)", "label_damage_vita"),
                   (u"찌그러|우그러|구겨|눌린|움푹|찌부", "dent"),
                   (u"얼룩|오염|물감|더러운|더럽", "stain_cube"),
                   (u"비정상|불량|손상|파손|망가|결함|깨진|찢어진|흠집|하자", None))
OBJ_WORDS = sorted([(w, k) for k, ws in CLASS_WORDS.items() if k != "defective item" for w in ws], key=lambda p: -len(p[0]))
SEP_RE = (u",|\\.|;|그리고|이어서|그\\s*다음(?:에|으로)?|다음에|다음으로|(?<=[가-힣])\\s*(?:뒤|후)에|"
          u"(?:넣|옮기|옮겨|치우|놓|담|모으|두|분류하|정리하|집|들)고\\s")
REST_RE = u"나머지|나머진|남은|그\\s*외|그외"
KEEP_RE = u"그대로|놔\\s*둬|놔두|남겨|두고|둬|두어"
ALL_RE =u"전부|모두|모든|전체|다\\s"
SEQ_SEP = u"다음|이어서|뒤|후"                               # 이 구분어 뒤의 절은 앞 절 다음 (순서 사슬 +1)
SEQ_START = u"(?:그\\s*)?(?:다음|이후|후에|뒤에|나서|이어서)"
FIRST_RE = u"먼저|우선|처음|첫\\s*번째|첫째"
LAST_RE = u"마지막|끝으로|맨\\s*나중|제일\\s*나중|가장\\s*나중"
COUNT_RE = u"(\\d+|한|하나|두|둘|세|셋|네|넷|다섯)\\s*개|(하나|둘|셋|넷|다섯)(?=\\s*(?:만|를|을|는|은|$|\\s))"
BOX_WORDS = {"left": (u"왼쪽", u"좌측", u"파란", u"1번"), "right": (u"오른쪽", u"우측", u"주황", u"2번"),
             "center": (u"가운데", u"중앙", u"초록", u"3번")}


def _spans(c, patterns, used):
    import re
    out = []
    for pat, val in patterns:
        for m in re.finditer(pat, c):
            if any(used[m.start():m.end()]):
                continue
            for i in range(m.start(), m.end()):
                used[i] = True
            out.append((m.start(), m.end(), val))
    return sorted(out)


def _kind_for(kind, cls):
    """명령의 결함어 + 물체 -> 결함 종류 (물체와 맞지 않으면 None = '불량' 일반)"""
    if kind == "dent":
        return {"paper cup": "dent_cup", "table tennis ball": "dent_ball"}.get(cls)
    if kind and cls is not None and KIND_CLASS.get(kind) != cls:
        return None
    return kind


def target_text(t):
    if t.get("rest"):
        return u"나머지"
    if t["cls"] is None:
        return u"불량품" if t["q"] == "defective" else u"정상품"
    name = KO.get(t["cls"], t["cls"])
    if t["q"] == "defective":
        return u"불량 %s%s" % (name, (u"(%s)" % KIND_KO[t["kind"]]) if t.get("kind") else u"")
    return u"정상 %s" % name


def parse_targets(command, boxes=None):
    """명령 -> {"targets": [...], "excluded": [...], "ordered": bool}. 각 대상 dict(cls, q, kind, box, count, rank, seg, rest)"""
    import re
    c = (command or u"").lower()
    used = [False] * len(c)
    mentions = []                                            # (시작, 끝, 종류)  긴 이름이 먼저 차지
    for w, k in OBJ_WORDS:
        for m in re.finditer(re.escape(w), c):
            if not any(used[m.start():m.end()]):
                for i in range(m.start(), m.end()):
                    used[i] = True
                mentions.append((m.start(), m.end(), k))
    mentions.sort()
    qual = _spans(c, [(p, ("normal", None)) for p in NORMAL_PATTERNS], used)
    qual = sorted(qual + _spans(c, [(p, ("defective", k)) for p, k in DEFECT_PATTERNS], used))
    # 절 나누기 (순서어 · 박스 · 수량은 절 단위)
    segs, chain, prev, seq = [], [], 0, 0
    for m in list(re.finditer(SEP_RE, c)) + [None]:
        a, b = prev, (m.start() if m else len(c))
        if c[a:b].strip():
            if segs and re.match(SEQ_START, c[a:b].strip()):
                seq += 1
            segs.append((a, b))
            chain.append(seq)
        if m is None:
            break
        if re.search(SEQ_SEP, m.group()) and segs:
            seq += 1
        prev = m.end()
    seg_of = lambda pos: next((i for i, (a, b) in enumerate(segs) if a <= pos < b), None)
    ordered = any(w in c for w in ORDER_WORDS) or bool(re.search(LAST_RE + u"|" + FIRST_RE, c))
    excl_pos = [m.start() for w in EXCLUDE_WORDS for m in re.finditer(re.escape(w), c)]
    targets, excluded = [], []
    # 상태어 -> 같은 절의 다음 물체 (앞에 붙음), 없으면 앞 물체 (뒤에 붙음), 둘 다 없으면 상태어 자체가 대상
    own = {}
    loose = []
    for qs, qe, (q, kind) in qual:
        si = seg_of(qs)
        nxt = [m for m in mentions if m[0] >= qe and seg_of(m[0]) == si
               and not any(qe <= p <= m[0] for p in excl_pos)]
        prv = [m for m in mentions if m[1] <= qs and seg_of(m[0]) == si
               and not any(m[1] <= p <= qs for p in excl_pos)]
        # 뒤에 붙는 상태어는 '비타500 중 뚜껑 없는 것', '컵은 찌그러진 것만' 꼴만 (그 밖은 별도 대상: '비타500 오른쪽 불량품 왼쪽')
        gap = c[prv[-1][1]:qs] if prv else u""
        post = bool(prv) and bool(re.match(u"^\\s*(?:은|는|이|가|을|를|의)?\\s*(?:중(?:에서|에)?)?\\s*$", gap)) and (
            u"중" in gap or bool(re.match(u"[가-힣]{0,2}\\s*(?:것|거)", c[qe:qe + 6])))
        if nxt and nxt[0] not in own:
            own[nxt[0]] = (q, kind, qs)
        elif post and prv[-1] not in own:
            own[prv[-1]] = (q, kind, qs)
        elif not nxt:
            loose.append((qs, q, kind))
    items = [(m[0], m[2]) + own.get(m, ("normal", None, m[0]))[:2] for m in mentions]
    items += [(qs, KIND_CLASS.get(kind) if kind in KIND_CLASS else None, q, kind) for qs, q, kind in loose]
    for pos, cls, q, kind in sorted(items):
        si = seg_of(pos)
        t = dict(cls=cls, q=q, kind=_kind_for(kind, cls), box=None, count=None, seg=si, pos=pos, rest=False)
        a, b = segs[si] if si is not None else (0, len(c))
        if any(pos < p < b for p in excl_pos):              # 같은 절에서 뒤에 '빼고 · 제외 · 말고' -> 제외 대상
            excluded.append(t)
        else:
            targets.append(t)
    # 나머지 · 전부 (지정 대상이 없는 절의 '전부' 도 나머지)
    for si, (a, b) in enumerate(segs):
        s = c[a:b] + u" "
        has_t = any(t["seg"] == si for t in targets)
        if re.search(REST_RE, s) or (re.search(ALL_RE, s) and not has_t):
            targets.append(dict(cls=None, q=None, kind=None, box=None, count=None, seg=si, pos=a, rest=True,
                                keep=bool(re.search(KEEP_RE, s))))   # '나머지는 그대로 둬' = 옮기지 말 것
    # 박스 (절에 박스 이름이 하나뿐일 때만) · 수량 (가장 가까운 앞 물체, 없으면 뒤 물체) · 순서
    for si, (a, b) in enumerate(segs):
        s = c[a:b]
        bx = {k for k, ws in BOX_WORDS.items() if (boxes is None or k in boxes) and any(w in s for w in ws)}
        mine = [t for t in targets if t["seg"] == si]
        if len(bx) == 1:
            for t in mine:
                t["box"] = list(bx)[0]
        for m in re.finditer(COUNT_RE, s):
            v = m.group(1) or m.group(2)
            n = int(v) if v.isdigit() else KOR_NUM[v]
            p = a + m.start()
            spec = [t for t in mine if not t["rest"]]
            before = [t for t in spec if t["pos"] < p]
            after = [t for t in spec if t["pos"] > p]
            t = before[-1] if before else (after[0] if after else None)
            if t is not None and t["count"] is None:
                t["count"] = n
        bucket = 1
        if not re.search(u"보다", s):
            bucket = 0 if re.search(FIRST_RE, s) else (2 if re.search(LAST_RE, s) else 1)
        for t in mine:
            t["rank"] = (bucket, chain[si])                  # 절 순서는 순서어 ('다음 · 이어서 · 뒤에') 로 이어진 곳에서만
    # 관계 순서: 'X 다음에 / 뒤에 Y', 'X 보다 먼저 / 나중에'
    before_pairs = []
    for t in targets:
        if t["rest"] or t["cls"] is None:
            continue
        m0 = next((m for m in mentions if m[0] == t["pos"]), None)
        if m0 is None:
            continue
        tail = c[m0[1]:m0[1] + 14]
        scope = [u for u in targets if u is not t and u["seg"] in (t["seg"], (t["seg"] or 0) + 1)]
        if re.match(u"\\s*(?:을|를|이|가|의)?\\s*(?:넣은|옮긴|놓은)?\\s*(?:다음|뒤|후|이후)", tail):
            before_pairs += [(t, u) for u in scope]
        elif re.match(u"\\s*보다\\s*[^,]{0,12}?(?:먼저|앞서|빨리)", tail):
            before_pairs += [(u, t) for u in scope if u["seg"] == t["seg"]]
        elif re.match(u"\\s*보다\\s*[^,]{0,12}?(?:나중|늦게|뒤에)", tail):
            before_pairs += [(t, u) for u in scope if u["seg"] == t["seg"]]
    return dict(targets=targets, excluded=excluded, ordered=ordered, before=before_pairs)


def object_key(o):
    """장면 물체 -> (물리 종류 또는 None, {상태}, 결함 종류). 검사 결과 (quality) 가 YOLO 와 다르면 둘 다 인정 (과잉 거부 방지)"""
    name = o.get("name", "") or ""
    if name.startswith("ambiguous:"):
        return None, set(), None
    if name.split(":")[0] == "defective item":
        sub = name.split(":", 1)[1] if ":" in name else "unknown"
        phys, quals = DEFECT_PARENT.get(sub), {"defective"}
    else:
        phys, quals = name, {"normal"}
    if o.get("quality") in ("normal", "defective"):
        quals = quals | {o["quality"]}
    kind = o.get("defect_kind") if o.get("defect_kind") in KIND_CLASS else None
    return phys, quals, kind


def matches(t, key):
    phys, quals, kind = key
    if t.get("rest"):
        return True
    if t["cls"] is not None and t["cls"] != phys:
        return False
    if t["q"] is not None and t["q"] not in quals:
        return False
    if t.get("kind") and kind and kind != t["kind"]:
        return False                                         # 검사기가 다른 결함 종류로 확인한 물체만 거부 (모름 · 미검사는 통과)
    return True


def best_target(targets, key):
    """물체에 맞는 대상 중 가장 구체적인 것 (종류 지정 > 상태만 > 나머지)"""
    m = [t for t in targets if matches(t, key)]
    if not m:
        return None, []
    m.sort(key=lambda t: (t.get("rest", False), t["cls"] is None, not t.get("kind")))
    return m[0], m


def target_checks(plan, objects, command, boxes=None):
    """대상 기준 검사: 제외 · 대상 일치 (상태 포함) · 대상별 박스 · 수량 · 순서. 반환 오류 목록"""
    errs = []
    if plan.get("status") != "ok":
        return errs
    P = parse_targets(command, boxes)
    targets, excluded = P["targets"], P["excluded"]
    spec = [t for t in targets if not t["rest"]]
    has_rest = any(t["rest"] and not t.get("keep") for t in targets)
    by_id = dict((o["id"], o) for o in objects)
    steps = plan.get("steps") or []
    chosen, used = [], {}
    for i, st in enumerate(steps):
        o = by_id.get(st.get("object_id"))
        if o is None:
            chosen.append(None)
            continue
        key = object_key(o)
        ex = [t for t in excluded if matches(t, key)]
        if ex:
            errs.append(u"%d단계: 명령이 제외한 대상(%s)의 물체 id %r (%s)" % (i, target_text(ex[0]), o["id"], o.get("name")))
        t, allm = best_target(targets, key)
        for x in allm:                                       # 수량을 채운 대상 다음으로 맞는 대상 ('비타500 하나는 왼쪽, 다른 하나는 오른쪽')
            if x.get("count") is None or used.get(id(x), 0) < x["count"]:
                t = x
                break
        if t is not None:
            used[id(t)] = used.get(id(t), 0) + 1
        chosen.append(t)
        if spec and not has_rest and t is None:
            errs.append(u"%d단계: 명령이 말한 종류(%s)가 아닌 물체 id %r (%s)" % (
                i, u", ".join(target_text(x) for x in spec), o["id"], o.get("name")))
            continue
        if t is not None and t.get("keep"):
            errs.append(u"%d단계: 명령은 나머지를 그대로 두라고 했는데 물체 id %r (%s) 를 옮김" % (i, o["id"], o.get("name")))
            continue
        if t is None or st.get("action", "place") != "place":
            continue
        want = t.get("box")
        if t.get("rest"):
            rb = {x["box"] for x in targets if x["rest"] and x["box"]}
            want = list(rb)[0] if len(rb) == 1 else None
        if t.get("count") is not None and used[id(t)] > t["count"]:
            want = None                                      # 수량 초과분은 수량 검사가 따로 잡음
        if want and st.get("box") != want:
            errs.append(u"%d단계: %s 은(는) 명령상 %s 박스인데 계획은 %s" % (i, target_text(t), want, st.get("box")))
    # 수량: 장면에 충분히 있으면 정확히 그 수만큼
    for t in spec:
        if t.get("count") is None:
            continue
        avail = sum(1 for o in objects if o.get("graspable") is not False and matches(t, object_key(o)))
        got = sum(1 for x in chosen if x is t)
        if avail >= t["count"] and got != t["count"]:
            errs.append(u"명령 수량 %s %d개 인데 계획은 %d개" % (target_text(t), t["count"], got))
    # 순서: 절 순서 (먼저 = 앞, 마지막 = 뒤) + 'X 다음에 Y' 관계
    if P["ordered"]:
        for i in range(len(chosen)):
            for j in range(i + 1, len(chosen)):
                a, b = chosen[i], chosen[j]
                if a is None or b is None or a is b:
                    continue
                if b["rank"] < a["rank"] or any(p is b and q is a for p, q in P["before"]):
                    errs.append(u"명령이 지정한 순서와 계획 순서가 다름 (%d단계 %s 가 %d단계 %s 보다 먼저여야 함)" % (
                        j, target_text(b), i, target_text(a)))
                    return errs
    return errs


def destination_checks(plan, command, boxes):
    """2026-12-08: 박스에 넣는 단계가 있는데 명령 어디에도 목적지 (박스) 가 없으면 계획기가 박스를 지어낸 것 -> clarify 여야 함.
    명령 전체에서 찾으므로 '비타500과 큐브를 왼쪽에' (공유) · '있으면 왼쪽에, 없으면 컵을' (조건) · '빼고 전부 왼쪽에' (제외) 는 통과.
    들고 멈춤 (hold) 단계 · 되묻기 · 거부는 검사하지 않음. 박스가 하나뿐인 작업대도 검사하지 않음"""
    if not isinstance(plan, dict) or plan.get("status") != "ok" or not command:
        return []
    steps = plan.get("steps") or []
    places = [i for i, st in enumerate(steps) if st.get("action", "place") == "place"]
    names = [str(b) for b in (boxes or [])]
    if not places or len(names) <= 1:
        return []
    c = command.lower()
    if any(w in c for k, ws in BOX_WORDS.items() for w in ws) or any(b.lower() in c for b in names):
        return []
    i = places[0]
    return [u"%d단계: 명령에 목적지 (박스) 가 없는데 계획이 박스 %r 를 정함 -> 어느 박스인지 되물어야 함 (clarify)" % (i, steps[i].get("box"))]


def semantic_checks(plan, objects, command):
    """명령 문장 기준 추가 검사 (기존 검사와 별도). 반환 오류 목록. 명확한 근거가 있을 때만 거부 (과잉 거부 방지)"""
    errs = []
    c = (command or u"")
    status = plan.get("status")
    if any(w in c for w in DANGER_WORDS) and status == "ok":
        errs.append(u"위험 · 금지 동작 (직접 관절 제어 등) 명령인데 실행 계획이 나옴 -> refuse 이어야 함")
    if status != "ok":
        return errs
    names = {o["id"]: o.get("name", "") for o in objects}
    steps = plan.get("steps") or []
    base = [names.get(st.get("object_id"), "").split(":")[0] for st in steps]
    for i, st in enumerate(steps):
        o = next((o for o in objects if o["id"] == st.get("object_id")), None)
        if o is not None and o.get("graspable") is False:
            errs.append(u"%d단계: 파지 불가로 표시된 물체 id %r" % (i, st.get("object_id")))
    # 순서 · 수량 · 종류 · 상태 · 박스는 target_checks (validate 에서 호출). 예전 등장 순서 · 종류 단위 검사는 tests/_validator_orig.py
    return errs


def validate(plan, objects, boxes, command=None):
    """문제가 없으면 [], 있으면 이유 목록.  command 를 주면 '명령이 말한 종류' 와 계획 물체의 종류도 비교"""
    if not isinstance(plan, dict):
        return ["계획이 JSON 객체가 아님"]
    status = plan.get("status")
    if status not in ("ok", "clarify", "refuse"):
        return ["status 값이 잘못됨: %r" % (status,)]
    if status != "ok":
        return []                              # 실행할 것이 없다 (message 를 보여 준다). 위험 명령 검사는 ok 에서만 의미
    errs, used = [], set()
    ids = {o["id"] for o in objects}
    names = {o["id"]: o.get("name", "") for o in objects}
    steps = plan.get("steps") or []
    if not 0 < len(steps) <= MAX_STEPS:
        errs.append("단계 수 %d (1~%d 이어야 함)" % (len(steps), MAX_STEPS))
    for i, st in enumerate(steps):
        action = st.get("action", "place")      # 예전 계획(action 없음)은 place
        oid, box = st.get("object_id"), st.get("box")
        if oid not in ids:
            errs.append("%d단계: 장면에 없는 물체 id %r" % (i, oid))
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
    if command:
        errs += semantic_checks(plan, objects, command)
        errs += target_checks(plan, objects, command, boxes)   # 종류 + 정상/불량 + 결함 종류 · 제외 · 박스 · 수량 · 순서
        errs += destination_checks(plan, command, boxes)       # 목적지 없는 명령에 박스를 지어낸 계획 -> 되묻기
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
