# -*- coding: utf-8 -*-
"""'들어서 멈춰' + 사용자 확인 + 재시도.  (run_command.py 의 hold 단계에서 쓴다)

흐름 (한 명령 동안)
    1. 요청한 종류의 후보를 고른다 (이번 명령에서 거절한 자리 근처는 제외)
    2. 집기 전 원래 위치 · 장면을 저장 -> 집어 들고 확인 자세(LOOK)에 실제로 도착했는지 확인
    3. "들어 올린 물체가 건전지가 맞나요? [y/n]"  (대답 전에는 아무 동작도 하지 않는다)
       y -> 프로젝트 분류 규칙(homography_move.sort_box)의 상자에 놓고 끝
       n -> 집은 자리에 내려놓고 손을 연 뒤 LOOK 에서 새로 검출 -> 1 로 (거절한 자리는 제외)
       q -> 집은 자리에 내려놓고 취소
    4. 다른 후보가 없으면 임의의 물체를 집지 않고 멈춘다

장비 쪽 동작은 io 객체로 받는다 -> 모터 없이 시험 가능 (test_hold_confirm.py)
    io.observe()            -> [{"label", "x", "y", "conf", ...}] 또는 None (검출 실패)
    io.pick(cand)           -> 집은 정보 dict / None (집기 실패) / "declined" (이동 확인에서 사용자가 거절)
    io.at_confirm_pose()    -> 확인 자세(LOOK)에 도착했고 그리퍼를 쥔 채인가
    io.put_back(info)       -> 집기 전 자리에 내려놓고 손을 연 뒤 LOOK 복귀. 성공 여부
    io.rule_for(label)      -> (상자 이름, (x, y)) 또는 None (규칙 없음)
    io.place_box(info, xy)  -> 상자에 놓기. 성공 여부
    io.ask(prompt) -> str,  io.say(msg)
프레임마다 검출 id 가 바뀌므로 (추적기 없음) '거절한 물체' 는 집기 전 원래 위치(베이스 mm)로 구분한다.
"""
import math

KOR = {"battery": u"건전지", "Vita 500": u"비타500", "paper cup": u"종이컵",
       "table tennis ball": u"탁구공", "cube": u"큐브", "eraser": u"지우개", "defective item": u"불량품"}
REJECT_MM = 35.0      # 거절한 자리에서 이 거리 안의 같은 종류는 '같은 실물' 로 보고 다시 집지 않는다
MAX_TRIES = 5         # 한 명령에서 집기 최대 횟수 (무한 반복 방지)

STATUS_TEXT = {
    "done": u"완료: 분류 규칙의 상자에 놓았습니다",
    "no_candidate": u"후보 없음: 집지 않았습니다",
    "no_detection": u"새 검출 결과 없음: 집지 않았습니다",
    "pick_failed": u"집기 실패: 다음 동작을 하지 않았습니다",
    "pose_failed": u"확인 자세 도착 실패: 물체를 든 채 멈췄습니다",
    "putback_failed": u"내려놓기 실패: 물체를 든 채 멈췄습니다. 다음 집기를 하지 않습니다",
    "place_failed": u"상자에 놓기 실패",
    "no_rule": u"분류 규칙 없음: 원래 자리에 내려놓았습니다",
    "cancelled": u"사용자 취소",
    "too_many": u"재시도 횟수 초과",
}


def base_name(label):
    return label.split(":")[0]


def kor(label):
    b = base_name(label)
    return KOR.get(b, b)


def josa_ga(word):
    """'가' / '이' (받침 유무).  숫자로 끝나면 읽는 소리 기준"""
    if not word:
        return u"가"
    c = word[-1]
    if c.isdigit():
        return u"이" if c in "013678" else u"가"
    code = ord(c) - 0xAC00
    if 0 <= code <= 11171:
        return u"이" if code % 28 else u"가"
    return u"가"


def question_for(target_label):
    name = kor(target_label)
    return u"들어 올린 물체가 %s%s 맞나요? [y/n]" % (name, josa_ga(name))


def ask_yn(io, question):
    """y / n / q 만 받는다. 대소문자 · 앞뒤 공백 허용. 다른 입력은 팔을 움직이지 않고 다시 묻는다"""
    while True:
        try:
            ans = io.ask(question + u" ")
        except (EOFError, KeyboardInterrupt):
            io.say(u"\n  입력 종료(Ctrl+C / EOF) -> 취소로 처리")
            return "q"
        a = (ans or u"").strip().lower()
        if a in ("y", "yes"):
            return "y"
        if a in ("n", "no"):
            return "n"
        if a in ("q", "quit", "cancel", u"취소"):
            return "q"
        io.say(u"  'y' 또는 'n' 으로 답해 주세요 (취소: q). 팔은 그대로 있습니다.")


def choose_candidate(rows, target_label, rejected, prefer_xy=None):
    """같은 종류 중 거절한 자리(REJECT_MM 이내)가 아닌 후보.  prefer_xy 가 있으면 그 자리에 가장 가까운 것,
    없으면 신뢰도 높은 것.  반환 (후보 또는 None, 같은 종류 수)"""
    same = [r for r in (rows or []) if base_name(r["label"]) == base_name(target_label)]
    keep = [r for r in same
            if all(math.hypot(r["x"] - rx, r["y"] - ry) > REJECT_MM for rx, ry in rejected)]
    if not keep:
        return None, len(same)
    if prefer_xy is not None:
        keep.sort(key=lambda r: math.hypot(r["x"] - prefer_xy[0], r["y"] - prefer_xy[1]))
    else:
        keep.sort(key=lambda r: -r.get("conf", 0.0))
    return keep[0], len(same)


def hold_with_confirm(io, target, rows, max_tries=MAX_TRIES):
    """target: 계획이 고른 물체 {"name", "x", "y"}.  rows: 현재 장면.  반환 결과 dict"""
    question = question_for(target["name"])
    name = kor(target["name"])
    rejected, history = [], []
    prefer = (target["x"], target["y"])
    attempts = 0

    def result(status, **extra):
        r = dict(status=status, text=STATUS_TEXT.get(status, status), attempts=attempts,
                 rejected=list(rejected), history=history)
        r.update(extra)
        io.say(u"[결과] %s (%s)" % (r["text"], status))
        return r

    while True:
        cand, n_same = choose_candidate(rows, target["name"], rejected, prefer)
        if cand is None:
            if rejected:
                io.say(u"다른 %s 후보를 찾지 못했습니다. (같은 종류 %d개는 모두 이번에 거절한 자리)" % (name, n_same))
            else:
                io.say(u"%s 후보를 찾지 못했습니다." % name)
            io.say(u"  물체를 다시 놓고(거절한 것은 치우기) 같은 명령을 다시 실행하면 거절 기록 없이 새로 시작합니다.")
            return result("no_candidate")
        if attempts >= max_tries:
            return result("too_many")
        attempts += 1
        before = {"label": cand["label"], "x": cand["x"], "y": cand["y"], "conf": cand.get("conf"),
                  "scene": [(r["label"], round(r["x"]), round(r["y"])) for r in rows]}
        io.say(u"[시도 %d] %s 후보 %s (%.0f, %.0f) mm, conf %.2f -> 집기 (원래 위치 · 장면 저장)"
               % (attempts, name, cand["label"], cand["x"], cand["y"], cand.get("conf", 0.0)))
        info = io.pick(cand)
        if info == "declined":
            return result("cancelled", held=False)
        if info is None:
            return result("pick_failed", held=None)
        info["before"] = before
        if not io.at_confirm_pose():
            return result("pose_failed", held=True)

        ans = ask_yn(io, question)            # 대답 전에는 아무것도 하지 않는다
        history.append({"try": attempts, "label": cand["label"], "x": cand["x"], "y": cand["y"], "answer": ans})

        if ans == "y":
            rule = io.rule_for(cand["label"])
            if rule is None:
                io.say(u"분류 규칙에 '%s' 의 목적지가 없습니다 -> 임의 상자에 넣지 않고 집은 자리에 내려놓습니다." % cand["label"])
                if not io.put_back(info):
                    return result("putback_failed", held=True)
                return result("no_rule", held=False)
            box_name, xy = rule
            io.say(u"분류 규칙: %s -> %s 상자 (%.0f, %.0f) mm" % (cand["label"], box_name, xy[0], xy[1]))
            if not io.place_box(info, xy):
                return result("place_failed", box=box_name, held=None)
            return result("done", box=box_name, held=False)

        # n (다시) 또는 q (취소): 먼저 집기 전 자리에 내려놓는다
        io.say(u"집기 전 자리 (%.0f, %.0f) mm 에 내려놓고 그리퍼를 엽니다." % (cand["x"], cand["y"]))
        if not io.put_back(info):
            return result("putback_failed", held=True)
        if ans == "q":
            return result("cancelled", held=False)
        rejected.append((cand["x"], cand["y"]))
        prefer = None                        # 다음 후보는 신뢰도 순
        io.say(u"관측 자세에서 새 프레임으로 다시 검출합니다.")
        rows = io.observe()
        if not rows:
            return result("no_detection")
