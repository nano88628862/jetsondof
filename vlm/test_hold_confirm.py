# -*- coding: utf-8 -*-
"""hold_confirm 모의 시험 (모터 · 카메라 없음).  python3 test_hold_confirm.py

가짜 장비(FakeIO)가 동작을 기록하고, 대답은 미리 정한 순서로 넣는다.
분류 규칙은 프로젝트 실제 규칙 homography_move.sort_box 를 쓴다 (건전지 -> 오른쪽(정상) 상자).
"""
from __future__ import print_function

import argparse
import sys

import homography_move as HM
import hold_confirm as HC

A = argparse.Namespace(box_left=list(HM.BOX_LEFT), box_right=list(HM.BOX_RIGHT))
KNOWN = {"battery", "eraser", "Vita 500", "paper cup", "table tennis ball", "cube", "defective item"}


def obj(label, x, y, conf=0.9):
    return {"label": label, "x": float(x), "y": float(y), "conf": conf}


class FakeIO(object):
    def __init__(self, answers, observations, pick_ok=True, putback_ok=True, pose_ok=True, place_ok=True,
                 known=KNOWN):
        self.answers, self.obs = list(answers), list(observations)
        self.pick_ok, self.putback_ok, self.pose_ok, self.place_ok = pick_ok, putback_ok, pose_ok, place_ok
        self.known = known
        self.log, self.asked, self.holding = [], 0, None

    def ask(self, prompt):
        self.asked += 1
        self.log.append(("ask", prompt.strip()))
        if not self.answers:
            raise EOFError
        return self.answers.pop(0)

    def say(self, msg):
        print("    |", msg)

    def observe(self):
        self.log.append(("observe",))
        return self.obs.pop(0) if self.obs else []

    def pick(self, c):
        assert self.holding is None, "물체를 든 채로 다시 집으려 함"
        self.log.append(("pick", c["label"], c["x"], c["y"]))
        if not self.pick_ok:
            return None
        self.holding = (c["x"], c["y"])
        return {"tx": c["x"], "ty": c["y"], "tz": 10.0, "label": c["label"], "x": c["x"], "y": c["y"]}

    def at_confirm_pose(self):
        self.log.append(("pose",))
        return self.pose_ok

    def put_back(self, info):
        self.log.append(("put_back", info["x"], info["y"]))
        if not self.putback_ok:
            return False
        self.holding = None
        return True

    def rule_for(self, label):
        if HC.base_name(label) not in self.known:
            return None
        return HM.sort_box(label, A)

    def place_box(self, info, xy):
        self.log.append(("place_box", info["label"], xy))
        if self.place_ok:
            self.holding = None
        return self.place_ok


def kinds(io):
    return [e[0] for e in io.log]


def check(name, cond, detail=""):
    print("  %s  %s %s" % ("OK  " if cond else "FAIL", name, detail))
    return bool(cond)


T = {"name": "battery", "x": 200.0, "y": 50.0}
B1, B2, ER = obj("battery", 200, 50, 0.88), obj("battery", 150, -60, 0.80), obj("eraser", 230, 0, 0.9)
RIGHT = tuple(HM.BOX_RIGHT)


def run(title, io, rows):
    print("\n== %s" % title)
    res = HC.hold_with_confirm(io, T, rows)
    print("   동작:", kinds(io))
    return res


def main():
    ok = True

    io = FakeIO(["y"], [])
    r = run("1. y 승인 -> 분류 규칙(오른쪽) 상자", io, [B1, ER])
    ok &= check("status done", r["status"] == "done", r["status"])
    ok &= check("규칙 상자 = BOX_RIGHT", ("place_box", "battery", RIGHT) in io.log)
    ok &= check("질문 문구", io.log[2] == ("ask", u"들어 올린 물체가 건전지가 맞나요? [y/n]"), io.log[2])
    ok &= check("순서 pick -> pose -> ask -> place", kinds(io) == ["pick", "pose", "ask", "place_box"])

    io = FakeIO(["n", "y"], [[B1, B2, ER]])
    r = run("2. n 거절 -> 원위치 -> 새 검출 -> 다른 후보 -> y", io, [B1, B2, ER])
    picks = [e for e in io.log if e[0] == "pick"]
    ok &= check("status done", r["status"] == "done", r["status"])
    ok &= check("첫 집기 = 원래 대상 (200,50)", picks[0][2:] == (200.0, 50.0))
    ok &= check("둘째 집기 = 다른 후보 (150,-60)", len(picks) == 2 and picks[1][2:] == (150.0, -60.0))
    ok &= check("순서", kinds(io) == ["pick", "pose", "ask", "put_back", "observe", "pick", "pose", "ask", "place_box"],
                kinds(io))

    io = FakeIO(["n"], [[obj("battery", 203, 48, 0.9), ER]])     # 거절한 실물이 3 mm 옆에 그대로 있음
    r = run("3. n 거절 -> 다른 후보 없음 (거절한 실물만 다시 보임)", io, [B1, ER])
    ok &= check("status no_candidate", r["status"] == "no_candidate", r["status"])
    ok &= check("집기 1번만 (같은 실물 재집기 없음, 지우개도 안 집음)", kinds(io).count("pick") == 1)
    ok &= check("원위치 내려놓기 했음", ("put_back", 200.0, 50.0) in io.log)

    io = FakeIO(["", "  yes please ", "maybe", "  Y  "], [])
    r = run("4. 잘못된 입력 3번 -> 다시 물음 -> ' Y ' 로 승인", io, [B1])
    ok &= check("status done", r["status"] == "done", r["status"])
    ok &= check("질문 4번", io.asked == 4, io.asked)
    ok &= check("잘못된 입력 동안 동작 없음 (place 1번)", kinds(io).count("place_box") == 1
                and kinds(io)[:2] == ["pick", "pose"] and kinds(io)[-1] == "place_box")

    io = FakeIO(["n"], [[B2]], putback_ok=False)
    r = run("5. n -> 내려놓기 실패 -> 다음 집기 안 함", io, [B1, B2])
    ok &= check("status putback_failed", r["status"] == "putback_failed", r["status"])
    ok &= check("재검출 · 재집기 없음", "observe" not in kinds(io) and kinds(io).count("pick") == 1)
    ok &= check("held=True 표시", r.get("held") is True)

    io = FakeIO(["y"], [], pick_ok=False)
    r = run("6. 집기 실패", io, [B1])
    ok &= check("status pick_failed", r["status"] == "pick_failed", r["status"])
    ok &= check("질문 안 함", io.asked == 0)

    io = FakeIO(["Q"], [])
    r = run("7. q 취소 (든 상태) -> 원위치 내려놓고 끝", io, [B1])
    ok &= check("status cancelled", r["status"] == "cancelled", r["status"])
    ok &= check("원위치 내려놓기 후 끝", kinds(io) == ["pick", "pose", "ask", "put_back"], kinds(io))

    io = FakeIO([], [])
    r = run("8. Ctrl+C / 입력 끝(EOF) -> 취소로 처리 -> 원위치", io, [B1])
    ok &= check("status cancelled", r["status"] == "cancelled", r["status"])
    ok &= check("원위치 내려놓기", "put_back" in kinds(io))

    io = FakeIO(["n"], [[]])
    r = run("9. n -> 새 검출 결과 없음", io, [B1])
    ok &= check("status no_detection", r["status"] == "no_detection", r["status"])
    ok &= check("두 번째 집기 없음", kinds(io).count("pick") == 1)

    io = FakeIO(["y"], [], known={"eraser"})
    r = run("10. y 인데 분류 규칙에 목적지 없음 -> 임의 상자 X, 원위치", io, [B1])
    ok &= check("status no_rule", r["status"] == "no_rule", r["status"])
    ok &= check("상자에 놓지 않음", "place_box" not in kinds(io) and "put_back" in kinds(io))

    io = FakeIO(["y"], [], pose_ok=False)
    r = run("11. 확인 자세 도착 실패 -> 질문 · 분류 안 함", io, [B1])
    ok &= check("status pose_failed", r["status"] == "pose_failed" and io.asked == 0, r["status"])

    io = FakeIO(["y"], [])
    r = run("12. 처음부터 건전지 없음 (지우개만)", io, [ER])
    ok &= check("status no_candidate, 집기 없음", r["status"] == "no_candidate" and "pick" not in kinds(io))

    print("\n모의 시험:", "모두 통과" if ok else "실패 있음")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
