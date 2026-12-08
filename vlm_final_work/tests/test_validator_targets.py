# -*- coding: utf-8 -*-
"""검증기 대상 해석 시험 (2026-12-08 C1 · I5): 정상 / 불량 / 결함 묘사 · 박스 · 제외 · 나머지 · 순서 ('마지막에') · 수량
가짜 JSON 계획만 사용 (LLM · 외부 API · 모터 · 카메라 없음). 명령마다 올바른 계획 통과 + 일부러 틀린 계획 거부
  cd ~/project/vlm_final_work && python3 tests/test_validator_targets.py"""
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
os.chdir(HERE)
import validator as V  # noqa: E402
import vla_bridge as VB  # noqa: E402

FAILS = []


def check(name, cond, info=""):
    print(("PASS " if cond else "FAIL ") + name + ("" if cond else "  " + str(info)[:300]))
    if not cond:
        FAILS.append(name)


# 대회와 비슷한 장면: 정상 6 종 + 불량 4 종 (불량 비타 2 개)
SCENE = [dict(id=0, name="Vita 500", x=200, y=0), dict(id=1, name="defective item:vita", x=210, y=40),
         dict(id=2, name="paper cup", x=180, y=-40), dict(id=3, name="defective item:cup", x=230, y=-30),
         dict(id=4, name="table tennis ball", x=170, y=30), dict(id=5, name="defective item:ball", x=240, y=20),
         dict(id=6, name="cube", x=190, y=60), dict(id=7, name="defective item:cube", x=160, y=-70),
         dict(id=8, name="battery", x=220, y=-60), dict(id=9, name="eraser", x=250, y=60),
         dict(id=10, name="defective item:vita", x=260, y=-10)]
B = ("left", "right")
NORMAL = [0, 2, 4, 6, 8, 9]
DEFECT = [1, 3, 5, 7, 10]


def P(*steps):
    return dict(status="ok", message="", steps=[dict(action="hold" if b == "none" else "place", object_id=i, box=b)
                                                for i, b in steps])


def case(name, cmd, good, bads, scene=SCENE):
    e = V.validate(good, scene, B, cmd)
    check(u"%s | 올바른 계획 통과: %s" % (name, cmd), e == [], e)
    for why, bad in bads:
        e = V.validate(bad, scene, B, cmd)
        check(u"%s | 틀린 계획 거부 (%s)" % (name, why), bool(e), bad["steps"])


# ---- C1: 결함 묘사 (예전: 올바른 계획 6 개 모두 거부)
case(u"찌그러진 종이컵", u"찌그러진 종이컵을 왼쪽 박스에 넣어", P((3, "left")),
     [(u"정상 종이컵", P((2, "left"))), (u"불량 공", P((5, "left"))), (u"박스 틀림", P((3, "right")))])
case(u"찌그러진 컵 (줄임)", u"찌그러진 컵을 들어서 멈춰", P((3, "none")), [(u"정상 컵", P((2, "none")))])
case(u"찌그러진 탁구공", u"찌그러진 탁구공을 오른쪽에 넣어", P((5, "right")),
     [(u"정상 탁구공", P((4, "right"))), (u"불량 컵", P((3, "right")))])
case(u"뚜껑 없는 비타500", u"뚜껑 없는 비타500을 왼쪽에 넣어", P((1, "left")),
     [(u"정상 비타500", P((0, "left"))), (u"불량 큐브", P((7, "left")))])
case(u"라벨 손상 비타500", u"라벨이 손상된 비타500을 오른쪽 박스에 옮겨", P((10, "right")),
     [(u"정상 비타500", P((0, "right"))), (u"불량 컵", P((3, "right")))])
case(u"얼룩 묻은 큐브", u"얼룩 묻은 큐브를 왼쪽에 넣어", P((7, "left")),
     [(u"정상 큐브", P((6, "left"))), (u"불량 비타", P((1, "left")))])
case(u"얼룩진 큐브", u"얼룩진 큐브를 왼쪽에 넣어", P((7, "left")), [(u"정상 큐브", P((6, "left")))])
# 결함 종류: 장면에 검사 결과 (defect_kind) 가 있을 때만 구분 (YOLO 는 '불량 비타' 하나로 봄)
SC2 = [dict(o) for o in SCENE]
SC2[1].update(quality="defective", defect_kind="no_cap_vita")
SC2[10].update(quality="defective", defect_kind="label_damage_vita")
case(u"뚜껑 없음 (검사 결과 있음)", u"뚜껑 없는 비타500을 왼쪽에 넣어", P((1, "left")),
     [(u"라벨 손상 비타 (검사기가 다른 결함으로 확인)", P((10, "left")))], SC2)
check(u"결함 종류 미검사 (YOLO 만) 이면 불량 비타 둘 다 허용 (지원하지 않는 구분을 가정하지 않음)",
      V.validate(P((10, "left")), SCENE, B, u"뚜껑 없는 비타500을 왼쪽에 넣어") == [])
# ---- 정상품 지정
case(u"정상 비타500", u"정상 비타500을 오른쪽에 넣어", P((0, "right")),
     [(u"불량 비타", P((1, "right"))), (u"다른 정상품", P((6, "right")))])
case(u"뚜껑 있는 비타500", u"뚜껑 있는 비타500을 왼쪽 박스에 넣어", P((0, "left")), [(u"불량 비타", P((1, "left")))])
case(u"찌그러지지 않은 종이컵", u"찌그러지지 않은 종이컵을 오른쪽에 넣어", P((2, "right")), [(u"불량 컵", P((3, "right")))])
case(u"불량 아닌 공", u"불량이 아닌 탁구공을 왼쪽에 넣어", P((4, "left")), [(u"불량 공", P((5, "left")))])
case(u"그냥 '비타500' = 정상 (기존 뜻)", u"비타500을 왼쪽에 넣어", P((0, "left")), [(u"불량 비타", P((1, "left")))])
# ---- 불량 · 정상 분류 (박스)
allsort = P(*([(i, "left") for i in DEFECT] + [(i, "right") for i in NORMAL[:3]]))
case(u"불량 / 정상 분류", u"불량품은 왼쪽 박스에, 정상품은 오른쪽 박스에 넣어", allsort,
     [(u"정상품을 불량 박스에", P((1, "left"), (0, "left"))), (u"불량품을 정상 박스에", P((1, "right"), (0, "right")))])
case(u"불량 / 나머지", u"불량품은 오른쪽, 나머지는 왼쪽으로 분류해", P((1, "right"), (3, "right"), (0, "left"), (9, "left")),
     [(u"나머지를 불량 박스에", P((1, "right"), (0, "right"))), (u"불량을 나머지 박스에", P((1, "left")))])
case(u"불량 중 컵만", u"불량품 중 종이컵만 왼쪽에 넣어", P((3, "left")),
     [(u"정상 컵", P((2, "left"))), (u"불량 비타", P((1, "left")))])
case(u"비타500 중 뚜껑 없는 것", u"비타500 중 뚜껑 없는 것을 오른쪽에 넣어", P((1, "right")), [(u"정상 비타", P((0, "right")))])
# ---- 제외 · 나머지
case(u"불량품 제외한 나머지", u"불량품을 제외한 나머지는 오른쪽에 넣어", P((0, "right"), (2, "right"), (9, "right")),
     [(u"불량 포함", P((0, "right"), (5, "right"))), (u"박스 틀림", P((0, "left")))])
case(u"특정 물체 제외", u"건전지 빼고 전부 왼쪽 박스에 넣어", P((0, "left"), (6, "left"), (9, "left")),
     [(u"건전지 포함", P((0, "left"), (8, "left"))), (u"박스 틀림", P((0, "right")))])
case(u"불량 비타 말고", u"불량 비타500 말고 비타500을 왼쪽에 넣어", P((0, "left")), [(u"불량 비타", P((1, "left")))])
# ---- 순서 (I5: '마지막에' 는 문장 앞에 나와도 마지막)
case(u"마지막에 (앞에 나옴)", u"종이컵을 마지막에 넣고, 비타500과 큐브를 먼저 왼쪽 박스에 넣어",
     P((0, "left"), (6, "left"), (2, "left")), [(u"컵을 먼저", P((2, "left"), (0, "left"), (6, "left")))])
case(u"먼저 · 그다음 · 마지막", u"큐브를 먼저 오른쪽에 넣고 그다음 지우개를 왼쪽에 넣고 마지막으로 건전지를 오른쪽에 넣어",
     P((6, "right"), (9, "left"), (8, "right")), [(u"순서 뒤바꿈", P((9, "left"), (6, "right"), (8, "right")))])
case(u"X 다음에", u"탁구공은 비타500 다음에 왼쪽 박스에 넣어", P((0, "left"), (4, "left")),
     [(u"공을 먼저", P((4, "left"), (0, "left")))])
case(u"X 보다 먼저", u"건전지보다 큐브를 먼저 오른쪽에 넣어", P((6, "right"), (8, "right")),
     [(u"건전지를 먼저", P((8, "right"), (6, "right")))])
case(u"불량 먼저 · 정상 나중", u"찌그러진 컵을 먼저 오른쪽에 넣고 그다음 정상 컵을 왼쪽에 넣어", P((3, "right"), (2, "left")),
     [(u"순서 뒤바꿈", P((2, "left"), (3, "right"))), (u"박스 바뀜", P((3, "left"), (2, "right")))])
check(u"순서어 없는 나열은 순서 강제 안 함 (과잉 거부 방지)",
      V.validate(P((6, "left"), (0, "right")), SCENE, B, u"비타500은 오른쪽에, 큐브는 왼쪽에 넣어") == [])
check(u"mention_order: '컵을 마지막에' -> 컵이 마지막",
      V.mention_order(u"종이컵을 마지막에 넣고, 비타500을 먼저 넣고, 큐브를 넣어") == ["Vita 500", "cube", "paper cup"],
      V.mention_order(u"종이컵을 마지막에 넣고, 비타500을 먼저 넣고, 큐브를 넣어"))
# ---- 수량 · 하나만 · 조건
SC3 = SCENE + [dict(id=11, name="battery", x=150, y=0), dict(id=12, name="battery", x=150, y=50)]
case(u"수량 2", u"건전지 2개를 왼쪽에 넣어", P((8, "left"), (11, "left")),
     [(u"3 개", P((8, "left"), (11, "left"), (12, "left"))), (u"1 개", P((8, "left")))], SC3)
case(u"하나만", u"건전지 하나만 오른쪽에 넣고, 나머지는 그대로 둬", P((8, "right")),
     [(u"2 개", P((8, "right"), (11, "right")))], SC3)
case(u"하나는 · 다른 하나는", u"건전지 하나는 왼쪽, 건전지 하나는 오른쪽에 넣어", P((8, "left"), (11, "right")),
     [(u"불량품 섞음", P((8, "left"), (1, "right")))], SC3)
case(u"있으면 / 없으면 + 결함", u"찌그러진 컵이 있으면 왼쪽에 넣고, 없으면 정상 컵을 오른쪽에 넣어", P((3, "left")),
     [(u"불량 컵을 오른쪽", P((3, "right"))), (u"정상 컵을 왼쪽", P((2, "left")))])
case(u"불량 2개 먼저 + 나머지 정상", u"먼저 불량품 두 개를 오른쪽에 넣고 그다음 나머지 정상품은 왼쪽에 넣어",
     P((1, "right"), (3, "right"), (0, "left")),
     [(u"불량 3 개", P((1, "right"), (3, "right"), (5, "right"))), (u"정상 먼저", P((0, "left"), (1, "right"), (3, "right")))])
# ---- 위험 · 되묻기 · 거부는 기존 그대로
check(u"위험 명령 실행 계획 거부", bool(V.validate(P((0, "left")), SCENE, B, u"비타500을 던져")))
check(u"되묻기 (clarify) 는 통과 (실행 없음)", V.validate(dict(status="clarify", steps=[], message=u"어느 박스?"), SCENE, B, u"찌그러진 컵 옮겨") == [])
# ---- 규칙 계획기 (Gemini 실패 대체) 도 같은 검증
p, _ = VB.rule_plan(u"찌그러진 종이컵을 왼쪽에 넣어", SCENE)
e = V.validate(p, SCENE, B, u"찌그러진 종이컵을 왼쪽에 넣어")
check(u"규칙 계획기가 정상 컵을 고르면 검증기가 막음 (실행 안 함)", bool(e) or all(s["object_id"] == 3 for s in p["steps"]), (p, e))
p, _ = VB.rule_plan(u"불량품은 왼쪽, 정상품은 오른쪽으로 분류해", SCENE)
check(u"규칙 계획기 불량 / 정상 분류 계획은 통과", V.validate(p, SCENE, B, u"불량품은 왼쪽, 정상품은 오른쪽으로 분류해") == [],
      V.validate(p, SCENE, B, u"불량품은 왼쪽, 정상품은 오른쪽으로 분류해"))

# ---- 목적지 누락 (2026-12-08 2 차): 박스를 말하지 않은 명령에 박스를 지어낸 계획 거부, 되묻기는 통과
for k, ko in ((0, u"비타500"), (8, u"건전지"), (6, u"큐브"), (9, u"지우개"), (2, u"종이컵"), (4, u"탁구공")):
    cmd = u"%s 옮겨" % ko
    check(u"목적지 없음 '%s' -> 박스 지어낸 계획 거부" % cmd, bool(V.validate(P((k, "left")), SCENE, B, cmd)))
    check(u"목적지 없음 '%s' -> 되묻기 통과" % cmd, V.validate(dict(status="clarify", steps=[], message=u"어느 박스?"), SCENE, B, cmd) == [])
check(u"'찌그러진 컵 넣어' (목적지 없음) -> 거부", bool(V.validate(P((3, "right")), SCENE, B, u"찌그러진 컵 넣어")))
check(u"'불량품 분류해' (목적지 없음) -> 거부", bool(V.validate(P((1, "left"), (3, "left")), SCENE, B, u"불량품을 분류해")))
for cmd, plan in ((u"탁구공을 들어서 멈춰", P((4, "none"))), (u"건전지를 집어 들고 정지해", P((8, "none"))),
                  (u"비타500과 큐브를 왼쪽에 넣어", P((0, "left"), (6, "left"))),
                  (u"비타500이 있으면 왼쪽 박스에 넣고, 없으면 큐브를 넣어", P((0, "left"))),
                  (u"건전지 빼고 전부 오른쪽에 넣어", P((0, "right"), (6, "right"))),
                  (u"종이컵 옮겨 왼쪽 박스", P((2, "left"))),
                  (u"큐브를 1번 박스에 넣어", P((6, "left"))),
                  (u"put the cube in the left box", P((6, "left")))):
    check(u"목적지 있음 · 들고 멈춤 정상 통과: %s" % cmd, V.validate(plan, SCENE, B, cmd) == [], V.validate(plan, SCENE, B, cmd))
check(u"들어서 멈춰 인데 박스에 넣는 계획 -> 거부", bool(V.validate(P((4, "left")), SCENE, B, u"탁구공을 들어서 멈춰")))
check(u"박스가 하나뿐이면 목적지 검사 안 함", V.validate(P((6, "left")), SCENE, ("left",), u"큐브 옮겨") == [])
p, _ = VB.rule_plan(u"큐브 옮겨", SCENE)
check(u"규칙 계획기: 목적지 없으면 되묻기 (검증 통과)", p["status"] == "clarify" and V.validate(p, SCENE, B, u"큐브 옮겨") == [], p)

print("\n%s (실패 %d)" % ("통과" if not FAILS else "실패", len(FAILS)))
sys.exit(1 if FAILS else 0)
