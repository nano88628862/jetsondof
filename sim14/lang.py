# -*- coding: utf-8 -*-
"""명령 문장 만들기 + 글자 토큰 (미니 VLA 용)

물체 3 종 x 박스 2 개 = 6 가지 작업, 말투 3 가지 x 낱말 바꿔 쓰기.
UNSEEN_TEMPLATES 는 학습에 쓰지 않는 말투 (언어를 정말 이해했는지 시험용)
"""
import numpy as np

NAMES = {
    "pingpong": ["탁구공", "공"],
    "eraser": ["지우개"],
    "wood_cube": ["큐브", "나무 블록"],
}
BOXES = {"left": ["왼쪽", "좌측"], "right": ["오른쪽", "우측"]}
TEMPLATES = [
    "{o}{j} {b} 박스에 넣어줘",
    "{b} 박스로 {o}{j} 옮겨",
    "{o}{j} 집어서 {b}에 놓아",
]
UNSEEN_TEMPLATES = ["{b} 상자에 {o} 좀 정리해"]          # 학습에 안 쓰는 말투
NEW_NAMES = {"pingpong": ["주황색 공"], "eraser": ["파란 지우개"], "wood_cube": ["갈색 큐브"]}

MAX_LEN = 24
PAD, UNK = 0, 1


def josa(word):
    """받침이 있으면 '을', 없으면 '를'"""
    ch = word[-1]
    if "가" <= ch <= "힣":
        return "을" if (ord(ch) - 0xAC00) % 28 else "를"
    return "을"


def make_text(obj, box, rng, templates=TEMPLATES, names=NAMES):
    o = names[obj][rng.integers(len(names[obj]))]
    b = BOXES[box][rng.integers(len(BOXES[box]))]
    t = templates[rng.integers(len(templates))]
    return t.format(o=o, j=josa(o), b=b).strip()


def build_vocab():
    """학습에 나올 수 있는 모든 글자 -> 번호 (0 = 빈칸, 1 = 모르는 글자)"""
    chars = set()
    for words in list(NAMES.values()) + list(BOXES.values()):
        for w in words:
            chars.update(w)
    for t in TEMPLATES:
        chars.update(t.replace("{o}", "").replace("{j}", "").replace("{b}", ""))
    chars.update("을를")
    return ["<pad>", "<unk>"] + sorted(chars)


def tokenize(text, vocab, max_len=MAX_LEN):
    idx = {c: i for i, c in enumerate(vocab)}
    ids = [idx.get(c, UNK) for c in text[:max_len]]
    return np.array(ids + [PAD] * (max_len - len(ids)), np.int64)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    for _ in range(4):
        obj = ["pingpong", "eraser", "wood_cube"][rng.integers(3)]
        box = ["left", "right"][rng.integers(2)]
        print(make_text(obj, box, rng))
    print("(학습에 안 쓰는 말투)", make_text("wood_cube", "right", rng, UNSEEN_TEMPLATES))
    v = build_vocab()
    print("글자 수:", len(v), " 토큰:", tokenize("탁구공을 왼쪽 박스에 넣어줘", v)[:14])
