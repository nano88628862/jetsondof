#!/usr/bin/env python3
"""CVAT YOLO 내보내기 결과를 팀 클래스 매핑과 비교하는 검사 스크립트 (읽기 전용).

사용법:
    python3 check_yolo_export.py <압축을 푼 내보내기 폴더>

- YOLO 1.1 형식이면 obj.names, Ultralytics YOLO 형식이면 data.yaml 의 클래스 순서를 읽습니다.
- 각 라벨 .txt 의 줄마다 첫 숫자(클래스 ID)와 그 이름을 출력합니다.
- 파일을 수정하거나 이동하지 않습니다. 추가 패키지가 필요 없습니다.
"""
import os
import re
import sys

EXPECTED = [
    "aa_battery",
    "box",
    "eraser",
    "vita500_capped",
    "ping_pong_ball",
    "mini_paper_cup",
    "defective",
]


def read_obj_names(path):
    with open(path, encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def read_yaml_names(path):
    """data.yaml 의 names 를 PyYAML 없이 읽음 (dict형 '0: name', 리스트형 '- name', 한 줄 [a, b] 지원)."""
    with open(path, encoding="utf-8") as f:
        lines = f.read().splitlines()
    names = {}
    in_names = False
    for line in lines:
        text = line.split("#", 1)[0].rstrip()
        if not text.strip():
            continue
        m = re.match(r"^names\s*:\s*(.*)$", text)
        if m:
            rest = m.group(1).strip()
            if rest.startswith("["):
                items = [s.strip().strip("'\"") for s in rest.strip("[]").split(",")]
                return [s for s in items if s]
            in_names = True
            continue
        if in_names:
            if not line.startswith((" ", "\t")):
                break
            m = re.match(r"^\s+(\d+)\s*:\s*(.+)$", text)
            if m:
                names[int(m.group(1))] = m.group(2).strip().strip("'\"")
                continue
            m = re.match(r"^\s+-\s*(.+)$", text)
            if m:
                names[len(names)] = m.group(1).strip().strip("'\"")
    return [names[k] for k in sorted(names)]


def find_first(root, filename):
    for dirpath, _, files in os.walk(root):
        if filename in files:
            return os.path.join(dirpath, filename)
    return None


def main():
    if len(sys.argv) != 2 or not os.path.isdir(sys.argv[1]):
        print(__doc__)
        sys.exit(1)
    root = sys.argv[1]

    names_file = find_first(root, "obj.names")
    if names_file:
        names = read_obj_names(names_file)
    else:
        names_file = find_first(root, "data.yaml")
        names = read_yaml_names(names_file) if names_file else []

    print("== 1. 클래스 목록 순서 ==")
    if not names_file:
        print("  [오류] obj.names 또는 data.yaml 을 찾지 못했습니다. 내보내기 형식을 확인하세요.")
        sys.exit(1)
    print("  파일:", names_file)
    ok = True
    for i in range(max(len(names), len(EXPECTED))):
        got = names[i] if i < len(names) else "(없음)"
        exp = EXPECTED[i] if i < len(EXPECTED) else "(없음)"
        mark = "OK " if got == exp else "불일치"
        if got != exp:
            ok = False
        print("  ID {}: 내보내기={:<16} 팀기준={:<16} {}".format(i, got, exp, mark))
    print("  => 클래스 순서 {}".format("일치" if ok else "불일치! 학습 전에 CVAT 라벨 순서를 확인하세요"))

    print("\n== 2. 라벨 .txt 별 클래스 ID ==")
    txts = []
    for dirpath, _, files in os.walk(root):
        for fn in files:
            if fn.endswith(".txt") and fn not in ("train.txt", "val.txt", "test.txt", "valid.txt"):
                txts.append(os.path.join(dirpath, fn))
    if not txts:
        print("  라벨 .txt 가 없습니다. (모든 사진이 배경이거나, 내보내기 형식이 다를 수 있습니다)")
    for path in sorted(txts):
        with open(path, encoding="utf-8") as f:
            rows = [line.split() for line in f if line.strip()]
        rel = os.path.relpath(path, root)
        if not rows:
            print("  {}: 박스 0개 (배경 사진)".format(rel))
            continue
        parts = []
        for r in rows:
            try:
                cid = int(r[0])
            except ValueError:
                parts.append("{}=?(숫자 아님)".format(r[0]))
                continue
            label = names[cid] if 0 <= cid < len(names) else "범위 밖!"
            bad = "" if len(r) == 5 else " (값 {}개, 박스는 5개여야 함)".format(len(r))
            parts.append("{}={}{}".format(cid, label, bad))
        print("  {}: {}".format(rel, ", ".join(parts)))


if __name__ == "__main__":
    main()
