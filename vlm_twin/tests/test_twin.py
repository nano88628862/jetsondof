#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Digital Twin 비구동 시험 (모터 · 카메라 · 서버 없음)
  1. import 시 하드웨어 차단 (Arm_Lib · cv2.VideoCapture), dofbot_arm 미로드
  2. 실제 로그 3 회 내보내기 -> HTML 에 데이터 삽입, 출처 표시 (log / recomputed / example / unknown) 누락 없음
  3. 예시 장면: example-1 = 기존 경로 위험 -> 대체 경로, example-2 = 모든 후보 차단
  4. 실행 로그가 없는 단계는 '미확인' (unknown) 으로 표시
  5. 운영본 · vlm_final_work 로그 · 코드에 쓰지 않음 (해시 · 크기 비교)
  python3 tests/test_twin.py
"""
from __future__ import print_function

import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FINAL = os.path.expanduser("~/project/vlm_final_work")
OPS = os.path.expanduser("~/project/vlm")
fails = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name + (" - " + str(info) if info else ""))
    if not ok:
        fails.append(name)


def md5(p):
    with open(p, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


watch = [os.path.join(OPS, f) for f in ("multi_view.py", "robot_executor.py", "command_web.py", "vision.py", "validator.py",
                                         "run_command.py", "log/vlm_runs.jsonl", "log/multi_view.jsonl")] + \
        [os.path.join(FINAL, f) for f in ("collision_guard.py", "robot_executor.py", "collision_config.json", "log/collision_plan.jsonl")]
before = {p: (md5(p) if os.path.exists(p) else None) for p in watch}

# 1. 하드웨어 차단
sys.path.insert(0, HERE)
sys.argv = ["x"]
import twin_export as T  # noqa: E402
try:
    import cv2
    try:
        cv2.VideoCapture(0)
        check("카메라 열기 차단", False)
    except T.HardwareBlocked:
        check("카메라 열기 차단", True)
except ImportError:
    check("카메라 열기 차단 (cv2 없음)", True)
try:
    import Arm_Lib
    Arm_Lib.Arm_Device()
    check("모터 장치 차단", False)
except T.HardwareBlocked:
    check("모터 장치 차단", True)
check("dofbot_arm 미로드", "dofbot_arm" not in sys.modules)
check("충돌 로그 기록 끔", T.CG.LOG == os.devnull)

# 2. 내보내기 (실제 로그 3 회)
tmp = tempfile.mkdtemp(prefix="twin_test_")
out, js = os.path.join(tmp, "mc.html"), os.path.join(tmp, "d.json")
r = subprocess.run([sys.executable, os.path.join(HERE, "twin_export.py"), "--runs", "3", "--out", out, "--json", js],
                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
check("내보내기 종료 코드 0", r.returncode == 0, r.stdout.decode("utf-8", "replace")[-300:])
html = io.open(out, encoding="utf-8").read()
check("HTML 에 데이터 삽입", "/*__TWIN_DATA__*/null" not in html and '"runs":[' in html)
check("HTML 외부 리소스 없음 (오프라인)", "http://" not in html.replace("http://www.w3.org/2000/svg", "") and "https://" not in html)
d = json.load(io.open(js, encoding="utf-8"))
check("실행 3 회", len(d["runs"]) == 3, len(d["runs"]))
srcs = set(e["src"] for r_ in d["runs"] + d["examples"] for e in r_["events"])
check("사건 출처 표시 (허용된 값만)", srcs <= {"log", "recomputed", "example", "unknown", "test"}, srcs)
check("모든 사건에 출처", all(e.get("src") for r_ in d["runs"] for e in r_["events"]))
for r_ in d["runs"]:
    if not r_["exec"] and (r_["plan"].get("steps") or []):
        ev = [e for e in r_["events"] if e["kind"] == "exec"]
        check("실행 기록 없는 단계 = 미확인 (%s)" % r_["when"], all(e["src"] == "unknown" for e in ev))
        break
for r_ in d["runs"]:
    for p in r_["paths"]:
        for c in p.get("candidates") or []:
            if c.get("frames"):
                f = c["frames"][0]
                check("FK 프레임 형식 (서보 5 · 점 5)", len(f["s"]) == 5 and len(f["p"]) == 5)
                break
        break
    break

# 3. 예시
ex = {e["id"]: e for e in d["examples"]}
e1, e2 = ex.get("example-1"), ex.get("example-2")
check("예시 표시", all(e["example"] for e in d["examples"]) and all(ev["src"] != "log" for e in d["examples"] for ev in e["events"]))
p1 = e1["paths"][0]
base1 = [c for c in p1["candidates"] if c["name"] == u"기존 경로"][0]
check("예시 1: 기존 경로 위험 -> 대체 경로 선택", base1["ok"] is False and p1["status"] == "ok" and p1["chosen"] != u"기존 경로",
      (p1["status"], p1["chosen"]))
check("예시 1: 차단 위치 (구간 · 장애물 좌표) 추출", "hit_seg" in base1 and "hit_xy" in base1)
check("예시 2: 모든 후보 차단 -> 실행 안 함", e2["paths"][0]["status"] == "blocked")

# 4. 쓰기 없음
after = {p: (md5(p) if os.path.exists(p) else None) for p in watch}
changed = [p for p in watch if before[p] != after[p]]
check("운영본 · 개선본 파일 · 로그 변경 없음", not changed, changed)

print("\n%s (실패 %d)" % ("통과" if not fails else "실패", len(fails)))
sys.exit(1 if fails else 0)
