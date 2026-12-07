# -*- coding: utf-8 -*-
"""command_web 상태 응답 · 카메라 설정 함수 (서버 · 카메라 없이). python3 tests/test_ui_state.py"""
import json, os, sys, threading, time
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, HERE); os.chdir(HERE)
import vision as Vi
import command_web as CW
fails = []
def check(n, c, i=""):
    print(("PASS " if c else "FAIL ") + n + ("" if c else "  " + str(i)[:200]))
    c or fails.append(n)
called = []
Vi.set_exposure_priority = lambda cam, mode: called.append((cam, mode)) or "mock"
try:
    r = CW.camera_ctrl(0, "0")
    check("1 camera_ctrl 이 NameError 없이 vision 함수를 부름 (카메라는 Mock)", r == "mock" and called == [(0, "0")], (r, called))
except NameError as e:
    check("1 camera_ctrl NameError", False, e)
CW.ST.current = {"job_id": 1, "command": "t", "mode": "dry", "_t0": time.time() - 5.0, "_stop": threading.Event(),
                 "exec": {"result": "ok"}, "objects": [{"id": 0, "name": "cube", "hold": True}]}
snap = CW.ST.snapshot()
check("2 상태에 모델 · 경과 시간 · 시간 제한", snap["yolo_model"] and 4.0 < snap["elapsed_s"] < 30 and snap["time_limit_s"] == 180.0, snap.get("elapsed_s"))
cur = {k: v for k, v in snap["current"].items() if not k.startswith("_")}
try:
    json.dumps(dict(snap, current=cur), default=str); ok = True
except Exception as e:
    ok = False
check("3 상태 JSON 직렬화 (_ 키 제외, 서버 응답과 같은 방식)", ok)
page = open("command_web.py", encoding="utf-8").read()
check("4 화면에 물체 상태 열 · 경과 표시 코드", "ostate(o)" in page and "s.elapsed_s" in page)
print("\n%d 실패" % len(fails) if fails else "\n모두 통과"); sys.exit(1 if fails else 0)
