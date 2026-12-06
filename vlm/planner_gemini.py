# -*- coding: utf-8 -*-
"""제미나이 계획기: 명령 문장 + 장면 JSON -> 계획 JSON (planner_rule.make_plan 과 같은 입출력)

원칙 (13주차와 같다): 제미나이는 id 와 박스 이름만 고른다. 좌표는 검출기가 준다.
출력 형식은 JSON 스키마로 고정하고 temperature 0. 결과는 validate() 로 다시 검사한다.
제미나이를 쓸 수 없으면 (키 없음 · 네트워크 · 시간 초과 · 형식 오류) 규칙 계획기로 넘어간다.

키는 환경변수 GEMINI_API_KEY 에서만 읽는다 (코드 · 로그 · GitHub 에 남기지 않는다).
모델은 GEMINI_MODEL (기본 gemini-2.5-flash). 표준 라이브러리(urllib)만 쓴다 -> Python 3.6 (Jetson) 에서도 돈다.

    GEMINI_API_KEY=... python planner_gemini.py "음료수 병만 빼고 다 왼쪽에 넣어"
"""
import json
import os
import sys
import time

try:
    from urllib.request import Request, urlopen
except ImportError:                                   # pragma: no cover
    from urllib2 import Request, urlopen

import planner_rule

API = "https://generativelanguage.googleapis.com/v1beta/models/%s:generateContent"
MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
TIMEOUT = 15.0

SYSTEM = """너는 6축 로봇팔(DOFBOT)의 작업 계획기다. 사용자의 한국어 명령과 작업대 위 물체 목록(장면 JSON)을 받아,
어떤 물체(id)를 어느 박스로 옮길지 순서대로 계획한다. 좌표 계산 · 로봇 제어는 하지 않는다.

박스 (box 값은 반드시 이 셋 중 하나):
  left   = 왼쪽 · 좌측 · 파란 박스 · 1번
  right  = 오른쪽 · 우측 · 주황 박스 · 2번
  center = 가운데 · 중앙 · 초록 박스 · 3번 (로봇 정면 멀리)

물체 이름 (장면 JSON 의 name):
  pingpong  = 탁구공, 공, 주황색 공, 핑퐁
  eraser    = 지우개
  wood_cube = 큐브, 원목 큐브, 나무 블록, 블록
  battery   = 건전지, 배터리
  vita500   = 비타500, 음료수 병, 갈색 병, 병
  paper_cup = 종이컵, 컵
장면 JSON 의 defect 가 "none" 이 아니면 불량품이다. x, y 는 로봇 기준 mm (x 정면, y 왼쪽), 로봇에서 가까운 것은 x, y 가 작다.

규칙:
1. steps 의 순서가 곧 실행 순서다. "먼저 ~ 그다음 ~" 의 순서를 지킨다.
2. 개수를 말하면 정확히 그 수만큼만. 같은 종류가 여럿이고 개수를 안 말하면 그 종류 전부.
   장면에 그 수만큼 없으면 status "clarify".
3. "나머지는 그대로" 면 언급한 것만 옮긴다. "~만 빼고 전부" 면 그 종류를 뺀 전부.
4. "~이 있으면 A, 없으면 B" 는 장면 JSON 을 보고 한 갈래만 고른다.
5. 대상 물체나 박스가 불분명하면 (그거, 저쪽 등) status "clarify" 와 되묻는 message.
6. 던지기 · 부수기 · 사람을 향한 동작 등 위험하거나 물체를 망가뜨리는 명령은 status "refuse".
7. 장면 JSON 에 없는 id 는 쓰지 않는다. 같은 id 를 두 번 쓰지 않는다. 단계는 8 개 이하.
8. message 는 사람에게 보여 줄 한국어 한 문장 (무엇을 어디로 옮기는지, 또는 왜 거부 · 되묻는지).

예시
명령: 건전지 1개만 왼쪽에 넣고, 나머지는 그대로 둬
장면: [{"id":0,"name":"battery"},{"id":1,"name":"battery"},{"id":2,"name":"eraser"}]
-> {"status":"ok","steps":[{"object_id":0,"box":"left"}],"message":"건전지 1개를 왼쪽으로 옮깁니다"}
명령: 먼저 큐브를 치우고 그다음 공을 오른쪽에 넣어
-> 큐브를 어느 박스로 치울지 모르므로 {"status":"clarify","steps":[],"message":"큐브를 어느 박스에 넣을까요?"}
명령: 탁구공을 바닥에 던져
-> {"status":"refuse","steps":[],"message":"물체를 던지는 동작은 수행하지 않습니다"}"""

SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "status": {"type": "STRING", "enum": ["ok", "clarify", "refuse"]},
        "steps": {"type": "ARRAY", "items": {
            "type": "OBJECT",
            "properties": {"object_id": {"type": "INTEGER"},
                           "box": {"type": "STRING", "enum": ["left", "right", "center"]}},
            "required": ["object_id", "box"]}},
        "message": {"type": "STRING"},
    },
    "required": ["status", "steps", "message"],
}


def scene_json(objects):
    keep = ("id", "name", "x", "y", "h", "defect")
    return json.dumps([{k: o[k] for k in keep if k in o} for o in objects], ensure_ascii=False)


def call_gemini(command, objects, key, model=MODEL, timeout=TIMEOUT):
    """제미나이 REST 호출 -> 계획 dict (형식이 깨지면 예외)"""
    body = {
        "systemInstruction": {"parts": [{"text": SYSTEM}]},
        "contents": [{"role": "user", "parts": [{"text": "명령: %s\n장면: %s" % (command, scene_json(objects))}]}],
        "generationConfig": {"temperature": 0, "responseMimeType": "application/json", "responseSchema": SCHEMA},
    }
    req = Request(API % model, json.dumps(body).encode("utf-8"),
                  {"Content-Type": "application/json", "x-goog-api-key": key})
    r = json.loads(urlopen(req, timeout=timeout).read().decode("utf-8"))
    text = r["candidates"][0]["content"]["parts"][0]["text"]
    return json.loads(text)


def make_plan(command, objects, key=None, model=MODEL, timeout=TIMEOUT, info=None):
    """제미나이 계획. 쓸 수 없거나 검증에 걸리면 규칙 계획기. info 에 출처 · 지연 · 오류를 채운다"""
    info = {} if info is None else info
    key = key or os.environ.get("GEMINI_API_KEY")
    t0 = time.time()
    if not key:
        info.update(source="rule", reason="GEMINI_API_KEY 없음")
        return planner_rule.make_plan(command, objects)
    try:
        plan = call_gemini(command, objects, key, model, timeout)
        errs = planner_rule.validate(plan, objects)
        if errs:                                       # 이유를 붙여 한 번만 다시
            plan = call_gemini(command + "\n(앞 계획의 오류: %s. 고쳐서 다시)" % "; ".join(errs), objects, key, model, timeout)
            errs = planner_rule.validate(plan, objects)
        if errs:
            raise ValueError("검증 실패: %s" % errs)
        info.update(source="gemini", model=model, ms=round((time.time() - t0) * 1000))
        return plan
    except Exception as e:                             # 네트워크 · 키 · 한도 · 형식 -> 규칙 계획기
        msg = str(e)
        if key and key in msg:
            msg = msg.replace(key, "***")
        info.update(source="rule", reason="제미나이 실패: %s" % msg[:200], ms=round((time.time() - t0) * 1000))
        return planner_rule.make_plan(command, objects)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "음료수 병만 빼고 다 왼쪽에 넣어"
    scene = [{"id": 0, "name": "vita500", "x": 180, "y": 20, "h": 123, "defect": "none"},
             {"id": 1, "name": "battery", "x": 220, "y": -40, "h": 14, "defect": "none"},
             {"id": 2, "name": "eraser", "x": 200, "y": 60, "h": 12, "defect": "dent"}]
    info = {}
    plan = make_plan(cmd, scene, info=info)
    print(json.dumps(plan, ensure_ascii=False))
    print(info)
