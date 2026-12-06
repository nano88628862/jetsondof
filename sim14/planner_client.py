# -*- coding: utf-8 -*-
"""원격 계획기: 계획 서버(planner_server.py, 키가 있는 노트북)에 묻고, 안 되면 규칙 계획기로 (대체 경로)

    from planner_client import RemotePlanner
    planner = RemotePlanner("http://192.168.0.63:8100")
    plan = planner(command, objects)        # planner_rule.make_plan 과 같은 모양
    planner.last                            # {"source": "gemini" | "rule" | "rule(서버 없음)", "ms": ...}

서버가 답하지 않거나 (timeout 초) 오류면 바로 규칙 계획기를 쓴다 -> 대회장 네트워크가 끊겨도 멈추지 않는다.
표준 라이브러리만 쓴다 (Python 3.6 Jetson 에서도 동작).
"""
import json
import time

try:
    from urllib.request import Request, urlopen
except ImportError:                                   # pragma: no cover
    from urllib2 import Request, urlopen

import planner_rule


class RemotePlanner(object):
    def __init__(self, url, timeout=20.0):
        self.url = url.rstrip("/")
        if not self.url.endswith("/plan"):
            self.url += "/plan"
        self.timeout = timeout
        self.last = {}

    def health(self):
        try:
            r = urlopen(self.url[:-len("/plan")] + "/health", timeout=3)
            return json.loads(r.read().decode("utf-8"))
        except Exception as e:
            return {"ok": False, "error": str(e)}

    def __call__(self, command, objects):
        t0 = time.time()
        body = json.dumps({"command": command, "objects": objects}, ensure_ascii=False).encode("utf-8")
        try:
            r = urlopen(Request(self.url, body, {"Content-Type": "application/json"}), timeout=self.timeout)
            out = json.loads(r.read().decode("utf-8"))
            self.last = dict(out.get("info", {}), total_ms=round((time.time() - t0) * 1000))
            return out["plan"]
        except Exception as e:
            self.last = {"source": "rule(서버 없음)", "reason": str(e)[:120], "total_ms": round((time.time() - t0) * 1000)}
            return planner_rule.make_plan(command, objects)
