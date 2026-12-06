# -*- coding: utf-8 -*-
"""계획 서버: 제미나이 API 키가 있는 노트북에서 실행한다. 키는 이 노트북의 환경변수에만 둔다.

    # Windows PowerShell (키를 가진 작업자 노트북)
    $env:GEMINI_API_KEY = "..."           # 또는 시스템 환경변수로 등록
    python planner_server.py --port 8100

    # 다른 노트북 · Jetson 의 에이전트
    python vla_agent.py "탁구공을 오른쪽에 넣어" --planner-url http://<이 노트북 IP>:8100
    python eval_commands.py --planner-url http://<이 노트북 IP>:8100 --trials 3

POST /plan   {"command": "...", "objects": [장면 JSON]}  ->  {"plan": {...}, "info": {"source": "gemini"|"rule", "ms": ...}}
GET  /health ->  {"ok": true, "gemini": true|false, "model": "..."}
같은 와이파이(LAN) 안에서만 쓴다. 인증이 없으니 공용망에 열지 말 것. 방화벽에서 8100 포트를 열어야 할 수 있다.
표준 라이브러리만 쓴다 (pip 설치 필요 없음).
"""
import argparse
import json
import os
import socket
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import planner_gemini


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, obj):
        out = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def do_GET(self):
        if self.path == "/health":
            self._send(200, {"ok": True, "gemini": bool(os.environ.get("GEMINI_API_KEY")), "model": planner_gemini.MODEL})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        if self.path != "/plan":
            self._send(404, {"error": "not found"})
            return
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))).decode("utf-8"))
            info = {}
            plan = planner_gemini.make_plan(body["command"], body["objects"], info=info)
            print("%s  %-6s %5s ms  %s -> %s %s" % (time.strftime("%H:%M:%S"), info.get("source"), info.get("ms", "-"),
                                                    body["command"][:40], plan.get("status"),
                                                    [(s["object_id"], s["box"]) for s in plan.get("steps", [])]),
                  flush=True)
            if info.get("reason"):
                print("          ", info["reason"], flush=True)
            self._send(200, {"plan": plan, "info": info})
        except Exception as e:
            self._send(400, {"error": str(e)})

    def log_message(self, fmt, *args):
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8100)
    a = ap.parse_args()
    if os.environ.get("GEMINI_API_KEY"):
        print("제미나이 키 확인 (모델 %s)" % planner_gemini.MODEL)
    else:
        print("[주의] GEMINI_API_KEY 가 없다 -> 규칙 계획기로만 답한다")
    try:
        ip = socket.gethostbyname(socket.gethostname())
    except Exception:
        ip = "<이 노트북 IP>"
    print("계획 서버 http://%s:%d/plan   (다른 기기에서는 --planner-url http://%s:%d)" % (a.host, a.port, ip, a.port))
    ThreadingHTTPServer((a.host, a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
