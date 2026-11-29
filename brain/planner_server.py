"""VLM 계획기 서버 (노트북 = 두뇌). 젯슨이 장면 + 명령을 보내면 VLM 이 JSON 계획을 돌려준다.

실행 (노트북 PowerShell):
    기본: 로컬 Ollama (무료, 인터넷 불필요)
        ollama pull gemma3:4b                      # 한 번만
        py planner_server.py                       # 127.0.0.1:8765
        다른 모델: $env:OLLAMA_MODEL="qwen2.5vl:3b"; py planner_server.py
    클라우드 Claude (유료, API 크레딧 필요):
        py -m pip install -r requirements.txt      # 한 번만
        $env:PLANNER_BACKEND="claude"; py planner_server.py   (ANTHROPIC_API_KEY 는 코드 · GitHub 에 넣지 않는다)

젯슨에서 접속 (방화벽 변경 없이): 노트북에서 역방향 터널을 연다
    ssh -N -R 8765:127.0.0.1:8765 nano8@<젯슨IP>
    -> 젯슨의 run_command.py 가 http://127.0.0.1:8765/plan 으로 부른다

API
    GET  /health
    POST /plan  {"command": str, "objects": [{"id", "name", "x", "y", "conf"}], "boxes": ["left", "right"],
                 "image_jpeg_b64": str (선택), "feedback": str (선택: 직전 계획의 검증 오류)}
         -> {"plan": {"status", "steps", "message"}, "latency_s", "model", "usage", "stop_reason"}
"""
import base64
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from socketserver import ThreadingMixIn

import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
BACKEND = os.environ.get("PLANNER_BACKEND", "ollama")     # ollama (노트북 로컬, 무료) | claude (클라우드, 유료)
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "gemma3:4b")
OLLAMA_TIMEOUT = float(os.environ.get("OLLAMA_TIMEOUT", "180"))   # CPU 만 쓰면 느리다
MODEL = os.environ.get("PLANNER_MODEL", "claude-opus-5-5")
EFFORT = os.environ.get("PLANNER_EFFORT", "low")          # 계획은 짧고 빨라야 한다. 정확도가 부족하면 medium
USE_FALLBACKS = os.environ.get("PLANNER_FALLBACKS", "1") != "0"
PORT = int(os.environ.get("PLANNER_PORT", "8765"))
LOG_DIR = os.path.join(HERE, "log")
SYSTEM = open(os.path.join(HERE, "system_prompt.txt"), encoding="utf-8").read()

if BACKEND == "claude":
    import anthropic
    client = anthropic.Anthropic(timeout=60.0, max_retries=2)   # 키는 환경 변수 / ant 프로필에서
else:
    anthropic = None
_log_lock = threading.Lock()


class _Resp(object):
    """Ollama 응답을 Claude 응답과 같은 모양(model, stop_reason)으로 맞춘 것"""
    def __init__(self, model, stop_reason):
        self.model, self.stop_reason = model, stop_reason


def ollama_plan(content_text, image_b64, schema):
    """Ollama /api/chat: format 에 JSON 스키마를 주면 출력이 스키마로 묶인다 (temperature 0 = 같은 입력에 같은 답)"""
    user = {"role": "user", "content": content_text}
    if image_b64:
        user["images"] = [image_b64]
    body = {"model": OLLAMA_MODEL, "stream": False, "format": schema, "keep_alive": "30m",
            "messages": [{"role": "system", "content": SYSTEM}, user],
            "options": {"temperature": 0, "num_predict": 400}}
    req = urllib.request.Request(OLLAMA_URL + "/api/chat", data=json.dumps(body).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=OLLAMA_TIMEOUT) as r:
            out = json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raise RuntimeError("Ollama 오류 %d: %s (모델 받았는지: ollama pull %s)"
                           % (e.code, e.read().decode("utf-8", "replace")[:200], OLLAMA_MODEL))
    except urllib.error.URLError as e:
        raise RuntimeError("Ollama 에 연결 못 함 (%s). Ollama 가 켜져 있는지 확인: %s" % (OLLAMA_URL, e.reason))
    stop = "max_tokens" if out.get("done_reason") == "length" else "end_turn"
    usage = {"input_tokens": out.get("prompt_eval_count"), "output_tokens": out.get("eval_count")}
    return out["message"]["content"], _Resp(out.get("model", OLLAMA_MODEL), stop), usage


def plan_schema(boxes):
    """출력 형식 제약: status / steps / message. box 는 이번 요청에 있는 박스만"""
    return {
        "type": "object",
        "properties": {
            "status": {"type": "string", "enum": ["ok", "clarify", "refuse"]},
            "steps": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "action": {"type": "string", "enum": ["place", "hold"]},   # hold = 집어 들고 멈춤
                        "object_id": {"type": "integer"},
                        "box": {"type": "string", "enum": list(boxes) + ["none"]},  # hold 일 때 none
                    },
                    "required": ["action", "object_id", "box"],
                    "additionalProperties": False,
                },
            },
            "message": {"type": "string"},
        },
        "required": ["status", "steps", "message"],
        "additionalProperties": False,
    }


def make_plan(req):
    command = str(req.get("command", "")).strip()
    objects = req.get("objects") or []
    boxes = [str(b) for b in (req.get("boxes") or ["left", "right"])]
    scene = json.dumps(objects, ensure_ascii=False, sort_keys=True)
    text = "Scene: %s\nBoxes: %s\nCommand: %s" % (scene, json.dumps(boxes), command)
    if req.get("feedback"):
        text += "\nYour previous plan for this command failed validation: %s\nReturn a corrected plan." % req["feedback"]
    if BACKEND != "claude":
        t0 = time.time()
        txt, resp, usage = ollama_plan(text, req.get("image_jpeg_b64"), plan_schema(boxes))
        dt = time.time() - t0
        if resp.stop_reason == "max_tokens":
            raise RuntimeError("응답이 num_predict 에서 잘림")
        return json.loads(txt), dt, resp, usage, text

    content = []
    if req.get("image_jpeg_b64"):
        content.append({"type": "image",
                        "source": {"type": "base64", "media_type": "image/jpeg", "data": req["image_jpeg_b64"]}})
    content.append({"type": "text", "text": text})

    kwargs = dict(
        model=MODEL,
        max_tokens=16000,
        system=SYSTEM,
        messages=[{"role": "user", "content": content}],
        output_config={"effort": EFFORT, "format": {"type": "json_schema", "schema": plan_schema(boxes)}},
    )
    t0 = time.time()
    if USE_FALLBACKS:     # 정책 거절 시 같은 호출 안에서 대체 모델로 다시 시도
        resp = client.beta.messages.create(betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kwargs)
    else:
        resp = client.messages.create(**kwargs)
    dt = time.time() - t0

    if resp.stop_reason == "refusal":
        plan = {"status": "refuse", "steps": [], "message": "계획기가 이 요청을 처리하지 않았습니다."}
    elif resp.stop_reason == "max_tokens":
        raise RuntimeError("응답이 max_tokens 에서 잘림")
    else:
        txt = next((b.text for b in resp.content if b.type == "text"), "")
        plan = json.loads(txt)
    usage = {"input_tokens": resp.usage.input_tokens, "output_tokens": resp.usage.output_tokens}
    return plan, dt, resp, usage, text


def log_call(req, out, prompt_text):
    os.makedirs(LOG_DIR, exist_ok=True)
    n = int(time.time() * 1000)
    img = None
    if req.get("image_jpeg_b64"):
        img = os.path.join(LOG_DIR, "%d.jpg" % n)
        with open(img, "wb") as f:
            f.write(base64.b64decode(req["image_jpeg_b64"]))
    rec = {"t": time.time(), "command": req.get("command"), "objects": req.get("objects"),
           "boxes": req.get("boxes"), "feedback": req.get("feedback"), "prompt": prompt_text,
           "image": img, **out}
    with _log_lock, open(os.path.join(LOG_DIR, "calls.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _send(self, code, obj):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self._send(200, {"ok": True, "backend": BACKEND,
                             "model": OLLAMA_MODEL if BACKEND != "claude" else MODEL})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        if self.path != "/plan":
            return self._send(404, {"error": "not found"})
        try:
            n = int(self.headers.get("Content-Length", 0))
            req = json.loads(self.rfile.read(n).decode("utf-8"))
        except ValueError:
            return self._send(400, {"error": "JSON 요청이 아님"})
        try:
            plan, dt, resp, usage, prompt_text = make_plan(req)
        except (RuntimeError, ValueError) as e:
            return self._send(500, {"error": str(e)})
        except Exception as e:
            if anthropic is None or not isinstance(e, anthropic.APIError):
                return self._send(500, {"error": "%s: %s" % (type(e).__name__, e)})
            return self._send(*claude_error(e))
        out = {"plan": plan, "latency_s": round(dt, 2), "model": resp.model,
               "stop_reason": resp.stop_reason, "usage": usage}
        log_call(req, out, prompt_text)
        print("[%s] %.1fs  %s -> %s %s" % (time.strftime("%H:%M:%S"), dt, req.get("command"),
                                           plan.get("status"), json.dumps(plan.get("steps"), ensure_ascii=False)),
              flush=True)
        self._send(200, out)


def claude_error(e):
    """Claude API 오류 -> (HTTP 코드, 응답).  구체적인 것부터 검사"""
    if isinstance(e, anthropic.AuthenticationError):
        return 500, {"error": "API 키 인증 실패 (ANTHROPIC_API_KEY 확인)"}
    if isinstance(e, anthropic.RateLimitError):
        return 503, {"error": "API 요청 한도 초과. 잠시 후 다시"}
    if isinstance(e, anthropic.BadRequestError):
        return 500, {"error": "API 요청 오류: %s" % e.message}
    if isinstance(e, anthropic.APIConnectionError):
        return 503, {"error": "인터넷 / API 연결 실패"}
    if isinstance(e, anthropic.APIStatusError):
        return 503, {"error": "API 오류 %d: %s" % (e.status_code, e.message)}
    return 500, {"error": "%s: %s" % (type(e).__name__, e)}


class Server(ThreadingMixIn, HTTPServer):
    daemon_threads = True


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--once":      # 서버 없이 한 번 시험: --once "명령"
        demo = {"command": sys.argv[2] if len(sys.argv) > 2 else "공을 오른쪽에 넣어",
                "objects": [{"id": 0, "name": "table tennis ball", "x": 180, "y": -40, "conf": 0.9},
                            {"id": 1, "name": "battery", "x": 200, "y": 55, "conf": 0.8},
                            {"id": 2, "name": "paper cup", "x": 230, "y": 10, "conf": 0.85}],
                "boxes": ["left", "right"]}
        plan, dt, resp, usage, _ = make_plan(demo)
        print(json.dumps(plan, ensure_ascii=False), "%.1fs" % dt, resp.model, usage)
        sys.exit(0)
    if BACKEND == "claude":
        desc = "Claude %s, effort %s, fallbacks %s" % (MODEL, EFFORT, "on" if USE_FALLBACKS else "off")
    else:
        desc = "Ollama %s @ %s" % (OLLAMA_MODEL, OLLAMA_URL)
    print("계획기 서버: http://127.0.0.1:%d  (%s)" % (PORT, desc), flush=True)
    Server(("127.0.0.1", PORT), Handler).serve_forever()
