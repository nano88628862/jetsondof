# -*- coding: utf-8 -*-
"""정책 서버 (노트북): POST /act  {image: JPEG base64, state: 서보 6 개, text: 명령} -> {actions: 8 x 6}

    python policy_server.py --model mini_vla.pt --port 8000

전처리: 가운데 정사각형으로 자르고 96 x 96 (시뮬레이터의 손목 카메라와 같은 크기).
모델이 커져도 구조는 그대로다. ACT · SmolVLA 로 바꾸려면 이 서버의 추론 부분(Policy.act)만 갈아 끼운다.
"""
import argparse
import base64
import io
import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
from PIL import Image

from mini_vla import Policy

POLICY = None


def preprocess(jpeg_bytes, size=96):
    im = Image.open(io.BytesIO(jpeg_bytes)).convert("RGB")
    w, h = im.size
    s = min(w, h)
    im = im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s)).resize((size, size), Image.BILINEAR)
    return np.asarray(im, np.uint8)


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        if self.path != "/act":
            self.send_error(404)
            return
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            t = time.time()
            img = preprocess(base64.b64decode(body["image"]))
            acts = POLICY.act(img, np.asarray(body["state"], np.float32), body["text"])
            out = json.dumps({"actions": np.round(acts, 2).tolist(), "ms": round((time.time() - t) * 1000, 1)})
            self.send_response(200)
        except Exception as e:                   # 잘못된 요청은 400 (클라이언트는 응답이 없으면 정지한다)
            out = json.dumps({"error": str(e)})
            self.send_response(400)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(out.encode())

    def log_message(self, fmt, *args):
        pass


def main():
    global POLICY
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mini_vla.pt")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    POLICY = Policy(a.model)
    print("정책 서버 http://%s:%d/act  (모델 %s)" % (a.host, a.port, a.model))
    ThreadingHTTPServer((a.host, a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
