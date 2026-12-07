# -*- coding: utf-8 -*-
"""카메라 영상 + 상태를 브라우저로 보내는 MJPEG 웹 서버 (USB-Camera/custom/detect_web.py 와 같은 방식)

    web = WebView(port=8082)           # http://<젯슨IP>:8082
    web.update(img_bgr, {"상태": "촬영 중"})
    web.log("문자열")                   # 오른쪽 로그 창에 한 줄 추가
    TeeStdout(web) 를 sys.stdout 에 끼우면 print 출력이 그대로 웹 로그에도 나온다.

카메라는 한 프로세스만 열 수 있으므로, 카메라를 연 프로그램 안에서 이 서버를 같이 띄운다.
Python 3.6 / OpenCV 3.2 에서 동작 (표준 라이브러리 http.server 만 사용).
"""
import collections
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from socketserver import ThreadingMixIn

import cv2

PAGE = """<!doctype html><html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>__TITLE__</title>
<style>body{margin:0;background:#111;color:#eee;font-family:sans-serif;display:flex;flex-wrap:wrap;gap:16px;padding:16px}
#v{max-width:100%;border:2px solid #333;background:#000}#p{min-width:280px;flex:1;max-width:520px;font-size:14px}
td{padding:2px 8px;vertical-align:top}td:first-child{opacity:.75;white-space:nowrap}
#log{background:#000;border:1px solid #333;padding:6px;height:260px;overflow-y:auto;font:12px monospace;white-space:pre-wrap}
small{opacity:.7}</style></head><body>
<img id="v" src="/stream" width="640" height="480">
<div id="p"><b>__TITLE__</b><table id="s"></table><div style="margin-top:10px"><b>로그</b></div><div id="log"></div>
<p><small>__NOTE__</small></p></div>
<script>
let nlog=0;
async function tick(){try{const r=await (await fetch('/stats')).json();
document.getElementById('s').innerHTML=Object.entries(r.stats).map(e=>'<tr><td>'+e[0]+'</td><td>'+e[1]+'</td></tr>').join('');
if(r.log.length!==nlog){const L=document.getElementById('log');L.textContent=r.log.join('\\n');L.scrollTop=L.scrollHeight;nlog=r.log.length;}
}catch(e){document.getElementById('s').innerHTML='<tr><td>서버 연결 끊김</td></tr>';}}
setInterval(tick,700);tick();
</script></body></html>"""


class _Server(ThreadingMixIn, HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class WebView(object):
    def __init__(self, port=8082, host="0.0.0.0", title="카메라 미리보기", note="", page=None, route=None):
        """page: 직접 만든 HTML (기본 PAGE 대신).  route(method, path, body) -> (code, ctype, bytes) 또는 None
        (None 이면 기본 처리). capture_web.py 가 버튼 · 갤러리용으로 쓴다"""
        self.route = route
        self.cond = threading.Condition()
        self.jpeg, self.seq = None, 0
        self.stats = collections.OrderedDict()
        self.lines = collections.deque(maxlen=200)
        self.clients = 0
        self.page = (page or PAGE).replace("__TITLE__", title).replace("__NOTE__", note).encode("utf-8")
        try:
            self.server = _Server((host, port), self._handler())
        except OSError as e:
            who = ""
            try:
                import subprocess
                out = subprocess.check_output("ss -ltnp 2>/dev/null | grep ':%d '" % port, shell=True).decode()
                import re
                pids = sorted(set(re.findall(r"pid=(\d+)", out)))
                for pid in pids:
                    with open("/proc/%s/cmdline" % pid, "rb") as f:
                        who += "\n  사용 중: PID %s  %s" % (pid, f.read().replace(b"\0", b" ").decode().strip())
                if pids:
                    who += "\n  종료: kill %s   (live_web.py 면: pkill -f live_web.py)" % " ".join(pids)
            except Exception:
                who = "\n  확인: ss -ltnp | grep %d" % port
            sys.exit("[오류] 포트 %d 를 열 수 없음 (%s)%s\n  또는 다른 포트로: --port / --web-port 8083"
                     % (port, e, who))
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.url = "http://%s:%d" % (host if host != "0.0.0.0" else "<젯슨IP>", port)

    # ------------------------------------------------------------ 갱신
    def update(self, img, stats=None, replace=True):
        """영상 갱신. stats 를 주면 표를 그 내용으로 바꾼다 (replace=False 면 덧붙임)"""
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
        with self.cond:
            if ok:
                self.jpeg = buf.tobytes()
                self.seq += 1
            if stats is not None:
                if replace:
                    self.stats = collections.OrderedDict(stats)
                else:
                    self.stats.update(stats)
            self.cond.notify_all()

    def set(self, **kw):
        with self.cond:
            self.stats.update(kw)

    def log(self, text):
        with self.cond:
            for l in str(text).splitlines():
                if l.strip():
                    self.lines.append(time.strftime("%H:%M:%S ") + l)

    def close(self):
        self.server.shutdown()
        self.server.server_close()

    # ------------------------------------------------------------ HTTP
    def _wait(self, last, timeout=1.0):
        with self.cond:
            if self.seq == last:
                self.cond.wait(timeout)
            return self.seq, self.jpeg

    def _handler(self):
        view = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, body, ctype):
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                self.wfile.write(body)

            def _route(self, method, body=b""):
                if view.route is None:
                    return False
                try:
                    r = view.route(method, self.path, body)
                except Exception as e:                     # 처리 중 오류는 500 으로
                    r = (500, "text/plain; charset=utf-8", ("오류: %s" % e).encode("utf-8"))
                if r is None:
                    return False
                code, ctype, data = r
                if code == 200:
                    self._send(data, ctype)
                else:
                    self.send_response(code)
                    self.send_header("Content-Type", ctype)
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                return True

            def do_POST(self):
                n = int(self.headers.get("Content-Length") or 0)
                body = self.rfile.read(n) if n else b""
                if not self._route("POST", body):
                    self.send_error(404)

            def do_GET(self):
                if self._route("GET"):
                    return
                if self.path == "/stream":
                    self.send_response(200)
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()
                    last = -1
                    view.clients += 1
                    try:
                        while True:
                            last, jpg = view._wait(last)
                            if jpg:
                                self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n")
                                self.wfile.write(("Content-Length: %d\r\n\r\n" % len(jpg)).encode())
                                self.wfile.write(jpg + b"\r\n")
                    except (BrokenPipeError, ConnectionResetError):
                        pass
                    finally:
                        view.clients -= 1
                elif self.path == "/stats":
                    with view.cond:
                        body = json.dumps({"stats": view.stats, "log": list(view.lines)},
                                          ensure_ascii=False).encode("utf-8")
                    self._send(body, "application/json; charset=utf-8")
                elif self.path in ("/", "/index.html"):
                    self._send(view.page, "text/html; charset=utf-8")
                elif self.path == "/snapshot.jpg":
                    with view.cond:
                        jpg = view.jpeg
                    if jpg:
                        self._send(jpg, "image/jpeg")
                    else:
                        self.send_error(503)
                else:
                    self.send_error(404)
        return H


class TeeStdout(object):
    """print 출력을 터미널과 웹 로그 양쪽에"""

    def __init__(self, web, stream=None):
        self.web, self.stream, self.buf = web, stream or sys.stdout, ""

    def write(self, s):
        self.stream.write(s)
        self.buf += s
        while "\n" in self.buf:
            line, self.buf = self.buf.split("\n", 1)
            self.web.log(line)

    def flush(self):
        self.stream.flush()

    def __getattr__(self, k):
        return getattr(self.stream, k)
