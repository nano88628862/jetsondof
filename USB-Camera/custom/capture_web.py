#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""브라우저 미리보기 + 클래스 선택 + '한 장 저장' (카메라는 이 프로세스 하나만 엽니다)

~/cam_stream.py 의 MJPEG 미리보기 방식을 그대로 쓰고, 저장은 capture_dataset.py 와 같은 규칙:
  - 미리보기에 쓰는 바로 그 카메라 프레임의 '원본'(박스/글씨 없음)을 JPEG 95 로 저장
  - <이 폴더>/raw_images/<클래스>/<클래스>[_태그]_<YYYYmmdd_HHMMSS_밀리초>.jpg, 덮어쓰기 없음
  - obj.names 순서가 팀 기준과 다르면 실행 거부

실행 (젯슨):   python3 capture_web.py            # 0.0.0.0:8080 -> 같은 네트워크의 노트북에서 바로 접속
노트북:        http://<젯슨IP>:8080   (예: http://192.168.35.70:8080, 실행하면 주소를 출력함)
젯슨 내부에서만 열려면:  python3 capture_web.py --host 127.0.0.1
               노트북에서  ssh -N -L 8080:127.0.0.1:8080 nano8@<젯슨IP>  후  http://localhost:8080
키보드(브라우저): 0~6 클래스 선택, Space/Enter 한 장 저장
"""
import argparse
import json
import os
import socket
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from socketserver import ThreadingMixIn

import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import capture_dataset as cd  # noqa: E402  (클래스 확인/저장/카메라 열기 재사용)


class Camera(threading.Thread):
    """카메라를 여는 유일한 곳. 최신 원본 프레임과 미리보기 JPEG 를 함께 보관."""

    def __init__(self, cap):
        threading.Thread.__init__(self, daemon=True)
        self.cap = cap
        self.cond = threading.Condition()
        self.frame = None       # 원본 BGR 프레임 (저장용)
        self.jpeg = None        # 같은 프레임의 미리보기 JPEG (스트림용)
        self.seq = 0
        self.saved_seq = -1
        self.running = True

    def run(self):
        while self.running:
            ok, f = self.cap.read()
            if not ok:
                time.sleep(0.05)
                continue
            ok, buf = cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 80])
            with self.cond:
                self.frame = f
                if ok:
                    self.jpeg = buf.tobytes()
                self.seq += 1
                self.cond.notify_all()

    def wait_jpeg(self, last_seq, timeout=1.0):
        with self.cond:
            if self.seq == last_seq:
                self.cond.wait(timeout)
            return self.seq, self.jpeg

    def take_new_frame(self, timeout=2.0):
        """직전에 저장한 것과 다른 최신 원본 프레임 (연타해도 같은 프레임 중복 저장 안 함)"""
        end = time.time() + timeout
        with self.cond:
            while self.frame is None or self.seq == self.saved_seq:
                left = end - time.time()
                if left <= 0:
                    return None
                self.cond.wait(left)
            self.saved_seq = self.seq
            return self.frame.copy()


PAGE = """<!doctype html><html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>L1 촬영</title>
<style>
body{margin:0;background:#111;color:#eee;font-family:sans-serif;display:flex;flex-wrap:wrap;gap:16px;padding:16px}
#v{max-width:100%;border:2px solid #333;background:#000}
#panel{min-width:280px;flex:1;max-width:420px}
.cls{display:block;width:100%;margin:4px 0;padding:8px;font-size:15px;text-align:left;background:#222;color:#eee;border:1px solid #444;border-radius:6px;cursor:pointer}
.cls.on{background:#1f6feb;border-color:#58a6ff}
.cls span{float:right;opacity:.8}
#save{width:100%;padding:16px;font-size:20px;margin-top:10px;background:#2ea043;color:#fff;border:0;border-radius:8px;cursor:pointer}
#save:disabled{background:#555}
input{width:100%;box-sizing:border-box;padding:6px;margin-top:6px;background:#222;color:#eee;border:1px solid #444;border-radius:4px}
#msg{margin-top:10px;font-size:13px;word-break:break-all;min-height:3em}
small{opacity:.7}
</style></head><body>
<img id="v" src="/stream" width="__W__" height="__H__">
<div id="panel">
<div><b>클래스 선택</b> <small>(키보드 0~6 / YOLO ID)</small></div>
<div id="classes"></div>
<input id="tag" placeholder="파일명 태그 (선택, 예: vita_nocap)">
<button id="save" disabled>한 장 저장 <small>(Space)</small></button>
<div id="msg">클래스를 먼저 고르세요.</div>
<small>저장 폴더: __RAW__/&lt;클래스&gt;/ · 목표 클래스당 __TARGET__장</small>
</div>
<script>
const NAMES = __NAMES__;
let cur = null, busy = false;
const box = document.getElementById('classes'), btn = document.getElementById('save'), msg = document.getElementById('msg');
NAMES.forEach((n, i) => {
  const b = document.createElement('button');
  b.className = 'cls'; b.id = 'c' + i;
  b.innerHTML = i + ' &nbsp;' + n + '<span id="n' + i + '">-</span>';
  b.onclick = () => pick(i);
  box.appendChild(b);
});
function pick(i) {
  cur = i;
  NAMES.forEach((_, j) => document.getElementById('c' + j).classList.toggle('on', j === i));
  btn.disabled = false;
  msg.textContent = '선택: ' + NAMES[i] + ' (ID ' + i + ')';
}
function counts(c) { NAMES.forEach((n, i) => { document.getElementById('n' + i).textContent = c[n] + '장'; }); }
async function save() {
  if (cur === null || busy) return;
  busy = true; btn.disabled = true;
  try {
    const r = await fetch('/save', {method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({cls: NAMES[cur], tag: document.getElementById('tag').value})});
    const j = await r.json();
    if (j.ok) { msg.textContent = '저장 ✔ ' + j.path + ' (' + j.width + 'x' + j.height + ')'; counts(j.counts); }
    else msg.textContent = '실패: ' + j.error;
  } catch (e) { msg.textContent = '실패: 서버 연결 끊김 (터널/서버 확인)'; }
  busy = false; btn.disabled = false;
}
btn.onclick = save;
document.addEventListener('keydown', e => {
  if (e.target.tagName === 'INPUT') return;
  if (/^[0-9]$/.test(e.key) && +e.key < NAMES.length) pick(+e.key);
  else if (e.key === ' ' || e.key === 'Enter') { e.preventDefault(); save(); }
});
fetch('/counts').then(r => r.json()).then(counts);
</script></body></html>"""


def make_handler(cam, names, page):
    save_lock = threading.Lock()

    def all_counts():
        return {n: cd.count_images(n) for n in names}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send_json(self, code, obj):
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/stream":
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                last = -1
                try:
                    while True:
                        last, jpg = cam.wait_jpeg(last)
                        if jpg:
                            self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n")
                            self.wfile.write(b"Content-Length: %d\r\n\r\n" % len(jpg))
                            self.wfile.write(jpg + b"\r\n")
                except (BrokenPipeError, ConnectionResetError):
                    pass
            elif self.path == "/counts":
                self.send_json(200, all_counts())
            elif self.path in ("/", "/index.html"):
                body = page.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_error(404)

        def do_POST(self):
            if self.path != "/save":
                self.send_error(404)
                return
            try:
                n = int(self.headers.get("Content-Length", 0))
                req = json.loads(self.rfile.read(n).decode("utf-8") or "{}")
            except ValueError:
                self.send_json(400, {"ok": False, "error": "잘못된 요청"})
                return
            cls = cd.resolve_class(req.get("cls", ""), names)
            if cls is None:
                self.send_json(400, {"ok": False, "error": "알 수 없는 클래스: {}".format(req.get("cls"))})
                return
            with save_lock:
                frame = cam.take_new_frame()
                if frame is None:
                    self.send_json(503, {"ok": False, "error": "2초 동안 새 프레임 없음 (카메라 확인)"})
                    return
                path = cd.save_frame(frame, cls, req.get("tag", ""))
            print("저장: {}  ({}x{})  [{} 누적 {}장]".format(
                path, frame.shape[1], frame.shape[0], cls, cd.count_images(cls)), flush=True)
            self.send_json(200, {"ok": True, "path": path, "width": frame.shape[1],
                                 "height": frame.shape[0], "counts": all_counts()})

    return Handler


class Server(ThreadingMixIn, HTTPServer):
    daemon_threads = True
    allow_reuse_address = True      # 종료 직후 다시 실행해도 '포트 사용 중' 안 나게


def lan_ips():
    """노트북에서 접속할 때 쓸 젯슨 IP 목록 (docker 172.17.x 제외)"""
    ips = []
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))     # UDP 라 실제로 패킷은 안 나감. 기본 경로의 IP 만 얻음
        ips.append(s.getsockname()[0])
        s.close()
    except OSError:
        pass
    try:
        for ip in os.popen("hostname -I 2>/dev/null").read().split():
            if ":" not in ip and not ip.startswith(("127.", "172.17.")) and ip not in ips:
                ips.append(ip)
    except Exception:
        pass
    return ips


def main():
    p = argparse.ArgumentParser(description="브라우저 미리보기 + 클래스별 원본 저장")
    p.add_argument("--cam", type=int, default=0)
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--host", default="0.0.0.0",
                   help="기본 0.0.0.0 = 같은 네트워크의 노트북에서 접속 가능. 127.0.0.1 = 젯슨 내부/SSH 터널만")
    p.add_argument("--raw-dir", default=None,
                   help="저장 폴더 (기본 raw_images). 추가 촬영은 예: raw_images_add1 -> 기존 사진과 분리")
    p.add_argument("--extra", default="background",
                   help="클래스 외 추가 버튼 (쉼표 구분, 기본 background=대상 없음 사진). 빈 값이면 없음")
    args = p.parse_args()

    if args.raw_dir:
        cd.RAW_DIR = args.raw_dir if os.path.isabs(args.raw_dir) else os.path.join(cd.HERE, args.raw_dir)
    names = cd.load_classes()
    extras = [e.strip() for e in args.extra.split(",") if e.strip() and e.strip() not in names]
    names = names + extras      # 버튼/저장 폴더용. YOLO ID 는 obj.names 7개(0~6) 그대로
    try:
        server = Server((args.host, args.port), None)
    except OSError as e:
        sys.exit("[오류] 포트 {} 를 열 수 없습니다 ({}). 이미 실행 중인 서버가 있는지 확인하세요: "
                 "ss -ltnp | grep {}".format(args.port, e, args.port))
    cap = cd.open_camera(args.cam, args.width, args.height)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cam = Camera(cap)
    cam.start()
    page = (PAGE.replace("__NAMES__", json.dumps(names))
            .replace("__RAW__", cd.RAW_DIR).replace("__TARGET__", str(cd.TARGET))
            .replace("__W__", str(w)).replace("__H__", str(h)))
    server.RequestHandlerClass = make_handler(cam, names, page)
    print("카메라 {}x{} 열림. (Ctrl+C 로 종료)".format(w, h))
    if args.host in ("0.0.0.0", ""):
        for ip in lan_ips() or ["<젯슨IP>"]:
            print("노트북 브라우저에서 접속: http://{}:{}".format(ip, args.port))
    else:
        print("서버: http://{}:{}".format(args.host, args.port))
        if args.host.startswith("127."):
            print("노트북에서는 SSH 터널 필요: ssh -N -L {0}:127.0.0.1:{0} nano8@<젯슨IP>  후  http://localhost:{0}"
                  .format(args.port))
    print("저장 폴더: {}".format(cd.RAW_DIR), flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print()
    finally:
        cam.running = False
        cam.join(timeout=2)
        cap.release()
        server.server_close()


if __name__ == "__main__":
    main()
