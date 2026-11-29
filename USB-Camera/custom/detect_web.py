#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""USB 카메라 + TensorRT YOLOv8 검출 영상을 브라우저로 (capture_web.py 와 같은 MJPEG 방식)

실행 (젯슨):  python3 detect_web.py                 # 0.0.0.0:8081 (같은 네트워크 어디서나 접속)
노트북:       브라우저에서 http://<젯슨IP>:8081   (실행 시 접속 주소가 출력됨, SSH 터널 불필요)
젯슨에서만:   python3 detect_web.py --host 127.0.0.1   (외부 접속 차단, 예전 방식)

기본 모델: models/yolo11n_set_v7b_fp16.engine + models/data_set_v7b.yaml  (Roboflow set v7 재학습, 2026-11-26)
직전 모델: python3 detect_web.py --engine models/yolo11n_set_v4_1126_fp16.engine --yaml models/data_set_v4_1126.yaml
이전 모델: python3 detect_web.py --engine models/yolo11n_set_v4_fp16.engine --yaml models/data_set_v4.yaml
          (YOLO11n, Roboflow set v4 7클래스: Vita 500, battery, cube, defective item, eraser, paper cup, table tennis ball)
다른 모델: python3 detect_web.py --engine models/best_100_fp16.engine --yaml models/data_best100.yaml

- 인증이 없는 공개 서버이므로 같은 Wi-Fi/LAN 의 누구나 영상을 볼 수 있음. 공용 네트워크에서는 --host 127.0.0.1 사용.

- 카메라는 이 프로세스의 캡처 스레드 한 곳에서만 연다 (사용 중이면 프로세스와 종료 방법 출력).
- 파이프라인 FPS = '새 카메라 프레임'이 캡처→전처리→추론→후처리→박스 그리기까지 끝난 횟수 / 초
  (같은 프레임을 두 번 처리하지 않음. trtexec 엔진 단독 벤치마크와 다른 값)
"""
import argparse
import collections
import json
import os
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from socketserver import ThreadingMixIn

import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import capture_dataset as cd  # noqa: E402  (카메라 열기 + 사용 중 프로세스 안내 재사용)
from trt_yolo import TrtYolo, draw, class_colors, DEFAULT_ENGINE, DEFAULT_YAML  # noqa: E402
import v4l2_ctl  # noqa: E402  (카메라 프레임 속도 유지 설정)

# 이 웹 미리보기의 기본 모델 (trt_yolo.py 의 DEFAULT_ENGINE/DEFAULT_YAML 은 다른 스크립트용으로 그대로 둠)
MODEL_ENGINE = os.path.join(HERE, "models", "yolo11n_set_v7b_fp16.engine")   # set v7 재학습 모델 (2026-11-26)
MODEL_YAML = os.path.join(HERE, "models", "data_set_v7b.yaml")
MODEL_BENCH = "trtexec 19.4 qps, GPU 51.0 ms"     # 2026-11-26 이 Nano 에서 yolo11n_set_v7 엔진 빌드 시 측정

# 클래스 색이 cvat_labels.json 에 없을 때 쓸 구분 색 (BGR)
PALETTE = [(0, 200, 255), (255, 128, 0), (0, 200, 0), (0, 0, 255),
           (255, 0, 255), (255, 255, 0), (128, 128, 255), (0, 128, 255)]


def pick_colors(names):
    """cvat_labels.json 색을 우선 쓰고, 없는 클래스(기본 초록)는 클래스별로 다른 색 배정"""
    cols = class_colors(names)
    return [c if c != (0, 255, 0) else PALETTE[i % len(PALETTE)] for i, c in enumerate(cols)]


class Grabber(threading.Thread):
    """카메라를 여는 유일한 곳. 최신 프레임 + 번호(seq) 유지.

    자동 복구: 이 USB 카메라는 자동 노출이 고른 노출 시간이 곧 프레임 간격이라
    가끔 16.7 -> 7.7 fps 같은 저속 상태로 떨어지고, 다시 열 때까지 그대로 머문다.
    low_secs 동안 카메라 FPS 가 low_fps 미만이면 (이 스레드 안에서) 카메라를 닫고 다시 연다.
    """

    def __init__(self, cap, reopen_fn=None, low_fps=12.0, low_secs=4.0, cooldown=10.0, simulate_slow_after=0):
        threading.Thread.__init__(self, daemon=True)
        self.cap = cap
        self.reopen_fn = reopen_fn
        self.low_fps, self.low_secs, self.cooldown = low_fps, low_secs, cooldown
        self.simulate_slow_after = simulate_slow_after
        self.cond = threading.Condition()
        self.frame, self.seq, self.t = None, 0, 0.0
        self.running = True
        self.cam_times = collections.deque(maxlen=60)
        self.win = collections.deque(maxlen=200)     # 감시용 최근 프레임 시각
        self.reopens = 0

    def _maybe_reopen(self, now):
        if self.reopen_fn is None or now - self.last_open < self.low_secs + 2:
            return
        if now - self.last_reopen_try < self.cooldown:
            return
        n = sum(1 for t in self.win if t >= now - self.low_secs)
        fps = n / self.low_secs
        if fps >= self.low_fps:
            return
        print("{} 카메라 FPS 저하 감지 ({:.1f} fps < {}) -> 카메라 다시 열기".format(
            time.strftime("%H:%M:%S"), fps, self.low_fps), flush=True)
        self.last_reopen_try = now
        try:
            self.cap.release()
            time.sleep(0.3)
            cap = self.reopen_fn()
        except Exception as e:                      # 실패하면 다음 주기에 재시도
            print("  다시 열기 실패:", e, flush=True)
            return
        if cap is not None:
            self.cap = cap
            self.reopens += 1
            self.win.clear()
            self.last_open = time.time()

    def run(self):
        self.last_open = self.last_reopen_try = time.time()
        started = time.time()
        simulated = False
        while self.running:
            if self.simulate_slow_after and not simulated and time.time() - started > self.simulate_slow_after:
                print("{} [시험] 카메라를 일부러 저속으로 (FPS=5 요청)".format(time.strftime("%H:%M:%S")), flush=True)
                self.cap.set(cv2.CAP_PROP_FPS, 5)
                simulated = True
            ok, f = self.cap.read()
            now = time.time()
            if ok:
                with self.cond:
                    self.frame, self.t = f, now
                    self.seq += 1
                    self.cam_times.append(now)
                    self.cond.notify_all()
                self.win.append(now)
            else:
                time.sleep(0.02)
            self._maybe_reopen(now)

    def next_frame(self, last_seq, timeout=2.0):
        """last_seq 보다 새 프레임이 올 때까지 대기"""
        end = time.time() + timeout
        with self.cond:
            while self.seq == last_seq:
                left = end - time.time()
                if left <= 0:
                    return last_seq, None, 0.0
                self.cond.wait(left)
            return self.seq, self.frame, self.t


def rate(dq):
    return (len(dq) - 1) / (dq[-1] - dq[0]) if len(dq) >= 2 and dq[-1] > dq[0] else 0.0


class Pipeline(threading.Thread):
    def __init__(self, grab, det):
        threading.Thread.__init__(self, daemon=True)
        self.grab, self.det = grab, det
        self.colors = pick_colors(det.names)
        self.cond = threading.Condition()
        self.jpeg, self.jseq = None, 0
        self.done_times = collections.deque(maxlen=30)
        self.stats = {}
        self.running = True

    def run(self):
        last = 0
        ema = {}
        while self.running:
            last, frame, t_cap = self.grab.next_frame(last)
            if frame is None:
                continue
            img = frame.copy()
            dets, t = self.det.detect(img)
            draw(img, dets, self.det.names, self.colors)
            now = time.time()
            self.done_times.append(now)            # 새 프레임 1장 처리 완료
            fps = rate(self.done_times)
            for k, v in t.items():
                ema[k] = v if k not in ema else 0.9 * ema[k] + 0.1 * v
            ema["latency_ms"] = (now - t_cap) * 1e3 if "latency_ms" not in ema else \
                0.9 * ema["latency_ms"] + 0.1 * (now - t_cap) * 1e3
            txt = "pipeline FPS {:.1f} | infer {:.0f} ms | det {}".format(fps, ema["infer_ms"], len(dets))
            cv2.rectangle(img, (0, 0), (img.shape[1], 26), (0, 0, 0), -1)
            cv2.putText(img, txt, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 1, cv2.LINE_AA)
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
            with self.cond:
                if ok:
                    self.jpeg = buf.tobytes()
                    self.jseq += 1
                self.stats = {
                    "pipeline_fps": round(fps, 2),
                    "camera_fps": round(rate(self.grab.cam_times), 2),
                    "camera_reopens": self.grab.reopens,
                    "pre_ms": round(ema["pre_ms"], 1), "infer_ms": round(ema["infer_ms"], 1),
                    "post_ms": round(ema["post_ms"], 1), "latency_ms": round(ema["latency_ms"], 1),
                    "frames_done": self.jseq,
                    "detections": [{"class": self.det.names[c], "conf": round(s, 3),
                                    "box": [int(v) for v in b]} for c, s, b in dets],
                }
                self.cond.notify_all()

    def wait_jpeg(self, last, timeout=1.0):
        with self.cond:
            if self.jseq == last:
                self.cond.wait(timeout)
            return self.jseq, self.jpeg


PAGE = """<!doctype html><html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>L1 검출</title>
<style>body{margin:0;background:#111;color:#eee;font-family:sans-serif;display:flex;flex-wrap:wrap;gap:16px;padding:16px}
#v{max-width:100%;border:2px solid #333;background:#000}#p{min-width:260px;flex:1;max-width:420px;font-size:14px}
td{padding:2px 8px}small{opacity:.7}</style></head><body>
<img id="v" src="/stream" width="__W__" height="__H__">
<div id="p"><b>L1 객체 검출 (TensorRT __PREC__)</b><table id="s"></table>
<div id="d" style="margin-top:8px"></div>
<p><small>파이프라인 FPS = 새 카메라 프레임이 캡처→추론→박스 그리기까지 끝난 횟수/초.<br>
trtexec 엔진 단독 벤치마크(__BENCH__)와 다른 값입니다.</small></p></div>
<script>
async function tick(){try{const s=await (await fetch('/stats')).json();
document.getElementById('s').innerHTML=[['파이프라인 FPS',s.pipeline_fps],['카메라 입력 FPS',s.camera_fps],
['전처리 ms',s.pre_ms],['추론 ms',s.infer_ms],['후처리 ms',s.post_ms],['캡처→화면 지연 ms',s.latency_ms],['처리한 프레임',s.frames_done],['카메라 자동 재연결',s.camera_reopens]]
.map(r=>'<tr><td>'+r[0]+'</td><td>'+r[1]+'</td></tr>').join('');
document.getElementById('d').innerHTML='<b>검출 '+s.detections.length+'개</b><br>'+s.detections.map(d=>d.class+' '+d.conf.toFixed(2)).join('<br>');
}catch(e){document.getElementById('d').textContent='서버 연결 끊김';}}
setInterval(tick,1000);tick();
</script></body></html>"""


STREAM_CLIENTS = [0]      # 현재 /stream 접속 수 (로그용)


def make_handler(pipe, page):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            if self.path == "/stream":
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                last = -1
                STREAM_CLIENTS[0] += 1
                try:
                    while True:
                        last, jpg = pipe.wait_jpeg(last)
                        if jpg:
                            self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n")
                            self.wfile.write(b"Content-Length: %d\r\n\r\n" % len(jpg))
                            self.wfile.write(jpg + b"\r\n")
                except (BrokenPipeError, ConnectionResetError):
                    pass
                finally:
                    STREAM_CLIENTS[0] -= 1
            elif self.path == "/stats":
                with pipe.cond:
                    body = json.dumps(pipe.stats, ensure_ascii=False).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path in ("/", "/index.html"):
                body = page.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_error(404)
    return H


class Server(ThreadingMixIn, HTTPServer):
    daemon_threads = True
    allow_reuse_address = True      # 재시작 직후 'Address already in use' 방지


def lan_ips():
    """노트북에서 접속할 수 있는 이 장치의 IPv4 주소들 (docker/loopback 제외)"""
    ips = []
    try:
        out = subprocess.check_output(["hostname", "-I"], universal_newlines=True, timeout=2)
        ips = [ip for ip in out.split() if "." in ip and not ip.startswith(("127.", "172.17."))]
    except Exception:
        pass
    if not ips:
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.connect(("8.8.8.8", 80))              # 실제 전송 없음, 기본 경로의 IP만 확인
            ips = [s.getsockname()[0]]
            s.close()
        except OSError:
            pass
    return ips


def print_urls(host, port):
    if host in ("0.0.0.0", ""):
        ips = lan_ips()
        print("노트북 브라우저에서 접속:", flush=True)
        for ip in ips or ["<젯슨IP>"]:
            print("    http://{}:{}".format(ip, port), flush=True)
        print("  (안 열리면 같은 네트워크인지, 방화벽 확인: sudo ufw status -> sudo ufw allow {}/tcp)".format(port),
              flush=True)
    else:
        print("접속: http://{}:{}".format(host, port), flush=True)
        if host.startswith("127."):
            print("  (127.0.0.1 은 젯슨 자신만 접속 가능. 노트북에서 바로 보려면 --host 0.0.0.0)", flush=True)


def main():
    ap = argparse.ArgumentParser(description="TensorRT YOLOv8 검출 웹 미리보기")
    ap.add_argument("--engine", default=MODEL_ENGINE, help="TensorRT 엔진 (기본: YOLO11n set v4 7클래스)")
    ap.add_argument("--yaml", default=MODEL_YAML, help="엔진과 짝이 맞는 클래스 목록")
    ap.add_argument("--conf", type=float, default=0.75,
                    help="이 신뢰도 미만 검출은 버림 (기본 0.75: 나무 바닥을 cube 로 오검출하는 것 방지)")
    ap.add_argument("--iou", type=float, default=0.45)
    ap.add_argument("--cam", type=int, default=0)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--port", type=int, default=8081)
    ap.add_argument("--host", default="0.0.0.0",
                    help="0.0.0.0 = 같은 네트워크의 노트북에서 바로 접속 (기본), 127.0.0.1 = 젯슨에서만")
    ap.add_argument("--prec", default="FP16", help="화면 표시용 정밀도 문구")
    ap.add_argument("--bench", default=MODEL_BENCH, help="화면 표시용 trtexec 수치")
    ap.add_argument("--no-keep-fps", dest="keep_fps", action="store_false",
                    help="exposure_auto_priority 를 바꾸지 않음 (어두우면 카메라 FPS 가 떨어질 수 있음)")
    ap.add_argument("--low-fps", type=float, default=12.0,
                    help="카메라 FPS 가 이 값 미만으로 4초 넘게 지속되면 카메라를 다시 엶 (0=끔)")
    ap.add_argument("--simulate-slow-after", type=float, default=0,
                    help="[시험용] N초 뒤 카메라를 일부러 저속으로 만들어 자동 복구 확인")
    a = ap.parse_args()

    try:
        server = Server((a.host, a.port), None)
    except OSError as e:
        sys.exit("[오류] 포트 {} 를 열 수 없습니다 ({}). 확인: ss -ltnp | grep {}".format(a.port, e, a.port))
    det = TrtYolo(a.engine, a.yaml, a.conf, a.iou)
    print("엔진 로드: {}  입력 {} {}  출력 {} {}".format(a.engine, det.in_info["name"], det.in_info["shape"],
                                                   det.out_info["name"], det.out_info["shape"]))
    print("클래스:", det.names)
    def pre_open():
        # 카메라가 노출을 늘리려 프레임 속도를 낮추지 않게 요청 (1 -> 0). 영상 시작 '전'에 설정.
        # 이 카메라 펌웨어는 완전히 따르지 않음 -> 아래 Grabber 자동 복구가 실제 대책.
        # (컨트롤 ioctl 만 잠깐 여는 것이고, 영상 캡처는 Grabber 쪽 한 곳에서만 연다)
        if not a.keep_fps:
            return
        try:
            v = v4l2_ctl.set_control("exposure_auto_priority", 0, "/dev/video{}".format(a.cam))
            print("카메라 exposure_auto_priority = {} (카메라 열기 전 설정)".format("지원 안 함" if v is None else v),
                  flush=True)
        except OSError as e:
            print("카메라 컨트롤 설정 실패 (계속 진행):", e, flush=True)

    def reopen():
        pre_open()
        c = cv2.VideoCapture(a.cam)
        c.set(cv2.CAP_PROP_FRAME_WIDTH, a.width)
        c.set(cv2.CAP_PROP_FRAME_HEIGHT, a.height)
        if not c.isOpened():
            c.release()
            raise RuntimeError("카메라 열기 실패")
        return c

    pre_open()
    cap = cd.open_camera(a.cam, a.width, a.height)        # 사용 중이면 PID/종료 방법 출력 후 종료
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    grab = Grabber(cap, reopen if a.low_fps > 0 else None, low_fps=a.low_fps,
                   simulate_slow_after=a.simulate_slow_after)
    grab.start()
    pipe = Pipeline(grab, det)
    pipe.start()
    page = (PAGE.replace("__W__", str(w)).replace("__H__", str(h))
            .replace("__PREC__", a.prec).replace("__BENCH__", a.bench))
    server.RequestHandlerClass = make_handler(pipe, page)

    def stat_logger():
        """10초마다 FPS/클라이언트 수를 로그에 남김 (FPS 가 떨어지는 시점 추적용)"""
        while True:
            time.sleep(10)
            with pipe.cond:
                s = dict(pipe.stats)
            print("{} pipeline_fps={} camera_fps={} infer_ms={} clients={} reopens={}".format(
                time.strftime("%H:%M:%S"), s.get("pipeline_fps"), s.get("camera_fps"), s.get("infer_ms"),
                STREAM_CLIENTS[0], s.get("camera_reopens")), flush=True)
    threading.Thread(target=stat_logger, daemon=True).start()
    print("카메라 {}x{} 열림. 서버 대기: {}:{}  (Ctrl+C 로 종료)".format(w, h, a.host, a.port), flush=True)
    print_urls(a.host, a.port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print()
    finally:
        pipe.running = grab.running = False
        pipe.join(timeout=3)
        grab.join(timeout=2)
        grab.cap.release()
        det.close()
        server.server_close()


if __name__ == "__main__":
    main()
