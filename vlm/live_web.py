# -*- coding: utf-8 -*-
"""카메라 실시간 화면 + YOLO 검출 + 물체 배치 안내를 웹으로 (팔은 기본으로 움직이지 않음)

auto_capture.py 를 돌리기 전에 물체를 어디에 놓아야 5 시점 촬영이 되는지 보면서 맞추는 용도.
    - 실시간 카메라 영상, YOLO bbox
    - 관측 자세(LOOK) 기준으로 추정한 물체 중심 좌표 · 베이스에서 거리 · 크기
    - 반구 5 시점 중 갈 수 있는 개수와 안내 ('조금 더 멀리' 등)

실행 (젯슨, ~/project/vlm)
    python3 live_web.py                    # http://<젯슨IP>:8082  (예: http://192.168.35.70:8082)
    python3 live_web.py --look             # 팔을 먼저 LOOK 자세로 (그리퍼 닫힘) -> 위치 추정이 맞으려면 필요
    python3 live_web.py --obj-h 128        # 물체 높이 지정 (비타500 등)
    python3 live_web.py --host 127.0.0.1   # 외부 접속 막고 ssh 터널로만:
                                           #   ssh -N -L 8082:127.0.0.1:8082 nano8@<젯슨IP>  ->  http://localhost:8082
카메라는 한 프로세스만 열 수 있다. auto_capture.py / detect_web.py 와 동시에 실행하지 말 것
(auto_capture.py 는 --web 옵션으로 같은 화면을 띄울 수 있다).
"""
import argparse
import collections
import math
import os
import threading
import time

import cv2
import numpy as np

import auto_capture as AC
import dofbot_kin as K
import view_planner as V
import vision as Vi
from web_view import WebView


class Planner(threading.Thread):
    """5 시점 계획은 Nano CPU 에서 수 초 걸리므로 별도 스레드에서 (영상이 멈추지 않게)"""

    def __init__(self, views, R):
        threading.Thread.__init__(self, daemon=True)
        self.views, self.R = views, R
        self.lock = threading.Lock()
        self.req, self.result = None, None
        self.running = True

    def request(self, C, r_obj):
        with self.lock:
            self.req = (np.array(C, float), r_obj)

    def run(self):
        while self.running:
            with self.lock:
                req, self.req = self.req, None
            if req is None:
                time.sleep(0.1)
                continue
            C, r_obj = req
            t = time.time()
            plans = V.plan_all(C, self.views, self.R, r_obj)
            with self.lock:
                self.result = dict(C=C, n=sum(1 for p in plans if p["plan"]), plans=plans, dt=time.time() - t)


def advice(dist, n):
    if n == 5:
        return "OK - 5 시점 모두 가능. auto_capture.py 실행"
    if dist < 195:
        return "물체를 베이스에서 조금 더 멀리 (권장 200~240 mm)"
    if dist > 250:
        return "물체를 베이스 쪽으로 조금 더 가까이 (권장 200~240 mm)"
    return "정면 가운데 쪽으로 옮기거나 --R 조정"


def main():
    ap = argparse.ArgumentParser(description="카메라 실시간 웹 미리보기 + 물체 배치 안내")
    ap.add_argument("--port", type=int, default=8082)
    ap.add_argument("--host", default="0.0.0.0", help="0.0.0.0 = 같은 네트워크에서 접속 가능")
    ap.add_argument("--cam", type=int, default=0)
    ap.add_argument("--det", choices=("auto", "ssd", "yolo", "onnx"), default="auto")
    ap.add_argument("--yolo-dir", default=None)
    ap.add_argument("--conf", type=float, default=0.5)
    ap.add_argument("--cls", nargs="*", default=None)
    ap.add_argument("--obj-h", type=float, default=None, help="물체 높이 mm (기본: auto_capture.OBJ_H 표)")
    ap.add_argument("--R", type=float, default=V.DEFAULT_R)
    ap.add_argument("--homography", default="H.npy")
    ap.add_argument("--look", action="store_true", help="시작할 때 팔을 LOOK 자세로 이동 (그리퍼 닫힘)")
    ap.add_argument("--no-plan", action="store_true", help="5 시점 가능 여부 계산 안 함")
    a = ap.parse_args()

    web = WebView(a.port, a.host, "카메라 실시간 (DOFBOT 손목)",
                  "위치 추정은 팔이 LOOK 자세 [90,120,0,0,90] 일 때만 맞습니다 (--look). "
                  "/snapshot.jpg 로 현재 화면 저장.")
    Hm = np.load(a.homography) if os.path.exists(a.homography) else None
    det = Vi.make_detector(a.det, a.conf, None, a.yolo_dir)
    import dofbot_arm as arm
    look = [float(v) for v in arm.LOOK]
    if a.look:
        print("LOOK 자세로 이동 (그리퍼 닫힘)")
        arm._send(look + [arm.GRIP_CLOSE], 2000)
    pose0 = AC.look_pose(look)
    cap = Vi.open_camera(a.cam, V.IMG_W, V.IMG_H)
    V.IMG_W, V.IMG_H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    planner = Planner(V.DEFAULT_VIEWS, a.R)
    if not a.no_plan:
        planner.start()
    web.log("검출기 %s, 카메라 %dx%d, 위치 추정 %s" % (det.kind, V.IMG_W, V.IMG_H,
                                                 "H.npy" if Hm is not None else "카메라 모델"))
    print("웹: %s  (Ctrl+C 로 종료)" % web.url)

    times, last_plan, last_C = [], 0.0, None
    try:
        while True:
            ok, img = cap.read()
            if not ok or img is None:
                time.sleep(0.05)
                continue
            now = time.time()
            times = [t for t in times if now - t < 2.0] + [now]
            dets = Vi.filter_dets(det.detect(img), a.cls)
            tgt = max(dets, key=lambda d: d.conf) if dets else None
            vis = Vi.draw(img, dets, tgt, (V.IMG_W / 2.0, V.IMG_H / 2.0))
            st = collections.OrderedDict()
            st.update({"FPS": "%.1f" % (len(times) / 2.0), "검출": ", ".join("%s %.2f" % (d.name, d.conf) for d in dets) or "-",
                  "접속": web.clients})
            if tgt is not None:
                h = a.obj_h or AC.OBJ_H.get(tgt.name, 40.0)
                C, w = AC.locate(tgt, h, Hm, pose0)
                if C is not None:
                    w = min(max(w, 15.0), 150.0)
                    dist = math.hypot(C[0], C[1])
                    st["물체 중심 (mm)"] = "(%.0f, %.0f, %.0f)" % tuple(C)
                    st["베이스에서 거리"] = "%.0f mm" % dist
                    st["폭 / 높이"] = "%.0f / %.0f mm%s" % (w, h, "" if (a.obj_h or tgt.name in AC.OBJ_H) else " (높이 모름: --obj-h)")
                    x1, y1, x2, y2 = tgt.box
                    if x1 <= 2 or y1 <= 2 or x2 >= V.IMG_W - 3 or y2 >= V.IMG_H - 3:
                        st["주의"] = "화면 가장자리에 잘림 -> 추정 부정확"
                    cv2.putText(vis, "d=%.0fmm" % dist, (int(x1), int(min(V.IMG_H - 6, y2 + 18))),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
                    moved = last_C is None or np.linalg.norm(C - last_C) > 8.0
                    if not a.no_plan and (moved or now - last_plan > 5.0) and now - last_plan > 1.0:
                        planner.request(C, (w / 2.0, h))
                        last_plan, last_C = now, C
            res = planner.result
            if res is not None and tgt is not None and last_C is not None                     and np.linalg.norm(res["C"] - last_C) < 1e-6:
                d = math.hypot(res["C"][0], res["C"][1])
                st["5 시점 가능"] = "%d / 5  (%s)" % (res["n"], ", ".join(
                    p["name"] for p in res["plans"] if p["plan"]) or "없음")
                st["안내"] = advice(d, res["n"])
                col = (0, 200, 0) if res["n"] == 5 else (0, 160, 255) if res["n"] else (0, 0, 255)
                cv2.putText(vis, "views %d/5" % res["n"], (8, V.IMG_H - 10), cv2.FONT_HERSHEY_SIMPLEX,
                            0.8, col, 2, cv2.LINE_AA)
            web.update(vis, st)
    except KeyboardInterrupt:
        print()
    finally:
        planner.running = False
        cap.release()
        det.close()
        web.close()


if __name__ == "__main__":
    main()
