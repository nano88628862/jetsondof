#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""비타500 검출 좌표 실측 (카메라만, 모터 없음). 실행 중인 VLA 서버 (command_web, 127.0.0.1:8095) 에 'LOOK 관측 (view 90)' 을
모터 권한 없이 요청한다 (팔이 이미 LOOK 이면 회전 없음, 아니면 서버가 거부). 운영 코드 · 설정은 바꾸지 않는다.

  python3 tools/vita_measure.py --marker 69                 # 비타500 중심을 마커 69 (184, 16.5) 위에 두고
  python3 tools/vita_measure.py --mid 69 77                 # 두 마커 중심의 가운데 (200.5, 16.5)
  python3 tools/vita_measure.py --true 200 16.5             # 직접 잰 좌표
  python3 tools/vita_measure.py --summary                   # 지금까지 기록 표 (log/vita_measure.jsonl)

계산 (같은 검출 bbox 로 두 가지):
  기존   = 서버 값 (bbox 중심 픽셀 -> 물체 높이 절반 64 mm 평면, homography_move.detect_view)
  하단   = bbox 아래 변 가운데 픽셀 -> 바닥 (z=0) 평면 -> 카메라에서 멀어지는 방향으로 병 반지름 R 만큼 (병 바닥 앞쪽 접점 가정)
           이 가정이 맞는지는 실측 오차로 판단한다 (아래 변이 잘렸으면 계산 안 함)
마커판 확인: 같은 LOOK 사진의 ArUco 마커로 마커판이 H.npy 좌표계에서 얼마나 어긋나 놓였는지 (참값 보정에 씀)
"""
from __future__ import print_function

import argparse
import io
import json
import math
import os
import sys
import time

import numpy as np
import requests

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
os.chdir(HERE)
import calib_board as B  # noqa: E402
import dofbot_kin as K  # noqa: E402
import view_planner as V  # noqa: E402
from calib_homography import pix2base  # noqa: E402

URL = "http://127.0.0.1:8095"
OUT = os.path.join(HERE, "log", "vita_measure.jsonl")
H = np.load(os.path.join(HERE, "H.npy"))
CAM = tuple(float(v) for v in V.chain(K.servo_to_q([90.0, 120.0, 0.0, 0.0, 90.0]))["cam"])
W, HH = 640, 480


def state():
    return requests.get(URL + "/api/state", timeout=3).json()


def board_offset():
    """LOOK 사진 (서버 /view/90.jpg) 의 ArUco 마커 -> H.npy 로 바닥 좌표 -> 마커판 공칭 좌표와 차이 (평균 dx, dy, 개수)"""
    try:
        import cv2
        r = requests.get(URL + "/view/90.jpg", timeout=3)
        img = cv2.imdecode(np.frombuffer(r.content, np.uint8), 1)
        ar = cv2.aruco
        dic = ar.getPredefinedDictionary(getattr(ar, B.DICT_NAME))
        corners, ids, _ = ar.detectMarkers(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), dic)
        if ids is None:
            return None
        d = []
        for c, i in zip(corners, ids.flatten()):
            i = int(i)
            if i not in B.CORNERS:
                continue
            u, v = c[0].mean(axis=0)
            x, y = pix2base(H, u, v, 0.0, CAM)
            mx, my = B.marker_center(i)
            d.append((x - mx, y - my))
        if not d:
            return None
        d = np.array(d)
        return dict(dx=round(float(np.median(d[:, 0])), 1), dy=round(float(np.median(d[:, 1])), 1), n=len(d),
                    spread=round(float(np.max(np.hypot(d[:, 0] - np.median(d[:, 0]), d[:, 1] - np.median(d[:, 1])))), 1))
    except Exception as e:
        return dict(error=u"%s: %s" % (type(e).__name__, e))


def bottom_est(box, R):
    x1, y1, x2, y2 = box[:4]
    if y2 >= HH - 2:
        return None, u"아래 변 잘림"
    u, v = (x1 + x2) / 2.0, y2
    px, py = pix2base(H, u, v, 0.0, CAM)
    dx, dy = px - CAM[0], py - CAM[1]
    n = math.hypot(dx, dy) or 1.0
    return (px + R * dx / n, py + R * dy / n), None


def sides(box):
    x1, y1, x2, y2 = box[:4]
    s = [n for n, c in (("left", x1 <= 3), ("top", y1 <= 3), ("right", x2 >= W - 4), ("bottom", y2 >= HH - 4)) if c]
    return s


def measure(truth, R, tag):
    s = state()
    if s.get("busy"):
        sys.exit(u"서버가 작업 중 - 끝난 뒤 다시")
    arm = s.get("arm") or {}
    if arm.get("look") is not True:
        sys.exit(u"팔이 LOOK 이 아님 (%s) - 이 도구는 팔을 움직이지 않습니다. 화면에서 LOOK 복귀 후 다시" % arm)
    r = requests.post(URL + "/api/command", json={"task": "view", "s1": 90}, timeout=5)   # confirm_go 없음 = 모터 권한 없음
    if r.status_code != 202:
        sys.exit(u"관측 요청 거부: %s" % r.text)
    jid = r.json()["job_id"]
    for _ in range(100):
        time.sleep(0.3)
        s = state()
        if not s.get("busy") and (s.get("last") or {}).get("job_id") == jid:
            break
    last = s.get("last") or {}
    if last.get("error"):
        sys.exit(u"관측 실패: %s" % last["error"])
    rec = None
    with io.open(os.path.join(HERE, "log", "multi_view.jsonl"), encoding="utf-8") as f:
        for line in f:
            if '"job_id": %d,' % jid in line or '"job_id": %d}' % jid in line:
                rec = json.loads(line)
    if rec is None:
        sys.exit(u"관측 기록 못 찾음 (job %d)" % jid)
    off = board_offset()
    t_h = (truth[0] + (off or {}).get("dx", 0.0), truth[1] + (off or {}).get("dy", 0.0)) if off and "dx" in off else truth
    vitas = [d for d in rec["dets"] if "vita" in d["name"].lower()]
    print(u"참 위치 (마커판 공칭) (%.1f, %.1f)" % truth + (u" | 마커판 어긋남 dx %+.1f dy %+.1f mm (마커 %d 개, 흩어짐 %.1f) -> H.npy 좌표계 참값 (%.1f, %.1f)" % (
        off["dx"], off["dy"], off["n"], off["spread"], t_h[0], t_h[1]) if off and "dx" in off else u" | 마커판 확인 안 됨 (%s)" % off))
    if not vitas:
        print(u"비타500 검출 없음 (보인 물체: %s)" % [d["name"] for d in rec["dets"]])
    out = []
    for d in vitas:
        b, why = bottom_est(d["box"], R)
        e1 = (d["x"] - t_h[0], d["y"] - t_h[1])
        line = dict(t=time.time(), tag=tag, truth=list(truth), truth_h=[round(t_h[0], 1), round(t_h[1], 1)], board=off,
                    view=d.get("vname") or d.get("view"), label=d["name"], conf=d["conf"], box=[round(v) for v in d["box"]],
                    cut=sides(d["box"]), center_xy=[round(d["x"], 1), round(d["y"], 1)], center_err=[round(e1[0], 1), round(e1[1], 1)],
                    bottom_xy=[round(b[0], 1), round(b[1], 1)] if b else None, R=R,
                    bottom_err=[round(b[0] - t_h[0], 1), round(b[1] - t_h[1], 1)] if b else None, note=why, job=jid)
        import vita_fix as VF                                     # 운영 보정 (vita_fix.json 값, 켜짐 여부와 무관하게 계산)
        vf = VF.compute(d["name"] if VF.is_target(d["name"]) else "Vita 500", d["box"], H, CAM, d["x"], d["y"],
                        cfg=dict(VF.load_cfg(), enabled=True))
        line.update(fix_applied=vf["applied"], fix_xy=[vf["x"], vf["y"]], fix_reason=vf["reason"],
                    fix_err=[round(vf["x"] - t_h[0], 1), round(vf["y"] - t_h[1], 1)])
        out.append(line)
        print(u"  %s %s conf %.2f bbox %s 잘림 %s" % (line["view"], d["name"], d["conf"], line["box"], u"/".join(line["cut"]) or u"없음"))
        print(u"    운영 보정 (vita_fix)         (%.1f, %.1f)  오차 x %+.1f y %+.1f  %s" % (
            vf["x"], vf["y"], line["fix_err"][0], line["fix_err"][1], u"적용" if vf["applied"] else u"미적용: " + vf["reason"]))
        print(u"    기존 (bbox 중심, 64 mm 평면) (%.1f, %.1f)  오차 x %+.1f y %+.1f" % (d["x"], d["y"], e1[0], e1[1]))
        if b:
            print(u"    하단 (bbox 아래 변 + R %.0f)   (%.1f, %.1f)  오차 x %+.1f y %+.1f" % (R, b[0], b[1], b[0] - t_h[0], b[1] - t_h[1]))
        else:
            print(u"    하단: 계산 안 함 (%s)" % why)
    with io.open(OUT, "a", encoding="utf-8") as f:
        for line in out:
            f.write(json.dumps(line, ensure_ascii=False) + u"\n")


def summary():
    if not os.path.exists(OUT):
        sys.exit(u"기록 없음")
    rows = [json.loads(l) for l in io.open(OUT, encoding="utf-8") if l.strip()]
    print(u"%-14s %-15s %5s %-13s %-17s %-22s %s" % (u"참 (H 좌표)", u"잘림", u"conf", u"기존 오차 x,y", u"하단 오차 x,y", u"운영 보정 오차 x,y", u"표시"))
    import vita_fix as VF
    for r in sorted(rows, key=lambda r: r["truth_h"][0]):
        be = r.get("bottom_err")
        vf = VF.compute("Vita 500", r["box"], H, CAM, r["center_xy"][0], r["center_xy"][1], cfg=dict(VF.load_cfg(), enabled=True))
        fe = (vf["x"] - r["truth_h"][0], vf["y"] - r["truth_h"][1])
        print(u"(%5.1f,%5.1f)  %-15s %5.2f  (%+5.1f,%+5.1f)  %-17s (%+5.1f,%+5.1f) %-7s %s" % (
            r["truth_h"][0], r["truth_h"][1], u"/".join(r["cut"]) or u"-", r["conf"], r["center_err"][0], r["center_err"][1],
            (u"(%+5.1f,%+5.1f)" % tuple(be)) if be else u"-", fe[0], fe[1], u"적용" if vf["applied"] else u"미적용", r.get("tag") or u""))


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--marker", type=int)
    g.add_argument("--mid", type=int, nargs=2)
    g.add_argument("--true", type=float, nargs=2)
    g.add_argument("--summary", action="store_true")
    ap.add_argument("--r", type=float, default=23.0, help="병 바닥 반지름 mm (자로 잰 값으로)")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    if a.summary:
        return summary()
    if a.marker is not None:
        truth = B.marker_center(a.marker)
    elif a.mid:
        p, q = B.marker_center(a.mid[0]), B.marker_center(a.mid[1])
        truth = ((p[0] + q[0]) / 2.0, (p[1] + q[1]) / 2.0)
    else:
        truth = tuple(a.true)
    measure(tuple(float(v) for v in truth), a.r, a.tag)


if __name__ == "__main__":
    main()
