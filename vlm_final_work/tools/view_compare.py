#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""관측 자세별 실제 카메라 원본 비교 (모터 사용 안 함, 촬영 웹이 꺼져 있어야 함 - 카메라 하나)

  cd ~/project/vlm
  python3 tools/view_compare.py capture LOOK  --expect 90,120,0,0,90
  python3 tools/view_compare.py capture LEFT  --expect 120,110,10,10,90
  python3 tools/view_compare.py capture RIGHT --expect 60,110,10,10,90
  python3 tools/view_compare.py sheet                    # 세 장을 한 화면 (원본 / YOLO + ArUco)
  --set aruco (기본, 보드만) | objects (P 표시 · 비타500) : 저장 폴더 log/view_cmp/<set>/

저장: log/view_cmp/<태그>_raw.jpg (원본, 그림 없음) · <태그>_ann.jpg (YOLO 박스 + ArUco 마커) · <태그>.json
- 서보는 원시 펄스로 '읽기만' 해서 --expect 와 3 도 안인지 확인 (아니면 저장 안 함)
- YOLO: 지금 기본 엔진 (vision.YOLO_ENGINE), conf >= 0.25 모두 기록 (참고용)
- ArUco: 기존 48 마커 보드 (calib_board, DICT_4X4_100, id 50~97) 가 보이는 개수 · id · 보드 좌표 범위 = 실측
"""
import argparse
import glob
import json
import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import observe_poses as OP  # noqa: E402

OUT = os.path.join(HERE, "log", "view_cmp")
ORDER = ["LOOK", "LEFT", "RIGHT"]
NFR = 10                                                 # 안정성 확인 프레임 수


def capture(tag, expect, tol):
    import calib_board as B
    import calib_homography as CH
    import vision as Vi
    ang = OP.Reader(True).read()
    if ang is None or None in ang:
        sys.exit("서보 읽기 실패: %s" % ang)
    err = max(abs(a - b) for a, b in zip(ang, expect))
    print("서보 (원시 펄스, 실측):", ang, "기대", expect, "최대 오차 %.1f도" % err)
    if err > tol:
        sys.exit("[중지] 기대 자세와 %.1f도 차이 - 저장 안 함" % err)
    cap = Vi.open_camera(0)
    img = None
    for _ in range(15):                                   # 노출 안정 + 쌓인 프레임 버리기
        img = Vi.fresh_frame(cap, 2)
    frames = [Vi.fresh_frame(cap, 1) for _ in range(NFR)]   # 프레임별 검출 안정성 (서로 다른 실제 프레임)
    cap.release()
    if img is None:
        sys.exit("카메라 프레임 없음 (촬영 웹 등 다른 프로그램이 카메라를 쓰는지 확인)")
    det = Vi.make_detector("yolo", 0.25)
    dets = det.detect(img)
    det.close()
    marks = CH.detect_aruco(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    board = {m: B.marker_center(m) for m in marks if B.ID0 <= m < B.ID0 + B.ROWS * B.COLS}
    per = {}
    for f in frames:
        if f is None:
            continue
        for m in CH.detect_aruco(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)):
            if B.ID0 <= m < B.ID0 + B.ROWS * B.COLS:
                per[m] = per.get(m, 0) + 1
    nf = sum(1 for f in frames if f is not None)
    stable = sorted(m for m, n in per.items() if n == nf)
    # 분포: 화면 3x3 칸 중 마커 중심이 있는 칸, 마커 모서리 볼록 껍질이 화면에서 차지하는 비율 (나머지 = 외삽 영역)
    H0, W0 = img.shape[:2]
    cells = set()
    allc = []
    for m, c in marks.items():
        if m in board:
            cx, cy = c.mean(0)
            cells.add((int(3 * cy / H0), int(3 * cx / W0)))
            allc.append(c)
    hull_frac = 0.0
    if len(allc) >= 1:
        P = np.vstack(allc).astype(np.float32)
        hull_frac = float(cv2.contourArea(cv2.convexHull(P))) / (W0 * H0)
    complete = sum(1 for m, c in marks.items() if m in board and c.shape == (4, 2) and np.all(np.isfinite(c)))
    if not os.path.isdir(OUT):
        os.makedirs(OUT)
    cv2.imwrite(os.path.join(OUT, tag + "_raw.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    ann = Vi.draw(img, dets)
    for m, c in marks.items():
        cv2.polylines(ann, [c.astype(np.int32).reshape(-1, 1, 2)], True, (255, 0, 255), 2)
        cv2.putText(ann, str(m), tuple(int(v) for v in c.mean(0)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 255), 1)
    cv2.imwrite(os.path.join(OUT, tag + "_ann.jpg"), ann, [cv2.IMWRITE_JPEG_QUALITY, 90])
    xs = [p[0] for p in board.values()]
    ys = [p[1] for p in board.values()]
    rec = dict(tag=tag, expect=expect, servo=ang, servo_err=round(err, 1), engine=Vi.YOLO_ENGINE,
               time=time.strftime("%Y-%m-%dT%H:%M:%S"), size="%dx%d" % (img.shape[1], img.shape[0]),
               yolo=[dict(cls=d.name, conf=round(d.conf, 2), box=[round(v) for v in d.box]) for d in dets],
               aruco_n=len(board), aruco_ids=sorted(board),
               board_seen=dict(x=[min(xs), max(xs)], y=[min(ys), max(ys)]) if board else None,
               board_seen_note="보이는 마커 중심의 보드 좌표 범위 (보드를 기준 위치에 놓았을 때 = 실측)",
               corners_complete=complete, frames=nf, stable_all_frames=len(stable),
               per_marker_hits={str(k): v for k, v in sorted(per.items())},
               image_cells_3x3=len(cells), image_cells=sorted(cells), marker_hull_frac=round(hull_frac, 3),
               extrapolation_frac=round(1 - hull_frac, 3),
               distribution_note="image_cells_3x3 = 화면 9 칸 중 마커가 있는 칸 수, marker_hull_frac = 마커 모서리 볼록 껍질 / 화면 넓이. "
                                 "껍질 밖 화면은 호모그래피 외삽 영역 (오차가 커질 수 있음)")
    json.dump(rec, open(os.path.join(OUT, tag + ".json"), "w"), ensure_ascii=False, indent=1)
    print(json.dumps({k: rec[k] for k in ("servo_err", "aruco_n", "corners_complete", "stable_all_frames", "frames",
                                          "image_cells_3x3", "marker_hull_frac", "board_seen", "yolo")}, ensure_ascii=False))


def sheet(tags=None):
    tiles = []
    for row in ("raw", "ann"):
        r = []
        for tag in (tags or ORDER):
            f = os.path.join(OUT, "%s_%s.jpg" % (tag, row))
            im = cv2.imread(f) if os.path.exists(f) else np.zeros((480, 640, 3), np.uint8)
            im = cv2.resize(im, (480, 360))
            j = os.path.join(OUT, tag + ".json")
            m = json.load(open(j)) if os.path.exists(j) else {}
            cv2.rectangle(im, (0, 0), (480, 40 if row == "ann" else 22), (0, 0, 0), -1)
            title = "%s %s" % (tag, [int(round(v)) for v in m.get("servo", [])]) if m else tag + " (none)"
            cv2.putText(im, title + ("  RAW" if row == "raw" else "  YOLO+ArUco"), (5, 16),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            if row == "ann" and m:
                y = ", ".join("%s %.2f" % (d["cls"], d["conf"]) for d in m["yolo"])[:60] or "-"
                bs = m.get("board_seen")
                cv2.putText(im, "ArUco %d  %s" % (m["aruco_n"], ("x%d-%d y%d-%d" % (bs["x"][0], bs["x"][1], bs["y"][0], bs["y"][1])) if bs else ""),
                            (5, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 0, 255), 1)
                cv2.rectangle(im, (0, 340), (480, 360), (0, 0, 0), -1)
                cv2.putText(im, y, (5, 355), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1)
            r.append(im)
        tiles.append(np.hstack(r))
    out = os.path.join(OUT, "sheet.jpg")
    cv2.imwrite(out, np.vstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("capture", "sheet"))
    ap.add_argument("tag", nargs="?")
    ap.add_argument("--expect", default=None)
    ap.add_argument("--tol", type=float, default=3.0)
    ap.add_argument("--tags", default=None, help="sheet 에 넣을 태그 (쉼표)")
    ap.add_argument("--set", default="aruco", choices=("aruco", "objects"), help="시험 묶음 (저장 폴더 분리)")
    ap.add_argument("--scene", default=None, help="물체 배치 이름 (예: S1). objects 시험에서 배치마다 하위 폴더")
    ap.add_argument("--note", default="", help="배치 메모 (물체 종류 · 위치 · 방향, 사람이 기록)")
    a = ap.parse_args()
    global OUT
    OUT = os.path.join(OUT, a.set)
    if a.scene:
        if not all(ch.isalnum() or ch in "_-" for ch in a.scene):
            sys.exit("--scene 은 영문 · 숫자 · _ · - 만")
        OUT = os.path.join(OUT, a.scene)
    if a.cmd == "sheet":
        return sheet(a.tags.split(",") if a.tags else None)
    if a.tag not in ORDER + ["LOOK_RET"] or not a.expect:
        sys.exit("capture LOOK|LEFT|RIGHT|LOOK_RET --expect s1,s2,s3,s4,s5")
    capture(a.tag, [float(v) for v in a.expect.split(",")], a.tol)
    if a.note or a.scene:
        j = os.path.join(OUT, a.tag + ".json")
        rec = json.load(open(j))
        rec.update(scene=a.scene, note=a.note)
        json.dump(rec, open(j, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
