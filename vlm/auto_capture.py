# -*- coding: utf-8 -*-
"""물체 인식 -> 반구 웨이포인트 5 곳 -> 역기구학으로 물체를 바라보며 자동 촬영 -> 배경 분리 + 라벨 저장

흐름
    1. 관측 자세(LOOK)에서 경량 검출기(SSD-MobileNet-v2 / YOLO-nano, TensorRT)로 물체를 찾는다
       (몇 프레임 연속으로 같은 자리에 잡혀야 확정)
    2. bbox 중심 픽셀 -> 베이스 좌표 (H.npy 호모그래피, 없으면 카메라 모델 광선 교차)
       물체 중심 C = (x, y, 물체높이 / 2),  bbox 폭으로 물체 크기(경계구) 추정
    3. view_planner 로 C 중심 반구 위 5 개 시점을 계산하고, 각 시점에서 렌즈가 C 를 보도록 IK
       (서보 범위 · 작업대 · 베이스 · 물체 충돌 검사, 이동 경로도 검사)
    4. 각 시점으로 이동 -> 정지 대기 -> YOLO 추적으로 물체를 화면 가운데에 맞춤 -> 촬영 -> 다시 검출해서 bbox -> GrabCut 배경 분리 -> 저장
    5. LOOK 으로 복귀

저장 구조 (--out, 기본 dataset/)
    images/<이름>.jpg       원본 사진
    masks/<이름>.png        전경 마스크 (0/255)
    fg/<이름>.png           배경 제거 RGBA (투명 배경)
    white/<이름>.jpg        흰 배경 합성
    crops/<이름>.png        물체만 잘라낸 RGBA
    labels/<이름>.txt       YOLO 검출 라벨  "cls cx cy w h"   (0~1 정규화)
    labels_seg/<이름>.txt   YOLO 분할 라벨  "cls x1 y1 x2 y2 ..." (외곽선 다각형)
    meta/<이름>.json        클래스, 시점(요청/달성 az · el · R), 서보 각, 물체 좌표, bbox, 신뢰도 ...
    labels.csv              전체 요약 (한 줄 = 사진 한 장)
    classes.txt             클래스 이름 <-> 번호
    <이름> = <클래스>_<세션시각>_<번호>_<시점이름>   예) cup_20261118_153012_01_front

사용법 (Jetson, 다른 카메라 프로그램은 끌 것)
    python3 auto_capture.py                         # 검출기 자동 선택 (jetson-inference -> YOLO 엔진 -> ONNX)
    python3 auto_capture.py --cls cup bottle        # 특정 클래스만
    python3 auto_capture.py --det yolo              # 팀 YOLO 엔진 (/home/nano8/project/USB-Camera/custom)
    python3 auto_capture.py --no-track              # 시점마다 YOLO 가운데 맞춤 안 함
    python3 auto_capture.py --flip-x                # 추적 방향이 반대로 가면 (yolo_track.py 와 같은 옵션)
    python3 auto_capture.py --det onnx --onnx models/yolov5n.onnx   # jetson 모듈 없이 OpenCV DNN
    python3 auto_capture.py --model-dir models/term # 11 주차 SSD 모델
    python3 auto_capture.py --label my_cup --obj-h 95   # 저장 라벨 · 물체 높이 직접 지정
    python3 auto_capture.py --loop                  # 물체를 바꿔 가며 계속
    python3 auto_capture.py --views "a:0:55,b:20:60,c:-20:60,d:30:65,e:-30:65"   # 5 각도 바꾸기
    python3 auto_capture.py --dry                   # 팔은 안 움직이고 촬영 · 저장만
    python3 auto_capture.py --web                   # 카메라 화면 · 로그를 웹으로 (http://<젯슨IP>:8082)
    (물체 놓을 자리 맞추기: python3 live_web.py --look)
    python3 auto_capture.py --plan-only --obj 220 0 20   # (PC 가능) 계획만 출력
"""
from __future__ import print_function

import argparse
import csv
import datetime
import json
import math
import os
import re
import sys
import time

import numpy as np

import dofbot_kin as K
import view_planner as V

# 물체 높이 (mm). 클래스 이름 -> 높이. 없으면 --obj-h 사용
OBJ_H = {"Vita 500": 128, "defective item": 40, "table tennis ball": 40, "cube": 30,      # YOLO11n set v4
         "paper cup": 56,
         "vita500_capped": 128, "mini_paper_cup": 56, "aa_battery": 14, "box": 50,   # 팀 YOLO 클래스
         "vita500": 128, "paper_cup": 56, "pingpong": 40, "ping_pong_ball": 40, "wood_cube": 30,
         "battery": 14, "eraser": 12, "cup": 95, "bottle": 200, "apple": 75, "orange": 75,
         "banana": 40, "mouse": 40, "cell phone": 10, "remote": 25, "scissors": 15, "book": 30}

ROLL = 90.0          # 서보 5 (손목 회전). 90 = 영상이 똑바로


# ================================================================ 데이터셋 저장
def _safe(name):
    return re.sub(r"[^0-9A-Za-z가-힣_-]+", "_", name.strip()).strip("_") or "object"


def _jsonable(o):
    if isinstance(o, dict):
        return {k: _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return round(float(o), 3)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.ndarray):
        return _jsonable(o.tolist())
    return o


class DatasetWriter(object):
    SUBDIRS = ("images", "masks", "fg", "white", "crops", "labels", "labels_seg", "meta")
    CSV_COLS = ["file", "label", "class_id", "session", "view_idx", "view", "az_req", "el_req",
                "az", "el", "R_mm", "det_conf", "box_source", "x1", "y1", "x2", "y2", "seg_ok",
                "obj_x", "obj_y", "obj_z", "s1", "s2", "s3", "s4", "s5", "tracked", "sharpness", "time"]

    def __init__(self, root):
        self.root = root
        for d in self.SUBDIRS:
            if not os.path.isdir(os.path.join(root, d)):
                os.makedirs(os.path.join(root, d))
        self.cls_path = os.path.join(root, "classes.txt")
        self.classes = []
        if os.path.exists(self.cls_path):
            with open(self.cls_path, encoding="utf-8") as f:
                self.classes = [l.strip() for l in f if l.strip()]
        self.csv_path = os.path.join(root, "labels.csv")

    def class_id(self, label):
        if label not in self.classes:
            self.classes.append(label)
            with open(self.cls_path, "w", encoding="utf-8") as f:
                f.write("\n".join(self.classes) + "\n")
        return self.classes.index(label)

    def _p(self, sub, name, ext):
        return os.path.join(self.root, sub, name + ext)

    def save(self, name, label, img, mask, box, row, meta):
        import cv2
        import vision as Vi
        H, W = img.shape[:2]
        cid = self.class_id(label)
        cv2.imwrite(self._p("images", name, ".jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        seg_ok = mask is not None
        if seg_ok:
            rgba, white, crop = Vi.compose(img, mask)
            cv2.imwrite(self._p("masks", name, ".png"), mask)
            cv2.imwrite(self._p("fg", name, ".png"), rgba)
            cv2.imwrite(self._p("white", name, ".jpg"), white, [cv2.IMWRITE_JPEG_QUALITY, 95])
            if crop is not None and crop.size:
                cv2.imwrite(self._p("crops", name, ".png"), crop)
            box = Vi.mask_bbox(mask) or box               # 마스크가 있으면 bbox 를 더 꼭 맞게
            cs = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]
            if cs:
                c = max(cs, key=cv2.contourArea)
                c = cv2.approxPolyDP(c, 0.003 * cv2.arcLength(c, True), True).reshape(-1, 2)
                if len(c) >= 3:
                    pts = " ".join("%.6f %.6f" % (x / float(W), y / float(H)) for x, y in c)
                    with open(self._p("labels_seg", name, ".txt"), "w") as f:
                        f.write("%d %s\n" % (cid, pts))
        if box is not None:
            x1, y1, x2, y2 = [min(max(v, 0.0), lim) for v, lim in zip(box, (W, H, W, H))]
            with open(self._p("labels", name, ".txt"), "w") as f:
                f.write("%d %.6f %.6f %.6f %.6f\n" % (cid, (x1 + x2) / 2.0 / W, (y1 + y2) / 2.0 / H,
                                                      (x2 - x1) / W, (y2 - y1) / H))
            row.update(x1=x1, y1=y1, x2=x2, y2=y2)
        row.update(file=name + ".jpg", label=label, class_id=cid, seg_ok=int(seg_ok))
        meta.update(file=name + ".jpg", label=label, class_id=cid, seg_ok=seg_ok, bbox=box,
                    image_size=[W, H])
        with open(self._p("meta", name, ".json"), "w", encoding="utf-8") as f:
            json.dump(_jsonable(meta), f, ensure_ascii=False, indent=2)
        new = not os.path.exists(self.csv_path)
        with open(self.csv_path, "a", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=self.CSV_COLS, extrasaction="ignore")
            if new:
                w.writeheader()
            w.writerow({k: (round(v, 2) if isinstance(v, float) else v) for k, v in _jsonable(row).items()})
        return seg_ok


# ================================================================ 팔 이동
class Mover(object):
    """모든 이동은 경로 검사를 거친다. 지나온 자세를 기억해 두었다가 복귀할 때 되짚어 간다."""

    def __init__(self, dry, grip=None):
        import dofbot_arm                    # Arm 드라이버가 없으면 dofbot_arm 이 알아서 DRY-RUN
        self.arm, self.dry = dofbot_arm, dry
        self.grip = float(dofbot_arm.GRIP_CLOSE if grip is None else grip)   # 그리퍼는 닫힌 채 고정
        self.look = [float(v) for v in dofbot_arm.LOOK]
        self.cur = list(self.look)
        self.trail = []                      # LOOK 이후 지나온 자세 (각 구간은 검사 통과)

    def go(self, servo5, t_ms=None):
        """서보 1~5 이동. 6 번(그리퍼)은 매 명령마다 self.grip 으로 고정해서 보낸다"""
        servo5 = [float(v) for v in servo5]
        if self.dry:
            print("  [dry] servo", [int(round(v)) for v in servo5], "grip", int(self.grip))
        else:
            self.arm._send(servo5 + [self.grip], t_ms)
        self.cur = servo5

    def home(self, t_ms=1500):
        """처음 한 번: 현재 자세를 모르므로 바로 LOOK"""
        self.go(self.look, t_ms)
        self.trail = []

    def go_safe(self, servo5, C, r_obj):
        """경로 검사 후 이동. 직선 경로가 위험하면 LOOK 을 거쳐 간다. 못 가면 False"""
        servo5 = [float(v) for v in servo5]
        if V.path_safe(self.cur, servo5, C, r_obj)[0]:
            self.trail.append(list(self.cur))
            self.go(servo5)
            return True
        _, why = V.path_safe(self.look, servo5, C, r_obj)
        if why:
            print("  [건너뜀] 안전한 경로 없음 (%s)" % why)
            return False
        print("  직선 경로 위험 -> LOOK 경유")
        self.back_to_look(C, r_obj)
        self.trail.append(list(self.cur))
        self.go(servo5)
        return True

    def back_to_look(self, C, r_obj):
        if self.cur is None:
            return self.home()
        if V.path_safe(self.cur, self.look, C, r_obj)[0]:
            self.go(self.look)
        else:                                # 검사를 통과했던 길을 거꾸로 되짚는다
            for s5 in reversed(self.trail):
                self.go(s5)
        self.trail = []


# ================================================================ 물체 위치
def look_pose(look):
    return V.chain(K.servo_to_q(look))


def locate(det, obj_h, Hm, pose):
    """bbox -> 물체 중심 베이스 좌표 C (mm) 와 폭 (mm)
    중심 : bbox 중심 픽셀을 높이 obj_h / 2 평면에 투영
    폭   : bbox 의 폭은 '가장 넓게 보이는 높이' 기준이라 가까운 키 큰 물체는 크게 나온다 ->
           아래 변(y2)은 바닥(z = 0), 위 변(y1)은 윗면(z = obj_h) 에서 각각 폭을 재고 작은 값을 쓴다.
           화면 가장자리에 잘린 변은 쓰지 않는다."""
    x1, y1, x2, y2 = det.box
    u, v = det.center

    def to_base(uu, vv, z):
        if Hm is not None:
            from calib_homography import pix2base
            return np.array(pix2base(Hm, uu, vv, z, pose["cam"]))
        p = V.pixel_to_plane(uu, vv, pose, z)
        return None if p is None else p[:2]

    c = to_base(u, v, obj_h / 2.0)
    if c is None:
        return None, None
    widths = []
    for row, z, cut in ((y2, 0.0, y2 >= V.IMG_H - 3), (y1, obj_h, y1 <= 2)):
        if cut:
            continue
        l, r = to_base(x1, row, z), to_base(x2, row, z)
        if l is not None and r is not None:
            widths.append(float(np.linalg.norm(l - r)))
    if not widths:                               # 위아래 둘 다 잘림: 중심 높이 기준
        l, r = to_base(x1, v, obj_h / 2.0), to_base(x2, v, obj_h / 2.0)
        widths = [float(np.linalg.norm(l - r))] if l is not None and r is not None else [50.0]
    return np.array([c[0], c[1], obj_h / 2.0]), min(widths)


def projected_box(C, width, height, pose):
    """검출이 실패했을 때: 물체를 (폭 x 폭 x 높이) 상자로 보고 영상에 투영한 bbox"""
    pts = []
    for dx in (-0.5, 0.5):
        for dy in (-0.5, 0.5):
            for dz in (-0.5, 0.5):
                uv = V.project(np.asarray(C) + [dx * width, dy * width, dz * height], pose)
                if uv is not None:
                    pts.append(uv)
    if len(pts) < 4:
        return None
    pts = np.array(pts)
    x1, y1 = np.clip(pts.min(0), 0, [V.IMG_W - 1, V.IMG_H - 1])
    x2, y2 = np.clip(pts.max(0), 0, [V.IMG_W - 1, V.IMG_H - 1])
    return (x1, y1, x2, y2) if x2 - x1 > 8 and y2 - y1 > 8 else None


def wait_stable(cap, det, classes, n_stable, show, timeout=60.0):
    """LOOK 자세에서 같은 물체가 n 프레임 연속, 거의 같은 자리에 잡힐 때까지"""
    import vision as Vi
    prev, cnt, t0 = None, 0, time.time()
    while time.time() - t0 < timeout:
        img = Vi.fresh_frame(cap, 2)
        if img is None:
            continue
        dets = Vi.filter_dets(det.detect(img), classes)
        tgt = Vi.nearest(dets, prev.center, 40, prev.name) if prev else (max(dets, key=lambda d: d.conf) if dets else None)
        cnt = cnt + 1 if (tgt is not None and prev is not None) else (1 if tgt else 0)
        prev = tgt
        show(Vi.draw(img, dets, tgt))
        if tgt is not None and cnt >= n_stable:
            return tgt, img
    return None, None


# ================================================================ 메인
def track_center(a, cap, det, mover, servo, C, r_obj, target_name, expect, show):
    """YOLO 시각 서보 (yolo_track.py 와 같은 방식): 물체 bbox 중심을 '계획상 예상 픽셀' expect 로.
        좌우 오차 -> 서보 1,  상하 오차 -> 서보 4
    정면 시점은 expect = 화면 가운데. 좌우 시점은 5 자유도 한계 때문에 물체가 일부러 옆에 오도록 계획돼 있으므로
    화면 가운데로 당기면 베이스가 물체 쪽으로 돌아가 시점(방위각)이 사라진다 -> 예상 픽셀로 맞춰
    위치 추정 오차만 보정하고 시점은 유지한다.
    계획 자세에서 +-track_lim 도 이내, 매 단계 충돌 · 가동범위 검사.
    반환: (최종 서보, True=가운데 맞춤 / False=못 맞춤 / None=물체 안 보임)"""
    import vision as Vi
    W, H = V.IMG_W, V.IMG_H
    sx = 1.0 if a.flip_x else -1.0          # 물체가 오른쪽 -> 서보 1 감소 (베이스 오른쪽으로)
    sy = 1.0 if a.flip_y else -1.0          # 물체가 아래쪽 -> 서보 4 감소 (손목 아래로)
    base, s = list(servo), list(servo)
    goal = (W / 2.0, H / 2.0) if a.track_center else tuple(expect)
    prev, miss, seen = expect, 0, False
    for _ in range(a.track_iters):
        img = Vi.fresh_frame(cap, 3)
        if img is None:
            continue
        dets = Vi.filter_dets(det.detect(img), a.cls)
        tgt = Vi.nearest(dets, prev, 0.45 * W, target_name)
        show(Vi.draw(img, dets, tgt, goal))
        if tgt is None:
            miss += 1
            if miss >= 3:
                break
            continue
        miss, seen = 0, True
        u, v = tgt.center
        prev = (u, v)
        ex, ey = (u - goal[0]) / (W / 2.0), (v - goal[1]) / (H / 2.0)
        if abs(ex) < a.deadband and abs(ey) < a.deadband:
            print("  [추적] 목표 픽셀 (%.0f, %.0f) 맞춤  서보1 %+.1f  서보4 %+.1f" % (
                goal[0], goal[1], s[0] - base[0], s[3] - base[3]))
            return s, True
        clamp = lambda x, m: max(-m, min(m, x))
        d1 = clamp(sx * a.kx * ex, a.max_step) if abs(ex) >= a.deadband else 0.0
        d4 = clamp(sy * a.ky * ey, a.max_step) if abs(ey) >= a.deadband else 0.0
        new = list(s)
        new[0] = min(max(s[0] + d1, base[0] - a.track_lim), base[0] + a.track_lim)
        new[3] = min(max(s[3] + d4, base[3] - a.track_lim), base[3] + a.track_lim)
        step = max(abs(n - o) for n, o in zip(new, s))
        if step < 0.5:
            print("  [추적] 보정 한계 (+-%.0f 도) 도달" % a.track_lim)
            break
        ok, why = V.check_pose(K.servo_to_q(new), C, r_obj)
        if ok:
            ok, why = V.path_safe(s, new, C, r_obj)
        if not ok:
            print("  [추적] 보정 취소 (%s)" % why)
            break
        mover.trail.append(list(s))
        mover.go(new, max(150, step / 60.0 * 1000))
        s = new
    if not seen:
        print("  [추적] 물체가 안 보여 계획 자세 그대로 촬영")
        return s, None
    return s, False


def run_session(a, cap, det, writer, mover, Hm, show):
    import vision as Vi
    pose0 = look_pose(mover.look)
    if mover.cur != mover.look:
        mover.home()
    time.sleep(a.settle)

    if a.obj:
        C = np.array(a.obj, float)
        width = a.obj_w or 50.0
        label = a.label or "object"
        target_name, conf0 = a.label, None
        obj_h = a.obj_h or 2.0 * C[2]
    else:
        print("물체 찾는 중... (LOOK 자세)")
        tgt, _ = wait_stable(cap, det, a.cls, a.stable, show)
        if tgt is None:
            print("물체를 찾지 못함")
            return False
        obj_h = a.obj_h or OBJ_H.get(tgt.name, 40.0)
        if not a.obj_h and tgt.name not in OBJ_H:
            print("[주의] '%s' 의 높이를 모름 -> 40 mm 로 가정. 실제 높이를 --obj-h 로 주면 정확해짐" % tgt.name)
        x1, y1, x2, y2 = tgt.box
        if x1 <= 2 or y1 <= 2 or x2 >= V.IMG_W - 3 or y2 >= V.IMG_H - 3:
            print("[주의] 물체가 화면 가장자리에 잘림 -> 위치 · 크기 추정이 부정확. 물체를 조금 더 멀리 놓을 것")
        C, width = locate(tgt, obj_h, Hm, pose0)
        if C is None:
            print("좌표 변환 실패 (카메라 모델 확인)")
            return False
        width = a.obj_w or width
        label = a.label or tgt.name
        target_name, conf0 = tgt.name, tgt.conf
        print("검출: %s conf=%.2f  pixel (%.0f, %.0f)" % (tgt.name, tgt.conf, tgt.center[0], tgt.center[1]))
    width = min(max(width, 15.0), 150.0)
    r_obj = (width / 2.0, obj_h)                 # 충돌 모델: 작업대에 선 수직 원기둥 (반지름, 높이)
    print("물체 중심 C = (%.0f, %.0f, %.0f) mm, 폭 %.0f mm, 높이 %.0f mm, 베이스에서 %.0f mm  [%s]" % (
        C[0], C[1], C[2], width, obj_h, math.hypot(C[0], C[1]), "H.npy" if Hm is not None else "카메라 모델"))
    if not (60.0 < math.hypot(C[0], C[1]) < 320.0):
        print("[거부] 물체가 작업 영역 밖")
        return False

    views = V.parse_views(a.views) if a.views else V.DEFAULT_VIEWS
    plans = V.plan_all(C, views, a.R, r_obj)
    V.print_plans(plans)
    for i, p in enumerate(plans):
        p["idx"] = i + 1
    todo = V.order_views(plans, mover.cur)
    if not todo:
        d = math.hypot(C[0], C[1])
        print("[촬영 안 함] 갈 수 있는 시점이 없음 (모든 자세가 가동범위 밖이거나 물체와 충돌)")
        print("  지금 물체: 베이스에서 %.0f mm, 높이 %.0f mm, 폭 %.0f mm" % (d, obj_h, width))
        print("  -> 물체를 베이스 정면 200~240 mm 에 놓거나%s, --R 로 촬영 거리를 바꿔 볼 것" % (
            " (지금은 너무 가까움)" if d < 195 else (" (지금은 너무 멂)" if d > 250 else "")))
        return False
    if a.plan_only:
        return True

    session = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    lab = _safe(label)
    saved = 0
    for p in todo:
        s = p["plan"]
        servo = list(s["servo"][:4]) + [ROLL]
        print("[%d/%d] %s  az %.0f el %.0f R %.0f -> 서보 %s" % (
            p["idx"], len(plans), p["name"], s["az"], s["el"], s["R"], [int(round(v)) for v in servo]))
        if not mover.go_safe(servo, C, r_obj):
            continue
        time.sleep(a.settle)

        # YOLO 추적: 물체를 화면 가운데로 (서보 1 좌우, 서보 4 상하)
        pose = V.chain(K.servo_to_q(servo))
        expect = V.project(C, pose) or (V.IMG_W / 2.0, V.IMG_H / 2.0)
        tracked = None
        if not (a.no_track or a.dry):             # dry 는 팔이 안 움직이므로 추적 의미 없음
            servo, tracked = track_center(a, cap, det, mover, servo, C, r_obj, target_name, expect, show)
            if tracked is not None:
                time.sleep(a.settle * 0.5)
            pose = V.chain(K.servo_to_q(servo))
            s = dict(s, servo=servo, q=K.servo_to_q(servo)[:4], pose=pose)
            s["az"], s["el"], s["R"] = V.view_angles(C, pose["cam"])
            expect = V.project(C, pose) or (V.IMG_W / 2.0, V.IMG_H / 2.0)

        # 촬영: 선명한 프레임 + 예상 위치 근처의 검출
        best = None
        for _ in range(a.retries):
            img = Vi.fresh_frame(cap)
            if img is None:
                continue
            sh = Vi.sharpness(img)
            dets = Vi.filter_dets(det.detect(img), a.cls) if det else []
            tgt = Vi.nearest(dets, expect, 0.45 * V.IMG_W, target_name)
            score = (tgt is not None, sh)
            if best is None or score > best[0]:
                best = (score, img, tgt, dets, sh)
            if tgt is not None and sh >= a.min_sharp:
                break
        if best is None:
            print("  프레임 읽기 실패")
            continue
        _, img, tgt, dets, sh = best
        if tgt is not None:
            box, src, conf = tgt.box, "detect", tgt.conf
        else:
            box, src, conf = projected_box(C, width, obj_h, pose), "projection", None
            print("  이 시점에서 검출 실패 -> 투영 bbox 사용")
        mask = None if (a.no_seg or box is None) else Vi.segment(img, box, iters=a.gc_iters)
        show(Vi.draw(img, dets, tgt, expect))

        name = "%s_%s_%02d_%s" % (lab, session, p["idx"], _safe(p["name"]))
        row = dict(session=session, view_idx=p["idx"], view=p["name"], az_req=p["az"], el_req=p["el"],
                   az=s["az"], el=s["el"], R_mm=s["R"], det_conf=conf, box_source=src,
                   obj_x=C[0], obj_y=C[1], obj_z=C[2], sharpness=sh,
                   s1=servo[0], s2=servo[1], s3=servo[2], s4=servo[3], s5=servo[4], tracked=tracked,
                   time=datetime.datetime.now().isoformat(timespec="seconds"))
        meta = dict(session=session, detector=a.det, detected_class=target_name, look_conf=conf0,
                    view=dict(name=p["name"], index=p["idx"], requested=dict(az=p["az"], el=p["el"], R=a.R),
                              achieved=dict(az=s["az"], el=s["el"], R=s["R"]), tilt=s["tilt"],
                              lateral=s["lateral"], expected_pixel=expect,
                              tracked=tracked, planned_servo=p["plan"]["servo"][:4]),
                    servo=servo, joint_q=s["q"], camera_pos=s["pose"]["cam"],
                    object=dict(center=C, width=width, height=obj_h, r_bound=r_obj,
                                localization="H.npy" if Hm is not None else "camera_model"),
                    det_conf=conf, box_source=src, sharpness=sh,
                    all_detections=[dict(name=d.name, conf=d.conf, box=d.box) for d in dets])
        ok = writer.save(name, lab, img, mask, box, row, meta)
        saved += 1
        print("  저장: %s.jpg  (%s, 배경분리 %s, 선명도 %.0f)" % (name, src, "OK" if ok else "실패", sh))

    mover.back_to_look(C, r_obj)
    print("세션 %s: %d / %d 장 저장 -> %s" % (session, saved, len(plans), os.path.abspath(writer.root)))
    return saved > 0


def build_parser():
    """옵션 정의 (capture_web.py 도 같은 옵션을 쓴다)"""
    ap = argparse.ArgumentParser(description="반구 다시점 자동 촬영 + 배경 분리 데이터셋 생성")
    ap.add_argument("--det", choices=("auto", "ssd", "yolo", "onnx"), default="auto",
                    help="경량 검출기. auto = jetson-inference -> 팀 YOLO 엔진 -> OpenCV ONNX 순서로 시도")
    ap.add_argument("--onnx", default="models/yolov5n.onnx", help="--det onnx 용 YOLOv5n/v8n ONNX 파일")
    ap.add_argument("--names", default=None, help="ONNX 클래스 이름 파일 (data.yaml / labels.txt, 없으면 COCO)")
    ap.add_argument("--model-dir", default=None, help="SSD ONNX 모델 폴더 (없으면 COCO ssd-mobilenet-v2)")
    ap.add_argument("--yolo-dir", default=None, help="팀 YOLO 폴더 (기본 /home/nano8/project/USB-Camera/custom)")
    ap.add_argument("--conf", type=float, default=0.5)
    ap.add_argument("--cls", nargs="*", default=None, help="이 클래스만 대상")
    ap.add_argument("--label", default=None, help="저장 라벨 (기본: 검출 클래스 이름)")
    ap.add_argument("--obj-h", type=float, default=None, help="물체 높이 mm (기본: OBJ_H 표, 없으면 40)")
    ap.add_argument("--obj-w", type=float, default=None, help="물체 폭 mm (기본: bbox 로 추정)")
    ap.add_argument("--obj", type=float, nargs=3, default=None, metavar=("X", "Y", "Z"),
                    help="물체 중심 좌표를 직접 지정 (mm). 검출 위치 추정을 건너뜀")
    ap.add_argument("--R", type=float, default=V.DEFAULT_R, help="촬영 거리 (렌즈~물체 중심, mm)")
    ap.add_argument("--views", default=None, help="'이름:az:el,...' 5 개 (기본 view_planner.DEFAULT_VIEWS)")
    ap.add_argument("--out", default="dataset")
    ap.add_argument("--cam", type=int, default=0)
    ap.add_argument("--stable", type=int, default=3, help="LOOK 에서 연속 검출 프레임 수")
    ap.add_argument("--settle", type=float, default=0.8, help="이동 후 흔들림 멈출 때까지 대기 (s)")
    ap.add_argument("--retries", type=int, default=6, help="시점마다 촬영 시도 프레임 수")
    ap.add_argument("--min-sharp", type=float, default=50.0, help="이 선명도 미만이면 다시 찍음")
    ap.add_argument("--gc-iters", type=int, default=5)
    ap.add_argument("--no-seg", action="store_true", help="배경 분리 안 함")
    ap.add_argument("--homography", default="H.npy")
    ap.add_argument("--loop", action="store_true", help="물체를 바꿔 가며 반복")
    ap.add_argument("--grip", type=float, default=None,
                    help="그리퍼 고정 각도 (기본 dofbot_arm.GRIP_CLOSE = 닫힘). 촬영 내내 이 값으로 유지")
    ap.add_argument("--no-track", action="store_true", help="시점마다 YOLO 추적(가운데 맞춤) 안 함")
    ap.add_argument("--track-center", action="store_true",
                    help="계획 픽셀 대신 무조건 화면 가운데로 추적 (좌우 시점 각도가 줄어듦)")
    ap.add_argument("--track-iters", type=int, default=12, help="시점마다 추적 최대 반복")
    ap.add_argument("--track-lim", type=float, default=12.0, help="계획 자세에서 추적으로 바꿀 수 있는 최대 각 (deg)")
    ap.add_argument("--kx", type=float, default=15.0, help="좌우 이득 (화면 끝 오차일 때 deg)")
    ap.add_argument("--ky", type=float, default=12.0, help="상하 이득")
    ap.add_argument("--max-step", type=float, default=6.0, help="추적 한 번에 움직일 최대 각 (deg)")
    ap.add_argument("--deadband", type=float, default=0.06, help="이 비율 이내면 가운데로 본다")
    ap.add_argument("--flip-x", action="store_true", help="추적 좌우 방향이 반대일 때")
    ap.add_argument("--flip-y", action="store_true", help="추적 상하 방향이 반대일 때")
    ap.add_argument("--dry", action="store_true", help="팔을 움직이지 않음")
    ap.add_argument("--plan-only", action="store_true", help="계획만 출력 (카메라 · 팔 사용 안 함, --obj 필요)")
    ap.add_argument("--show", action="store_true", help="창으로 표시 (모니터 연결 시)")
    ap.add_argument("--web", action="store_true", help="카메라 화면 · 로그를 웹으로 (http://<젯슨IP>:8082)")
    ap.add_argument("--web-port", type=int, default=8082)
    ap.add_argument("--web-host", default="0.0.0.0", help="127.0.0.1 이면 ssh 터널로만 접속")
    ap.add_argument("--web-hold", action="store_true", help="촬영이 끝나도 실시간 화면을 계속 (Ctrl+C 종료)")
    return ap


def main():
    a = build_parser().parse_args()

    if a.plan_only:
        if not a.obj:
            sys.exit("--plan-only 는 --obj X Y Z 가 필요")
        C = np.array(a.obj, float)
        h = a.obj_h or 2.0 * C[2]
        r_obj = ((a.obj_w or 50.0) / 2.0, h)
        plans = V.plan_all(C, V.parse_views(a.views) if a.views else None, a.R, r_obj)
        V.print_plans(plans)
        return

    import cv2
    import vision as Vi

    Hm = np.load(a.homography) if os.path.exists(a.homography) else None
    if Hm is None:
        print("[주의] %s 없음 -> 카메라 모델(view_planner.CAM_*, HFOV)로 위치 추정. "
              "정확도를 위해 calib_homography.py 를 먼저 실행할 것" % a.homography)

    web = None
    if a.web:
        from web_view import WebView, TeeStdout
        web = WebView(a.web_port, a.web_host, "auto_capture - 반구 5 시점 촬영",
                      "빨간 십자 = 물체가 와야 할 목표 픽셀, 초록 박스 = 추적 대상. 촬영 중 팔이 움직이는 동안은 화면이 멈춥니다.")
        sys.stdout = TeeStdout(web)
        print("웹 미리보기: %s" % web.url)
    status = {}

    def show(vis):
        cv2.imwrite("/tmp/auto_capture.jpg" if os.path.isdir("/tmp") else "auto_capture_preview.jpg", vis)
        if web is not None:
            st = [("검출기", a.det), ("저장 위치", os.path.abspath(a.out)), ("팔", "dry (안 움직임)" if a.dry else "구동")]
            if mover is not None and mover.cur is not None:
                st.append(("현재 서보", str([int(round(v)) for v in mover.cur])))
            st += list(status.items())
            web.update(vis, st)
        if a.show:
            cv2.imshow("auto_capture", vis)
            cv2.waitKey(1)

    mover = None
    det = Vi.make_detector(a.det, a.conf, a.model_dir, a.yolo_dir, a.onnx, a.names)
    a.det = det.kind
    print("검출기: %s (%d 클래스), 대상: %s" % (a.det, len(det.names), a.cls or "전체"))
    cap = Vi.open_camera(a.cam, V.IMG_W, V.IMG_H)
    V.IMG_W, V.IMG_H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = DatasetWriter(a.out)
    mover = Mover(a.dry, a.grip)
    mover.cur = None                         # 시작 자세 모름 -> 첫 세션에서 home()
    try:
        n = 0
        while True:
            n += 1
            status["세션"] = "%d 번째 진행 중" % n
            ok = run_session(a, cap, det, writer, mover, Hm, show)
            status["세션"] = "%d 번째 %s" % (n, "완료" if ok else "실패 (로그 확인)")
            if not a.loop:
                break
            if input("다음 물체를 놓고 Enter (q: 종료) ").strip().lower() == "q":
                break
        if web is not None and a.web_hold:
            print("촬영 끝. 실시간 화면 계속 (Ctrl+C 로 종료)")
            while True:
                img = Vi.fresh_frame(cap, 0)
                if img is not None:
                    dets = Vi.filter_dets(det.detect(img), a.cls)
                    show(Vi.draw(img, dets, max(dets, key=lambda d: d.conf) if dets else None))
    except KeyboardInterrupt:
        print("\n중단 -> LOOK 복귀")
        mover.back_to_look(None, 0.0)          # 검사를 통과했던 경로로 되돌아감
    finally:
        cap.release()
        det.close()
        if web is not None:
            sys.stdout = sys.__stdout__
            web.close()
        if a.show:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
