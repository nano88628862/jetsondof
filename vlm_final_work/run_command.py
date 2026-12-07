# -*- coding: utf-8 -*-
"""자연어 명령 -> (노트북 VLM 계획기) JSON 계획 -> 검증 -> 로봇팔 실행.  13주차 L3 ~ L4

흐름
    1. LOOK 자세에서 촬영 · 검출 (homography_move.observe: YOLO11 TensorRT + H.npy -> 베이스 mm)
    2. 장면 목록(id, 이름, x, y) + 영상 + 명령을 노트북 계획기(planner_server.py)로 보낸다
    3. validator.validate 로 의미 검사. 오류가 있으면 이유를 붙여 한 번만 다시 요청
    4. status 가 ok 이고 --go 일 때만 실행. 옮길 때마다 다시 관측해 같은 종류 · 가장 가까운 물체로 재매칭
       집기 · 놓기는 homography_move.act (클래스별 grasp_params.json + dofbot_arm 안전 계층)

사용법 (Jetson, ~/project/vlm.  카메라를 쓰는 다른 프로그램(detect_web 등)은 먼저 끌 것)
    노트북: py planner_server.py  +  ssh -N -R 8765:127.0.0.1:8765 nano8@<젯슨IP>
    python3 run_command.py "공을 오른쪽에 넣어"            # 기본: 계획만 (팔 안 움직임)
    python3 run_command.py "공을 오른쪽에 넣어" --go       # 실행 (각 이동 전 y/n 확인)
    python3 run_command.py "건전지를 들어서 멈춰" --go     # hold: 집어 들고 LOOK 에서 확인 질문 [y/n]
                                                           #   y -> 분류 규칙 상자, n -> 원위치 후 다른 후보, q -> 원위치 후 취소
    python3 run_command.py "건전지를 들어서 멈춰" --sim    # 같은 흐름을 모터 없이 (카메라 · 계획기 · 질문은 실제)
    python3 run_command.py "..." --go --no-confirm         # hold 를 예전처럼 (확인 없이 들고 멈춤)
    python3 run_command.py "..." --go --yes                # 확인 생략
    python3 run_command.py --scene                         # 장면 목록만 보기
    python3 run_command.py "..." --no-image                # 영상 없이 장면 목록만 보냄 (빠름 · 저렴)
"""
from __future__ import print_function

import argparse
import base64
import io
import json
import os
import sys
import time

import numpy as np
import requests

import homography_move as HM
import hold_confirm
from validator import validate

HERE = os.path.dirname(os.path.abspath(__file__))
PLANNER_URL = os.environ.get("PLANNER_URL", "http://127.0.0.1:8765")
LOG_FILE = os.path.join(HERE, "log", "vlm_runs.jsonl")
REMATCH_MM = 40.0          # 다시 관측했을 때 같은 물체로 볼 최대 거리
ROI = None                 # P4 작업 영역 필터 (roi_filter.Filter). None = ROI 미설정 또는 --no-roi (기존 동작)


CUP_CHECK = False          # 명령이 '불량 · 찌그러진 컵' 을 말할 때만 True: YOLO paper cup 을 VLM 으로 검사
CUP_MAX = 2                # 한 번 관측에 검사할 컵 수 (컵 1 개 약 50 초, 명령당 180 초 제한)
CUP_TIMEOUT = 90.0
CUP_PROFILE = "defective item:cup"      # 짝 정상품 paper cup 값을 물려받는 기존 프로파일
DEFECT_WORDS = (u"불량", u"찌그러", u"찌그", u"구겨", u"망가", u"손상")
CUP_WORDS = (u"컵", u"cup")


def wants_cup_check(command):
    c = (command or "").lower()
    return any(w in c for w in CUP_WORDS) and any(w in c for w in DEFECT_WORDS)


def cup_check(rows, cap, det, classes, a):
    """YOLO 가 정상 'paper cup' 으로 낸 물체를 VLM 으로 검사해 찌그러진 컵 (dent_cup) 이면 'defective item:cup' 으로 바꾼다.
    - 원본 새 프레임 + 같은 물체 bbox 로 crop (inspector.inspect). 같은 물체 · 같은 모습이면 이전 결과 재사용 (재관측 때)
    - VLM 실패 · 시간 초과 · 판단 불가 · 정상 -> 그대로 paper cup (불량 명령의 대상이 안 됨 = 안전한 쪽)
    - 좌표는 그대로 (불량 컵 프로파일이 paper cup 높이를 물려받으므로 같은 h), 파지 값은 params_for 상속"""
    global INSPECT_CACHE
    cups = [i for i, r in enumerate(rows or []) if r[1] == "paper cup"]
    if not cups:
        return rows
    import inspector as IN
    import vision as Vi
    INSPECT_CACHE = INSPECT_CACHE or IN.Cache()
    img = Vi.fresh_frame(cap, 3)
    fresh = Vi.filter_dets(det.detect(img), classes) if img is not None else []
    out = list(rows)
    for n, i in enumerate(cups):
        d, label, p, x, y, info = rows[i]
        if n >= CUP_MAX:
            print("  [컵 검사] id %d: 검사 수 제한 (%d 개) - paper cup 그대로" % (i, CUP_MAX))
            continue
        m = match_det(fresh, d)
        if m is None:
            print("  [컵 검사] id %d: 검사용 새 프레임에서 같은 컵을 못 찾음 - paper cup 그대로" % i)
            continue
        v = INSPECT_CACHE.get(img, m.box, d.name, "cup_check")
        if v is None:
            v = IN.inspect(img, m.box, tag="cup_check id%d" % i, timeout=CUP_TIMEOUT)
            INSPECT_CACHE.put(img, m.box, d.name, "cup_check", v)
        dent = bool(v.get("ok") and v["physical_class"] == "paper cup" and v["quality"] == "defective"
                    and v["defect_kind"] == "dent_cup")
        info = dict(info or {}, cup_check=dict(dent=dent, vlm={k: v.get(k) for k in (
            "physical_class", "quality", "defect_kind", "reason", "error", "latency_s")}, cached=bool(v.get("cached"))))
        if dent:
            out[i] = (d, CUP_PROFILE, HM.params_for(CUP_PROFILE, a), x, y, info)
        else:
            out[i] = (d, label, p, x, y, info)
        print("  [컵 검사] id %d paper cup (%.0f, %.0f) -> %s  | VLM %s/%s/%s %.1fs%s | %s" % (
            i, x, y, CUP_PROFILE if dent else "paper cup 그대로", v.get("physical_class"), v.get("quality"),
            v.get("defect_kind"), v.get("latency_s") or 0, " (재사용)" if v.get("cached") else "", v.get("reason")))
        IN.log(dict(t=time.time(), src="cup_check", id=i, box=[round(b, 1) for b in d.box], x=round(x, 1), y=round(y, 1),
                    dent=dent, vlm={k: v.get(k) for k in ("physical_class", "quality", "defect_kind", "reason", "error",
                                                          "latency_s")}, vlm_raw=v.get("raw")))
    return out


def observe_roi(arm, cap, det, classes, H, cam, a):
    """HM.observe (기존 그대로) + ROI 필터 (+ 불량 컵 명령이면 컵 검사). 최초 관측 · 재관측 · hold 재관측 모두 이 함수만 쓴다.
    ROI 밖 / 상자 안 물체는 검출 로그에 그대로 나오고, 작업 후보에서만 빠진다"""
    rows = HM.observe(arm, cap, det, classes, H, cam, a)
    if rows is None:
        return rows
    if ROI is not None:
        import roi_filter as RF
        keep, out = RF.apply_rows(ROI, rows, HM.OUT_IMG)       # 해상도 불일치면 RoiError
        print("  [ROI] 작업 후보 %d개 / 검출 %d개 (제외 %d)" % (len(keep), len(rows), len(out)))
        rows = keep
    if CUP_CHECK:
        rows = cup_check(rows, cap, det, classes, a)
    return rows


def hm_args(go, yes, conf):
    """homography_move 의 함수들이 쓰는 설정 (명령줄 기본값과 같게)"""
    a = argparse.Namespace(
        dry=not go, yes=yes, pick=True, place=None, sort=False, loop=False, tune=False,
        det="yolo", conf=conf, engine=None, yaml=None, camera=0, cls=None,
        box_left=list(HM.BOX_LEFT), box_right=list(HM.BOX_RIGHT))
    a.scan = None                                    # homography_move --scan (팀원 추가): run_command 는 LOOK 한 장만
    a.base_gain = getattr(HM, "BASE_GAIN", 1.0)
    for k in HM.PARAM_KEYS:
        setattr(a, "cli_" + k, None)
    a.store, a.store_names = HM.load_params(HM.PARAMS_FILE)
    return a


POSE_READ_TRIES = 3          # 일시적 None (실측: 서보마다 40 회 중 약 1 회) -> 최대 3 번 다시 읽음
POSE_REREAD_GAP_S = 0.04    # 같은 서보 재읽기 간격: 10 ms 안이면 0, 30 ms 이상이면 정상 (2026-12-08 실측)
POSE_EDGE_TOL_DEG = 5.0      # 드라이버 (dofbot_i2c) 는 0~180 (5 번 0~270) 밖을 None 으로 돌려준다. LOOK 의 서보 3 · 4 (명령 0 도) 는
                             # 실제로 -1.5 / -0.5 도로 읽힌다 (2026-12-08 실측, 40/40 회 None) -> 경계 밖 5 도 안쪽만 실제 값으로 인정


def _servo_angle_raw(dev, sid):
    """dofbot_i2c 장치에서 같은 레지스터 · 같은 변환식으로 각도를 읽되 경계 밖 POSE_EDGE_TOL_DEG 안쪽 값도 돌려준다.
    그보다 크게 벗어나면 (센서 이상) None. dofbot_i2c 가 아니면 None (기존과 같음)"""
    bus, addr = getattr(dev, "bus", None), getattr(dev, "addr", None)
    if bus is None or addr is None:
        return None
    import dofbot_i2c as DI
    bus.write_byte_data(addr, DI.REG_READ + sid, 0)
    time.sleep(0.003)
    w = bus.read_word_data(addr, DI.REG_READ)
    pos = ((w >> 8) & 0xFF) | ((w << 8) & 0xFF00)
    if sid == 5:
        deg, hi = 270.0 * (pos - 380) / (3700 - 380.0), 270.0
    else:
        deg, hi = 180.0 * (pos - 900) / (3100 - 900.0), 180.0
        if sid in (2, 3, 4):
            deg = 180.0 - deg
    return deg if -POSE_EDGE_TOL_DEG <= deg <= hi + POSE_EDGE_TOL_DEG else None


def read_servos(dev, tries=POSE_READ_TRIES):
    """서보 1~5 현재 각도 (읽기만). 실패한 서보만 최대 tries 번 다시 읽는다. 끝까지 못 읽으면 None (성공으로 보지 않음)"""
    now = [None] * 5
    for _k in range(tries):
        for i in range(5):
            if now[i] is not None:
                continue
            v = dev.Arm_serial_servo_read(i + 1)
            if v is None:
                time.sleep(POSE_REREAD_GAP_S)              # 같은 서보를 곧바로 다시 읽으면 보드가 0 을 준다 (실측)
                v = _servo_angle_raw(dev, i + 1)          # 경계 근처 값 (예: -1.5 도)
            now[i] = None if v is None else float(v)
        if all(v is not None for v in now):
            return now
        time.sleep(POSE_REREAD_GAP_S)
    return None


def pose_error(arm):
    """현재 서보 1~5 와 LOOK 의 최대 차이 (도). 읽을 수 없으면 None (통신 예외 · 센서 이상 값 · 재시도 후에도 None)"""
    dev = getattr(arm, "_arm", None)
    if dev is None:
        return None
    try:
        now = read_servos(dev)
    except Exception:
        return None
    if now is None:
        return None
    return max(abs(float(n) - float(l)) for n, l in zip(now, arm.LOOK)), now


class HoldIO(object):
    """hold_confirm.hold_with_confirm 이 쓰는 장비 동작.  기존 팀 함수(homography_move / dofbot_arm)만 쓴다.
    a.dry (모의 실행) 이면 모터 명령을 보내지 않고 할 일만 출력한다"""

    def __init__(self, arm, a, cap, det, classes, H, cam):
        self.arm, self.a, self.cap, self.det, self.classes, self.H, self.cam = arm, a, cap, det, classes, H, cam
        self.known = set(getattr(det, "names", []) or [])

    @staticmethod
    def to_rows(rows):
        return [{"label": label, "x": float(x), "y": float(y), "conf": float(d.conf), "raw": (d, label, p, x, y, info)}
                for d, label, p, x, y, info in (rows or [])]

    def ask(self, prompt):
        return input(prompt)

    def say(self, msg):
        print(msg)

    def observe(self):
        rows = observe_roi(self.arm, self.cap, self.det, self.classes, self.H, self.cam, self.a)   # LOOK + 새 프레임 + ROI
        return self.to_rows(rows) if rows else None

    def pick(self, cand):
        """기존 집기 경로 그대로: plan_pick -> do_pick_place(놓을 곳 없음) = 집어 들고 LOOK 복귀 (그리퍼 쥔 채)"""
        d, label, p, x, y, info = cand["raw"]
        pl = HM.plan_pick(self.arm, x, y, p)
        if pl is None:
            return None
        tx, ty, tz, text = pl
        if not HM.confirm(u"  -> (%.0f, %.0f) mm %s  (그리퍼 %g -> %g) ?" % (x, y, text, p["grip_open"], p["grip_close"]),
                          self.a):
            return "declined"
        if self.a.dry:
            print(u"  [모의] 집어 들고 LOOK 복귀 (모터 명령 없음)")
        elif not HM.do_pick_place(self.arm, tx, ty, tz, p, None):
            return None
        return {"tx": tx, "ty": ty, "tz": tz, "p": p, "label": label, "x": x, "y": y}

    def at_confirm_pose(self, timeout=3.0):
        """확인 자세(LOOK)에 실제로 도착했는지 서보를 다시 읽어 확인 (오차 3도 이내)"""
        if self.a.dry:
            print(u"  [모의] 확인 자세(LOOK) 도착, 그리퍼 쥔 채로 간주")
            return True
        dev = getattr(self.arm, "_arm", None)
        if dev is None:
            return False
        end = time.time() + timeout
        while True:
            try:
                now = [dev.Arm_serial_servo_read(i) for i in range(1, 7)]
            except Exception:
                now = [None] * 6
            if None not in now[:5]:
                err = max(abs(float(n) - float(l)) for n, l in zip(now[:5], self.arm.LOOK))
                if err <= 3.0:
                    print(u"  확인 자세 도착 (서보 %s, 그리퍼 %s)" % (now[:5], now[5]))
                    return True
            if time.time() > end:
                print(u"  [오류] 확인 자세에 도착하지 못함 (서보 %s, LOOK %s)" % (now, self.arm.LOOK))
                return False
            time.sleep(0.2)

    def put_back(self, info):
        """집기 전 자리에 내려놓기: dofbot_arm.pick 의 역순 (위 -> 내려가기 -> 손 열기 -> 위 -> LOOK).
        도중에 이동이 실패하면 손을 열지 않는다 (공중에서 떨어뜨리지 않음)"""
        tx, ty, tz, p = info["tx"], info["ty"], info["tz"], info["p"]
        z_rel = tz + 3.0                         # 집었던 높이보다 3 mm 위에서 놓는다 (책상 누르기 방지)
        up = tz + p["lift"]
        if not HM.confirm(u"  -> 원래 자리 손가락 끝 (%.0f, %.0f, %.0f) mm 에 내려놓고 그리퍼 열기 ?" % (tx, ty, z_rel),
                          self.a):
            print(u"  내려놓기를 사용자가 거절함")
            return False
        if self.a.dry:
            print(u"  [모의] (%.0f, %.0f, %.0f) -> (%.0f, %.0f, %.0f) -> 그리퍼 %g -> 위로 -> LOOK"
                  % (tx, ty, up, tx, ty, z_rel, p["grip_open"]))
            return True
        arm = self.arm
        if not arm.move_xyz(tx, ty, up) or not arm.move_xyz(tx, ty, z_rel):
            return False
        arm.gripper(int(p["grip_open"]))
        arm.move_xyz(tx, ty, up)
        arm.move_pose(arm.LOOK)
        return True

    def rule_for(self, label):
        """프로젝트 분류 규칙 (homography_move.sort_box = --sort 규칙). 검출기 클래스가 아니면 규칙 없음"""
        if self.known and base_name(label) not in self.known:
            return None
        return HM.sort_box(label, self.a)

    def place_box(self, info, xy):
        """기존 상자 놓기 경로 (do_pick_place 의 place 와 같은 호출)"""
        p = info["p"]
        if not HM.confirm(u"  -> 상자 (%.0f, %.0f) mm, 높이 %.0f 에 놓기 ?" % (xy[0], xy[1], p["place_z"]), self.a):
            return False
        if self.a.dry:
            print(u"  [모의] 상자 (%.0f, %.0f, %.0f) 로 이동 -> 그리퍼 열기 -> LOOK" % (xy[0], xy[1], p["place_z"]))
            return True
        self.arm.GRIP_OPEN = int(p["grip_open"])
        return self.arm.place(xy[0], xy[1], p["place_z"])


def base_name(label):
    return label.split(":")[0]


def scene_of(rows, ext=None):
    """기존 장면 (id, name, x, y, conf) 그대로. ext (P5 검사 결과) 를 주면 같은 id 에 필드만 덧붙인다"""
    out = [{"id": i, "name": label, "x": round(x), "y": round(y), "conf": round(float(d.conf), 2)}
           for i, (d, label, p, x, y, info) in enumerate(rows)]
    for o, e in zip(out, ext or []):
        o.update({k: e.get(k) for k in SCENE_EXT})
    return out


SCENE_EXT = ("yolo_class", "physical_class", "quality", "defect_kind", "rule_subtype", "grasp_profile", "inspection_status")
INSPECT_CACHE = None


def inspect_rows(rows, cap, det, classes, command, mode):
    """P5 비교 · 검사: 후보 rows (ROI 통과) 마다 YOLO / 규칙(OpenCV) / VLM 판단을 각각 보존하고 통합 상태를 만든다.
    VLM 은 bbox 를 그린 영상이 아니라, 방금 찍은 '원본' 프레임 + 그 프레임의 같은 물체 bbox 로 crop 한다.
    실행 경로 (이름 · 파지 프로파일) 는 바꾸지 않는다. 반환: rows 와 같은 순서의 dict 목록"""
    global INSPECT_CACHE
    import inspector as IN
    import vision as Vi
    INSPECT_CACHE = INSPECT_CACHE or IN.Cache()
    img = Vi.fresh_frame(cap, 3)
    fresh = Vi.filter_dets(det.detect(img), classes) if img is not None else []
    ext, n_call, t0 = [], 0, time.time()
    for i, (d, label, p, x, y, info) in enumerate(rows):
        sub = (info or {}).get("sub")
        vlm = None
        if IN.need_vlm(d.name, mode, command):
            m = match_det(fresh, d)
            if m is None:
                vlm = IN.unknown("검사용 새 프레임에서 같은 물체를 못 찾음 (움직였거나 가려짐)", latency_s=0.0)
            else:
                vlm = INSPECT_CACHE.get(img, m.box, d.name, sub)
                if vlm is None:
                    vlm = IN.inspect(img, m.box, tag="id%d %s" % (i, label))
                    n_call += 1
                    INSPECT_CACHE.put(img, m.box, d.name, sub, vlm)
        f = IN.fuse(d.name, sub, label, vlm)
        f["features"] = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in (info or {}).items()}
        ext.append(f)
        v = f.get("vlm") or {}
        print("  [검사] id %d  YOLO %s %.2f | 규칙 %s | VLM %s | %s%s" % (
            i, d.name, d.conf, ("%s (폭 %.0f mm, 갈색 %.0f%%)" % (sub, info["width"], 100 * info["brown"])) if sub else "-",
            ("%s/%s/%s %.1fs%s" % (v.get("physical_class"), v.get("quality"), v.get("defect_kind"), v.get("latency_s") or 0,
                                   " (재사용)" if vlm and vlm.get("cached") else "")) if v else "호출 안 함",
            f["inspection_status"], (" - " + f["conflict"]) if f.get("conflict") else ""))
        if v.get("reason"):
            print("         VLM 근거: %s" % v["reason"])
        IN.log(dict(t=time.time(), id=i, yolo_class=d.name, conf=round(float(d.conf), 3), box=[round(b, 1) for b in d.box],
                    label=label, x=round(x, 1), y=round(y, 1), command=command, mode=mode, fused=f,
                    vlm_raw=(vlm or {}).get("raw")))
    print("  [검사] VLM 호출 %d 회, 합계 %.1f 초 (모드 %s)" % (n_call, time.time() - t0, mode))
    return ext


def match_det(dets, d, iou_min=0.5):
    """새 프레임 검출 중 같은 클래스 · IoU 가 가장 큰 것 (iou_min 이상)"""
    best, bi = None, iou_min
    for e in dets:
        if e.name != d.name:
            continue
        ax1, ay1, ax2, ay2 = d.box
        bx1, by1, bx2, by2 = e.box
        iw, ih = max(0.0, min(ax2, bx2) - max(ax1, bx1)), max(0.0, min(ay2, by2) - max(ay1, by1))
        u = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - iw * ih
        iou = iw * ih / u if u > 0 else 0.0
        if iou >= bi:
            best, bi = e, iou
    return best


def jpeg_b64(cap):
    import cv2
    import vision as Vi
    img = Vi.fresh_frame(cap, 3)
    if img is None:
        return None
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return base64.b64encode(buf.tobytes()).decode("ascii") if ok else None


def ask_planner(command, objects, boxes, image_b64, feedback=None, timeout=60):
    body = {"command": command, "objects": objects, "boxes": list(boxes)}
    if image_b64:
        body["image_jpeg_b64"] = image_b64
    if feedback:
        body["feedback"] = feedback
    try:
        r = requests.post(PLANNER_URL + "/plan", json=body, timeout=timeout)
    except requests.exceptions.ConnectionError:
        sys.exit("[오류] 계획기에 연결 못 함 (%s).\n  노트북에서 planner_server.py 와 역방향 터널"
                 "(ssh -N -R 8765:127.0.0.1:8765 nano8@<젯슨IP>) 이 켜져 있는지 확인" % PLANNER_URL)
    except requests.exceptions.Timeout:
        sys.exit("[오류] 계획기 응답 없음 (%d초). 안전을 위해 팔은 움직이지 않음" % timeout)
    out = r.json()
    if r.status_code != 200:
        sys.exit("[오류] 계획기: %s" % out.get("error"))
    return out


def log_run(rec):
    if not os.path.isdir(os.path.dirname(LOG_FILE)):
        os.makedirs(os.path.dirname(LOG_FILE))
    with io.open(LOG_FILE, "a", encoding="utf-8") as f:     # SSH 로케일과 관계없이 UTF-8
        f.write(json.dumps(rec, ensure_ascii=False) + u"\n")


def nearest(rows, target):
    """다시 관측한 rows 에서 target 과 같은 종류 · 가장 가까운 것 (REMATCH_MM 이내)"""
    best, best_d = None, REMATCH_MM
    for r in rows or []:
        if base_name(r[1]) != base_name(target["name"]):
            continue
        dd = float(np.hypot(r[3] - target["x"], r[4] - target["y"]))
        if dd <= best_d:
            best, best_d = r, dd
    return best


def setup_roi(no_roi, look):
    """ROI 읽기. 반환 상태 문자열 (로그용). 파일 손상 · LOOK 불일치 -> sys.exit (ROI 기반 실행 중단)"""
    global ROI
    import roi_filter as RF
    ROI = None
    if no_roi:
        print("[ROI] --no-roi: 사용 안 함 (모든 검출이 작업 후보)")
        return "disabled"
    try:
        cfg = RF.load()
        if cfg is None:
            print("[ROI] 미설정 (%s 없음) - 모든 검출이 작업 후보 (기존 동작)" % os.path.basename(RF.ROI_FILE))
            return "unset"
        RF.check_context(cfg, None, look)                    # 해상도는 관측 영상으로 매번 확인
    except RF.RoiError as e:
        sys.exit("[중지] ROI 설정 오류: %s\n  촬영 웹 [작업 영역 (ROI)] 에서 다시 저장하거나, ROI 없이: --no-roi" % e)
    ROI = RF.Filter(cfg)
    print("[ROI] %s (저장 %s)" % (ROI.summary(), cfg["raw"].get("saved_at", "-")))
    return "on"


def main():
    ap = argparse.ArgumentParser(description="자연어 명령 -> VLM JSON 계획 -> 검증 -> 로봇팔")
    ap.add_argument("command", nargs="?", default=None, help="자연어 명령 (예: 공을 오른쪽에 넣어)")
    ap.add_argument("--go", action="store_true", help="계획을 실제로 실행 (없으면 계획만)")
    ap.add_argument("--yes", action="store_true", help="--go 에서 이동 전 확인 생략")
    ap.add_argument("--scene", action="store_true", help="장면 목록만 출력")
    ap.add_argument("--no-image", action="store_true", help="영상 없이 장면 목록만 계획기에 보냄")
    ap.add_argument("--look", action="store_true", help="관측 전에 팔을 LOOK 자세로 옮김 (--go 는 자동)")
    ap.add_argument("--sim", action="store_true",
                    help="모의 실행: --go 와 같은 흐름이지만 모터 명령을 보내지 않음 (팔이 LOOK 에 있어야 함)")
    ap.add_argument("--no-confirm", action="store_true", help="hold 를 예전처럼 확인 없이 들고 멈춤")
    ap.add_argument("--conf", type=float, default=0.5)
    ap.add_argument("--exposure-priority", choices=("keep", "0", "1"), default="0",
                    help="카메라 exposure_auto_priority (detect_web 과 같은 기본 0)")
    ap.add_argument("--no-roi", action="store_true", help="roi_config.json 을 쓰지 않음 (모든 검출이 후보, 기존 동작)")
    ap.add_argument("--inspect", choices=("off", "auto", "all"), default="off",
                    help="P5 VLM 검사 (비교 모드): auto = 불량 클래스 · 상태를 묻는 명령만, all = 모든 후보. "
                         "--go/--sim 과 함께 쓸 수 없음 (검사 결과를 실행에 쓰는 것은 성능 · 안전 확인 뒤)")
    ap.add_argument("--no-cup-check", action="store_true",
                    help="'불량 · 찌그러진 컵' 명령이어도 paper cup 을 VLM 으로 검사하지 않음 (기존 동작)")
    a0 = ap.parse_args()
    if not a0.command and not a0.scene:
        ap.error("명령을 주거나 --scene 을 쓸 것")
    if a0.go and a0.sim:
        ap.error("--go 와 --sim 은 함께 쓸 수 없음")
    if a0.inspect != "off" and (a0.go or a0.sim):
        ap.error("--inspect 는 비교 · 검사 모드 (--scene 또는 계획만). --go / --sim 과 함께 쓸 수 없음")

    import dofbot_arm as arm
    import vision as Vi
    roi_state = setup_roi(a0.no_roi, arm.LOOK)              # 손상 · LOOK 불일치면 여기서 중단 (팔 안 움직임)
    global CUP_CHECK
    CUP_CHECK = wants_cup_check(a0.command) and not a0.no_cup_check
    if CUP_CHECK:
        print("[컵 검사] 불량 컵 명령 -> YOLO paper cup 을 VLM 으로 검사 (컵당 약 50 초, 최대 %d 개)" % CUP_MAX)
    a = hm_args(a0.go, a0.yes, a0.conf)          # --sim 이면 go 가 아니므로 dry (모터 명령 없음)
    boxes = {"left": tuple(HM.BOX_LEFT), "right": tuple(HM.BOX_RIGHT)}   # 박스 이름 -> 베이스 (x, y) mm
    H = HM.load_h("H.npy")
    cam = HM.look_cam(arm)
    # H.npy 는 LOOK 자세 기준이라, 팔이 다른 자세면 좌표가 틀린다
    if a0.go or a0.look:
        arm.move_pose(arm.LOOK)
    else:
        pe = pose_error(arm)
        if pe is not None and pe[0] > 3.0:
            sys.exit("[중지] 팔이 LOOK %s 이 아님 (현재 %s, 최대 %.0f도 차이) -> 좌표가 틀립니다.\n"
                     "  --look 을 붙이면 LOOK 으로 옮긴 뒤 관측합니다." % (arm.LOOK, pe[1], pe[0]))
    det, classes = HM.make_det(a)
    print("카메라 exposure_auto_priority = %s" % Vi.set_exposure_priority(0, a0.exposure_priority))
    cap = Vi.open_camera(0)
    try:
        rows = observe_roi(arm, cap, det, classes, H, cam, a)          # ROI 필터 포함 (미설정이면 기존 그대로)
        ext = inspect_rows(rows or [], cap, det, classes, a0.command, a0.inspect) if a0.inspect != "off" else None
        objects = scene_of(rows or [], ext)
        print("장면 %d개: %s" % (len(objects), json.dumps(objects, ensure_ascii=False)))
        if a0.scene:
            return
        img = None if a0.no_image else jpeg_b64(cap)

        t0 = time.time()
        out = ask_planner(a0.command, objects, boxes, img)
        plan = out["plan"]
        errs = validate(plan, objects, boxes, a0.command)
        print("계획 (%.1fs, %s): %s" % (out["latency_s"], out["model"], json.dumps(plan, ensure_ascii=False)))
        if errs:                                    # 이유를 되먹여 한 번만 다시
            print("검증 실패 -> 다시 요청:", "; ".join(errs))
            out = ask_planner(a0.command, objects, boxes, img, feedback="; ".join(errs))
            plan = out["plan"]
            errs = validate(plan, objects, boxes, a0.command)
            print("재계획 (%.1fs): %s" % (out["latency_s"], json.dumps(plan, ensure_ascii=False)))
        rec = {"t": time.time(), "command": a0.command, "objects": objects, "plan": plan, "errors": errs,
               "latency_s": round(time.time() - t0, 2), "go": a0.go, "image": HM.OUT_IMG, "roi": roi_state}
        if errs:
            log_run(rec)
            sys.exit("계획 실패 (팔 안 움직임): " + "; ".join(errs))
        if plan["status"] != "ok":
            log_run(rec)
            print("[%s] %s" % (plan["status"], plan["message"]))
            return
        print("=> %s" % plan["message"])
        by_id = {o["id"]: o for o in objects}
        for i, st in enumerate(plan["steps"]):
            o = by_id[st["object_id"]]
            if st.get("action", "place") == "hold":
                print("  %d. id %d %s (%d, %d) mm -> 집어 들고 멈춤 (LOOK 자세에서 쥔 채 유지)"
                      % (i + 1, o["id"], o["name"], o["x"], o["y"]))
            else:
                print("  %d. id %d %s (%d, %d) mm -> %s 박스 %s"
                      % (i + 1, o["id"], o["name"], o["x"], o["y"], st["box"], boxes[st["box"]]))
        if not (a0.go or a0.sim):
            print("(계획만. 실행하려면 --go, 모터 없이 흐름만 보려면 --sim)")
            log_run(rec)
            return
        if a0.sim:
            print("[모의 실행] 모터 명령을 보내지 않습니다. 카메라 · 검출 · 질문은 실제입니다.")

        results = []
        for i, st in enumerate(plan["steps"]):
            target = by_id[st["object_id"]]
            now = rows if i == 0 else observe_roi(arm, cap, det, classes, H, cam, a)   # 옮길 때마다 다시 관측 (같은 ROI 필터)
            r = nearest(now, target)
            if r is None:
                print("  %d단계: %s 를 찾지 못함 -> 중단" % (i + 1, target["name"]))
                results.append("not_found")
                break
            d, label, p, x, y, info = r
            if st.get("action", "place") == "hold" and not a0.no_confirm:
                # 들어서 멈춤 -> 확인 질문 -> y: 분류 규칙 상자 / n: 원위치 후 다른 후보 / q: 원위치 후 취소
                hio = HoldIO(arm, a, cap, det, classes, H, cam)
                res = hold_confirm.hold_with_confirm(hio, target, hio.to_rows(now))
                rec["hold"] = {k: v for k, v in res.items() if k != "history"}
                rec["hold"]["history"] = res["history"]
                results.append(res["status"])
                if res["status"] != "done":
                    if res.get("held"):
                        print("  ※ 물체를 든 채 멈췄습니다. 손으로 받친 뒤 그리퍼 열기:\n"
                              "    python3 -c \"import dofbot_arm as a; a.gripper(a.GRIP_OPEN)\"")
                    break
                continue
            if st.get("action", "place") == "hold":
                # (--no-confirm) 놓을 곳 없이 집기 -> do_pick_place 가 들어 올린 뒤 LOOK 으로 돌아와 쥔 채 멈춘다
                ok = HM.act(arm, x, y, p["h"] / 2.0, a, p, None, "")
                if ok:
                    print("  들고 멈춤. 내려놓기: python3 -c \"import dofbot_arm as a; a.gripper(a.GRIP_OPEN)\""
                          "  (그 자리에서 손을 연다 - 밑을 받칠 것)")
            else:
                ok = HM.act(arm, x, y, p["h"] / 2.0, a, p, boxes[st["box"]], st["box"] + " 박스")
            results.append("ok" if ok else "fail")
            if not ok:
                print("  %d단계 실패 -> 중단" % (i + 1))
                break
        rec["results"] = results
        log_run(rec)
        print("결과:", results)
    except Exception as e:
        import roi_filter as RF
        if not isinstance(e, RF.RoiError):
            raise
        sys.exit("[중지] ROI 오류: %s (이후 동작 안 함)\n  관측 자세 LOOK 그대로. 쥔 물체가 있으면 손으로 받친 뒤: "
                 "python3 -c \"import dofbot_arm as a; a.gripper(a.GRIP_OPEN)\"" % e)
    except KeyboardInterrupt:
        print("\n[중단] Ctrl+C. 팔 동작 도중이었다면 물체를 들고 있을 수 있습니다.\n"
              "  손으로 받친 뒤 그리퍼 열기: python3 -c \"import dofbot_arm as a; a.gripper(a.GRIP_OPEN)\"\n"
              "  관측 자세로: python3 -c \"import dofbot_arm as a; a.move_pose(a.LOOK)\"")
    finally:
        cap.release()
        det.close()


if __name__ == "__main__":
    main()
