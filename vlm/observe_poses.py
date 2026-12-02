# -*- coding: utf-8 -*-
"""관측 자세 (FIRST_LOOK / SECOND_LOOK) 관리 + 원시 펄스로 실제 자세 판정 (Python 3.6)

  FIRST_LOOK  = 기존 LOOK  (dofbot_arm.py 의 LOOK 값을 그대로 읽음. 이 모듈은 LOOK 을 바꾸지 않음)
  SECOND_LOOK = LOOK_WIDE (사용자가 실제로 맞춘 자세를 '등록' 해야만 생김. 임의 각도 없음)
                등록 파일: vlm/observe_poses.json   (이전 등록은 observe_poses_history/ 에 보존)

자세 판정은 각도 변환 함수(dofbot_i2c, 0~180 밖이면 None) 대신 '원시 펄스' 를 직접 환산한다.
  -> 서보가 0 도를 넘어간 상태 (예: 서보3 -14 도) 도 숫자로 잡아서 '자세 다름' 으로 거부할 수 있다.

명령 (Jetson, ~/project/vlm):
  python3 observe_poses.py show               # 등록된 자세 + 지금 팔이 어느 자세인지 (읽기만)
  python3 observe_poses.py register-wide      # 지금 팔 자세를 SECOND_LOOK 으로 등록 (읽기만, 모터 명령 없음)
       --manual-only : 서보 명령 범위(0~180) 밖이라 명령으로 재현할 수 없는 자세도 '손으로만 맞추는 자세' 로 등록
"""
import datetime
import io
import json
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
POSE_FILE = os.path.join(HERE, "observe_poses.json")
HIST_DIR = os.path.join(HERE, "observe_poses_history")
DEFAULT_TOL = 3.0                                   # 허용 오차 (도). 서보마다
ADDR, REG_READ = 0x15, 0x30                         # dofbot_i2c 와 같은 보드 레지스터 (읽기 요청)
CMD_RANGE = [(0, 180), (0, 180), (0, 180), (0, 180), (0, 270)]     # dofbot_kin.SERVO_MIN/MAX (서보 1~5)
MODES = {"look": "LOOK", "look_left": "LEFT", "look_right": "RIGHT", "look_wide": "SECOND_LOOK"}
ORDER = ["look", "look_left", "look_right", "look_wide"]          # 화면 버튼 순서
SIDE = ("look_left", "look_right")                                # 서로 바로 가지 않고 LOOK 을 거친다


def read_first_look():
    """dofbot_arm.py 의 LOOK (import 하지 않고 소스에서 읽음 - 모터 드라이버를 올리지 않기 위해)"""
    with io.open(os.path.join(HERE, "dofbot_arm.py"), encoding="utf-8") as f:
        m = re.search(r"^LOOK\s*=\s*\[([^\]]+)\]", f.read(), re.M)
    return [float(v) for v in m.group(1).split(",")] if m else None


def load_poses():
    """{"look": {...}, 등록된 것만 "look_left" / "look_right" / "look_wide"}"""
    poses = {"look": dict(name=MODES["look"], servo=read_first_look(), source="dofbot_arm.LOOK",
                          command_reachable=True)}
    if os.path.exists(POSE_FILE):
        with io.open(POSE_FILE, encoding="utf-8") as f:
            d = json.load(f)
        for key in ORDER[1:]:
            w = d.get(key)
            if w and isinstance(w.get("servo"), list) and len(w["servo"]) == 5:
                poses[key] = dict(w, name=MODES[key])
    return poses


def set_pose(key, servo, note="", tol=DEFAULT_TOL):
    """지정한 각도를 관측 자세로 등록 (읽기 · 모터 명령 없음). 명령 범위 · 모델 자세 검사 · 다른 자세와 판별 여유 확인"""
    if key not in ("look_left", "look_right"):
        raise ValueError("set 은 look_left / look_right 만 (look 은 dofbot_arm.LOOK, look_wide 는 register-wide)")
    servo = [float(v) for v in servo]
    if len(servo) != 5 or any(not lo <= v <= hi for v, (lo, hi) in zip(servo, CMD_RANGE)):
        raise ValueError("서보 5 개, 명령 범위 안이어야 함: %s" % servo)
    import dofbot_kin as K
    import view_planner as V
    ok, why = V.check_pose(K.servo_to_q(servo)[:4])
    if not ok:
        raise ValueError("자세 검사 실패: %s" % why)
    for m, p in load_poses().items():
        if m != key:
            gap = max(abs(a - b) for a, b in zip(servo, p["servo"]))
            if gap <= 2 * tol:
                raise ValueError("%s 와 서보 최대 차이 %.1f도 <= %.0f도 (판별 모호)" % (p["name"], gap, 2 * tol))
    data = {}
    if os.path.exists(POSE_FILE):
        if not os.path.isdir(HIST_DIR):
            os.makedirs(HIST_DIR)
        with io.open(POSE_FILE, encoding="utf-8") as f:
            raw = f.read()
        with io.open(os.path.join(HIST_DIR, "observe_poses_%s.json" % datetime.datetime.now().strftime("%Y%m%d_%H%M%S")),
                     "w", encoding="utf-8") as f:
            f.write(raw)
        data = json.loads(raw)
    rec = dict(servo=servo, command_reachable=True, source="user_specified", note=note,
               registered_at=datetime.datetime.now().isoformat(), homography=None,
               homography_note="자세별 호모그래피 없음: 이 자세 사진은 검출 · 재학습용. 좌표 변환에 쓰지 않음")
    data[key] = rec
    tmp = POSE_FILE + ".tmp"
    with io.open(tmp, "w", encoding="utf-8") as f:
        f.write(json.dumps(data, ensure_ascii=False, indent=1))
    os.replace(tmp, POSE_FILE)
    return rec


# ---------------------------------------------------------------- 원시 펄스 읽기 (쓰기 없음)
def pulse_to_angle(sid, p):
    """dofbot_i2c._pos_to_angle 과 같은 식이지만 범위로 자르지 않는다 (0 도를 넘어간 값도 그대로)"""
    if sid == 5:
        return 270.0 * (p - 380) / (3700 - 380.0)
    v = 180.0 * (p - 900) / (3100 - 900.0)
    return 180.0 - v if sid in (2, 3, 4) else v


def read_pulses(dev, sids=range(1, 6)):
    """dev: dofbot_i2c.Arm_Device (bus 속성). 반환 [펄스 or None]. 읽기 요청 레지스터만 사용"""
    out = []
    for sid in sids:
        try:
            dev.bus.write_byte_data(ADDR, REG_READ + sid, 0)
            time.sleep(0.003)
            w = dev.bus.read_word_data(ADDR, REG_READ)
            p = ((w >> 8) & 0xFF) | ((w << 8) & 0xFF00)
            out.append(p if 200 <= p <= 4000 else None)          # 0 / 65535 등은 읽기 실패로
        except Exception:
            out.append(None)
    return out


def read_angles(dev):
    """[각도 (도) or None] x5"""
    return [None if p is None else round(pulse_to_angle(i + 1, p), 1) for i, p in enumerate(read_pulses(dev))]


class Reader(object):
    """dofbot_i2c.Arm_Device 를 열어 원시 펄스로 각도를 읽는다 (쓰기 함수는 쓰지 않음). 같은 프로세스 안 동시 읽기 잠금"""

    def __init__(self, enabled=True):
        import threading
        self.lock = threading.Lock()
        self.dev, self.err = None, None
        if not enabled:
            self.err = "사용 안 함 (--no-pose-check)"
            return
        try:
            from dofbot_i2c import Arm_Device
            self.dev = Arm_Device()
        except Exception as e:
            self.err = "%s: %s" % (type(e).__name__, e)

    def read(self):
        if self.dev is None:
            return None
        with self.lock:
            a = read_angles(self.dev)
        return None if all(v is None for v in a) else a


# ---------------------------------------------------------------- 판정
def classify(angles, poses, tol=DEFAULT_TOL):
    """반환 dict(match='look'|'look_wide'|None, ok_read=bool, text, errs={mode: 최대오차})
    서보 하나라도 못 읽으면 판정하지 않는다 (ok_read False)"""
    if angles is None or any(v is None for v in angles):
        bad = [] if angles is None else [i + 1 for i, v in enumerate(angles) if v is None]
        return dict(match=None, ok_read=False, angles=angles, errs={},
                    text="서보 읽기 실패%s - 저장할 수 없음" % (" (서보 %s)" % bad if bad else ""))
    errs = {}
    for mode, p in poses.items():
        errs[mode] = round(max(abs(a - b) for a, b in zip(angles, p["servo"])), 1)
    inside = [m for m, e in errs.items() if e <= tol]
    if len(inside) > 1:                                # 두 자세의 허용 범위가 겹치는 곳: 어느 쪽인지 단정하지 않음
        return dict(match=None, ok_read=True, angles=angles, errs=errs, ambiguous=True,
                    text="모호함: %s 모두 허용 범위 안 (%s) - 팔을 목표 자세로 다시 보낼 것" % (
                        "/".join(poses[m]["name"] for m in inside), ", ".join("%.1f도" % errs[m] for m in inside)))
    best = min(errs, key=errs.get) if errs else None
    if best is not None and errs[best] <= tol:
        return dict(match=best, ok_read=True, angles=angles, errs=errs,
                    text="%s (최대 오차 %.1f도)" % (poses[best]["name"], errs[best]))
    near = ", ".join("%s 와 %.1f도 차이" % (poses[m]["name"], e) for m, e in sorted(errs.items(), key=lambda kv: kv[1]))
    return dict(match=None, ok_read=True, angles=angles, errs=errs, text="등록된 관측 자세 아님 (%s)" % near)


def check_for_save(mode, angles, poses, tol=DEFAULT_TOL):
    """저장 전 검사. 반환 (ok, 이유, 판정)"""
    if mode not in MODES:
        return False, "알 수 없는 촬영 모드: %r" % mode, None
    if mode not in poses:
        how = "register-wide" if mode == "look_wide" else "set %s s1,s2,s3,s4,s5" % mode
        return False, "%s 가 아직 등록되지 않음 - python3 observe_poses.py %s" % (MODES[mode], how), None
    c = classify(angles, poses, tol)
    if not c["ok_read"]:
        return False, c["text"], c
    if c["match"] != mode:
        return False, "선택한 모드는 %s 인데 실제 팔은 %s" % (MODES[mode], c["text"]), c
    return True, "", c


# ---------------------------------------------------------------- 등록
def pair_margin(poses):
    """등록된 두 자세의 서보별 최대 차이 (도). 2 x 허용오차 이하이면 허용 범위가 겹친다"""
    if "look_wide" not in poses:
        return None
    return max(abs(a - b) for a, b in zip(poses["look"]["servo"], poses["look_wide"]["servo"]))


def register_wide(angles, manual_only=False, note=""):
    if angles is None or any(v is None for v in angles):
        raise ValueError("서보 읽기 실패 - 등록 안 함: %s" % angles)
    first = read_first_look()
    if max(abs(a - b) for a, b in zip(angles, first)) <= DEFAULT_TOL:
        raise ValueError("지금 자세가 FIRST_LOOK 과 같음 - 다른 자세로 옮긴 뒤 등록")
    out_of_range = [i + 1 for i, (v, (lo, hi)) in enumerate(zip(angles, CMD_RANGE)) if not lo <= v <= hi]
    if out_of_range and not manual_only:
        raise ValueError("서보 %s 가 명령 범위(0~180) 밖 -> 명령으로 재현 불가. 손으로만 맞출 자세면 --manual-only" % out_of_range)
    import dofbot_kin as K
    import view_planner as V
    ok, why = V.check_pose(K.servo_to_q([min(max(v, lo), hi) for v, (lo, hi) in zip(angles, CMD_RANGE)])[:4])
    rec = dict(servo=[round(v, 1) for v in angles], command_reachable=not out_of_range,
               out_of_command_range=out_of_range, model_check=dict(ok=ok, why=why),
               registered_at=datetime.datetime.now().isoformat(), source="read_from_arm (원시 펄스)",
               note=note, homography=None,
               homography_note="LOOK_WIDE 전용 호모그래피 없음: 이 자세 사진은 검출 학습용. 좌표 변환에 쓰지 않음")
    data = {}
    if os.path.exists(POSE_FILE):
        if not os.path.isdir(HIST_DIR):
            os.makedirs(HIST_DIR)
        hp = os.path.join(HIST_DIR, "observe_poses_%s.json" % datetime.datetime.now().strftime("%Y%m%d_%H%M%S"))
        with io.open(POSE_FILE, encoding="utf-8") as f:
            raw = f.read()
        with io.open(hp, "w", encoding="utf-8") as f:
            f.write(raw)
        data = json.loads(raw)
    data["look_wide"] = rec
    tmp = POSE_FILE + ".tmp"
    with io.open(tmp, "w", encoding="utf-8") as f:
        f.write(json.dumps(data, ensure_ascii=False, indent=1))
    os.replace(tmp, POSE_FILE)
    return rec


def main():
    args = sys.argv[1:]
    if not args or args[0] not in ("show", "register-wide", "set"):
        sys.exit(__doc__)
    if args[0] == "set":                                   # python3 observe_poses.py set look_left 120,110,10,10,90
        if len(args) < 3:
            sys.exit("set look_left|look_right s1,s2,s3,s4,s5")
        rec = set_pose(args[1], args[2].split(","), note=" ".join(args[3:]))
        print("%s 등록: %s" % (MODES[args[1]], json.dumps(rec, ensure_ascii=False)))
        return
    poses = load_poses()
    r = Reader(True)
    ang = r.read()
    if args[0] == "show":
        for m, p in poses.items():
            print("%-11s %-9s %s %s" % (p["name"], m, p["servo"], "" if p.get("command_reachable", True) else "(손으로만 맞춤)"))
        if "look_wide" not in poses:
            print("SECOND_LOOK 미등록")
        print("지금 팔 (원시 펄스):", ang, "->", classify(ang, poses)["text"] if r.dev else r.err)
        return
    note = ""
    if "--note" in args:
        note = args[args.index("--note") + 1]
    rec = register_wide(ang, manual_only="--manual-only" in args, note=note)
    print("SECOND_LOOK 등록:", json.dumps(rec, ensure_ascii=False))


if __name__ == "__main__":
    main()
