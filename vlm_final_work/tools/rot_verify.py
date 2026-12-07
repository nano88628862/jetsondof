#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""베이스 회전 다중 관측 검증: LOOK 의 H.npy + 베이스 회전 (BASE_GAIN) 으로 70 / 90 / 110 도 좌표가 맞는지
(기존 코드 · H.npy · LOOK · BASE_GAIN · 안전 계층은 바꾸지 않는다. 결과는 log/rot_verify/<시각>/ 에 새로 저장)

  cd ~/project/vlm
  python3 tools/rot_verify.py check                       # 모터 없음: 카메라 점유 · 팔 자세 · 이동 계획 · 경로 검사
  python3 tools/rot_verify.py capture                     # 모터: 서보 1 만 90 -> 70 -> 110 -> 90, 자세마다 ArUco 촬영
  python3 tools/rot_verify.py capture --yolo --obj cube:69 "table tennis ball:79"
                                                          #   물체를 그 마커 중심 위에 올려 두고 YOLO 좌표도 기록
  python3 tools/rot_verify.py analyze log/rot_verify/<시각>   # 모터 없음: 오차 · 회전 이득 · 관측 범위 · 사각지대
  python3 tools/rot_verify.py analyze log/base_sweep            # 예전 (12-03) 자료도 같은 방법으로
  python3 tools/rot_verify.py point --s1 110 --ids 69 79 84     # 모터: 그 자세에서 구한 좌표 20 mm 위로 그리퍼 끝 이동
                                                                #   (팔 기구학까지 포함한 절대 오차를 눈 · 자로 확인)

안전: 시작 자세가 LOOK (3 도 이내) 이 아니면 중단. 서보 1 만 바꾸고 나머지는 LOOK 그대로. 서보 1 은 60~120 만.
      이동마다 서보를 다시 읽어 확인 (읽기 실패면 중단). 끝나면 LOOK 복귀. 카메라를 다른 프로그램이 쓰고 있으면 시작 안 함.
"""
from __future__ import print_function

import argparse
import glob
import json
import os
import subprocess
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
os.chdir(HERE)
import calib_board as B  # noqa: E402
import calib_homography as CH  # noqa: E402
import homography_move as HM  # noqa: E402

OUT = os.path.join(HERE, "log", "rot_verify")
S1_RANGE = (60, 120)
LOOK_TOL = 3.0
SETTLE = 1.5
BOX_KEEP_OUT = 70.0          # 상자 중심 이 반경 안은 작업 영역에서 뺀다 (mm)
OBJ_R = 25.0                 # '물체 전체가 화면에 들어옴' 판정에 쓰는 물체 반경 (mm, 바닥 기준 근사)
GRID = 5.0


def read_look():
    import io
    import re
    with io.open(os.path.join(HERE, "dofbot_arm.py"), encoding="utf-8") as f:
        m = re.search(r"^LOOK\s*=\s*\[([^\]]+)\]", f.read(), re.M)
    return [float(v) for v in m.group(1).split(",")]


LOOK = read_look()


# ================================================================ 공통
def camera_users():
    try:
        out = subprocess.check_output("fuser /dev/video0 2>/dev/null", shell=True).decode().split()
    except subprocess.CalledProcessError:
        return []
    users = []
    for pid in out:
        pid = pid.strip().rstrip("m")
        if pid.isdigit() and int(pid) != os.getpid():
            try:
                with open("/proc/%s/cmdline" % pid, "rb") as f:
                    users.append((pid, f.read().replace(b"\0", b" ").decode().strip()))
            except IOError:
                pass
    return users


def stop_if_camera_busy():
    users = camera_users()
    if users:
        msg = "\n".join("  PID %s  %s" % u for u in users)
        sys.exit("[중지] 카메라를 다른 프로그램이 쓰고 있음:\n%s\n  웹 서버면 먼저 끄기: pkill -TERM -f \"^python3 (-u )?command_web.py\"" % msg)


def read_servo(arm):
    dev = getattr(arm, "_arm", None)
    if dev is None:
        return None
    try:
        s = [dev.Arm_serial_servo_read(i) for i in range(1, 6)]
    except Exception:
        return None
    return None if any(v is None for v in s) else [float(v) for v in s]


def rot_of(s1):
    return HM.BASE_GAIN * (float(s1) - LOOK[0])


def to_base_rot(H, u, v, h, cam, rot):
    x0, y0 = HM.to_base(H, u, v, h, cam)
    c, s = np.cos(np.radians(rot)), np.sin(np.radians(rot))
    return c * x0 - s * y0, s * x0 + c * y0


def board_ids():
    return list(range(50, 98))


def _valid(i):
    return 50 <= i <= 97                      # calib_board_A4.pdf (calib_board.py) 의 마커 id


def plan_check(seq):
    """서보 1 만 바뀌는 구간: 서보 범위 + view_planner 작업대 · 베이스 기둥 기준"""
    import dofbot_kin as K
    import view_planner as V
    out = []
    prev = list(LOOK)
    for s1 in seq:
        nxt = [float(s1)] + list(LOOK[1:])
        ok, why = V.path_safe(prev, nxt)
        out.append((s1, ok, why))
        prev = nxt
    return out


# ================================================================ check (모터 없음)
def cmd_check(a):
    print("LOOK", LOOK, "| BASE_GAIN", HM.BASE_GAIN, "| H.npy", time.ctime(os.path.getmtime("H.npy")))
    users = camera_users()
    print("카메라:", "비어 있음" if not users else "; ".join("PID %s %s" % u for u in users))
    import dofbot_arm as arm
    s = read_servo(arm)
    if s is None:
        print("팔 자세: 읽기 실패 -> capture 불가")
    else:
        err = max(abs(x - y) for x, y in zip(s, LOOK))
        print("팔 자세:", s, "LOOK 과 최대 %.1f 도 -> %s" % (err, "OK" if err <= LOOK_TOL else "LOOK 아님 (capture 불가)"))
    seq = list(a.s1) + [LOOK[0]]
    print("이동 계획 (서보 1 만):", " -> ".join("%g" % v for v in [LOOK[0]] + seq))
    for s1, ok, why in plan_check(seq):
        print("  서보 1 = %3g : %s" % (s1, "경로 OK" if ok else "거부: " + why))
    print("보드 마커 id %d~%d, 중심 x %.0f~%.0f, y %.0f~%.0f mm" % (
        min(board_ids()), max(board_ids()), min(B.marker_center(i)[0] for i in board_ids()),
        max(B.marker_center(i)[0] for i in board_ids()), min(B.marker_center(i)[1] for i in board_ids()),
        max(B.marker_center(i)[1] for i in board_ids())))


# ================================================================ capture / point (모터)
def start_arm(a):
    stop_if_camera_busy()
    for s1 in a.s1:
        if not S1_RANGE[0] <= s1 <= S1_RANGE[1]:
            sys.exit("서보 1 은 %d~%d 만: %g" % (S1_RANGE + (s1,)))
    import dofbot_arm as arm
    s = read_servo(arm)
    if s is None:
        sys.exit("[중지] 서보 자세 읽기 실패 -> 이동하지 않음")
    if max(abs(x - y) for x, y in zip(s, LOOK)) > LOOK_TOL:
        sys.exit("[중지] 팔이 LOOK %s 이 아님 (현재 %s). 먼저 python3 tools/pose_move.py look --go" % (LOOK, s))
    for s1, ok, why in plan_check(list(a.s1) + [LOOK[0]]):
        if not ok:
            sys.exit("[중지] 서보 1 = %g 경로 검사 거부: %s" % (s1, why))
    if not a.yes:
        ans = input("보정판이 제자리에 있고, 팔이 도는 반경(약 30 cm) 안에 손 · 키 큰 물체가 없나요? (yes 입력) ")
        if ans.strip().lower() != "yes":
            sys.exit("취소")
    return arm


def goto_s1(arm, s1):
    pose = [float(s1)] + list(LOOK[1:])
    arm.move_pose(pose)
    time.sleep(SETTLE)
    s = read_servo(arm)
    if s is None:
        raise RuntimeError("서보 읽기 실패 (서보 1 = %g)" % s1)
    if abs(s[0] - s1) > LOOK_TOL or max(abs(x - y) for x, y in zip(s[1:], LOOK[1:])) > LOOK_TOL:
        raise RuntimeError("명령 자세 %s 와 실제 %s 가 다름" % (pose, s))
    return s


def grab(cap, n=8):
    img = None
    for _ in range(n):
        ok, f = cap.read()
        if ok and f is not None:
            img = f
    return img


def cmd_capture(a):
    import vision as Vi
    arm = start_arm(a)
    out = os.path.join(OUT, time.strftime("%Y%m%d_%H%M%S"))
    os.makedirs(out)
    det = None
    if a.yolo:
        import run_command as RC
        hm = RC.hm_args(False, True, 0.5)
        det, classes = HM.make_det(hm)
    cap = Vi.open_camera(0)
    seq = [LOOK[0]] + list(a.s1) + [LOOK[0]]          # 마지막 LOOK = 반복 정밀도 확인
    try:
        for i, s1 in enumerate(seq):
            s = goto_s1(arm, s1)
            img = grab(cap)
            if img is None:
                print("촬영 실패 s1=%g" % s1)
                continue
            tag = "%02d_s1_%d" % (i, s1)
            cv2.imwrite(os.path.join(out, tag + ".jpg"), img)
            found = CH.detect_aruco(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
            rec = dict(pose=[float(s1)] + list(LOOK[1:]), servo_read=s, markers={str(k): v.tolist() for k, v in found.items()})
            if det is not None:
                rows, vis = HM.detect_view(img, det, classes, np.load("H.npy"), HM.look_cam(arm), hm, rot_of(s1))
                rec["objects"] = [dict(name=r[1], conf=round(float(r[0].conf), 3), box=[round(b, 1) for b in r[0].box],
                                       x=round(r[3], 1), y=round(r[4], 1), h=r[2]["h"], edge=r[5].get("edge", 0))
                                  for r in rows]
                cv2.imwrite(os.path.join(out, tag + "_yolo.jpg"), vis)
            with open(os.path.join(out, tag + ".json"), "w") as fp:
                json.dump(rec, fp)
            print("%s 서보 %s  마커 %d 개%s" % (tag, s, len(found), ("  물체 %d 개" % len(rec["objects"])) if det else ""))
    finally:
        cap.release()
        if det is not None:
            det.close()
        print("LOOK 복귀", LOOK)
        arm.move_pose(LOOK)
    if a.obj:
        with open(os.path.join(out, "objects_truth.json"), "w") as fp:
            json.dump(a.obj, fp, ensure_ascii=False)
    print("저장:", out, "\n분석: python3 tools/rot_verify.py analyze", os.path.relpath(out, HERE))


def cmd_point(a):
    import vision as Vi
    if len(a.s1) != 1:
        sys.exit("point 는 --s1 하나만")
    arm = start_arm(a)
    H = np.load("H.npy")
    cam = HM.look_cam(arm)
    cap = Vi.open_camera(0)
    try:
        goto_s1(arm, a.s1[0])
        img = grab(cap)
    finally:
        cap.release()
    found = CH.detect_aruco(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)) if img is not None else {}
    ids = [i for i in (a.ids or sorted(found)) if i in found and _valid(i)][:5]
    try:
        for k in ids:
            u, v = np.mean(found[k], axis=0)
            x, y = to_base_rot(H, u, v, 0.0, cam, rot_of(a.s1[0]))
            gx, gy = B.marker_center(k)
            print("id %d: 계산 (%.1f, %.1f) / 보드 (%.1f, %.1f) -> 차이 %.1f mm. 그리퍼 끝 %.0f mm 위로, %.0f 초"
                  % (k, x, y, gx, gy, np.hypot(x - gx, y - gy), a.z, a.pause))
            if not arm.move_xyz(x, y, a.z):
                print("  갈 수 없음 (IK)")
                continue
            time.sleep(a.pause)
            arm.move_xyz(x, y, a.z + 40)
    finally:
        print("LOOK 복귀")
        arm.move_pose(LOOK)


# ================================================================ analyze (모터 없음)
def view_quad(H, cam, rot, h=0.0):
    pts = [(0, 0), (639, 0), (639, 479), (0, 479)]
    return np.array([to_base_rot(H, u, v, h, cam, rot) for u, v in pts])


def inside(poly, x, y):
    return cv2.pointPolygonTest(poly.astype(np.float32).reshape(-1, 1, 2), (float(x), float(y)), True)


def workspace():
    """집을 수 있는 바닥 점 (큐브 파라미터로 HM.plan_pick 이 IK 를 찾는 곳). 상자 주변 · 베이스 근처 제외"""
    import run_command as RC

    class ArmStub(object):
        MARGIN = 3.0
    hm = RC.hm_args(False, True, 0.5)
    p = HM.params_for("cube", hm)
    pts = []
    for x in np.arange(40, 331, GRID):
        for y in np.arange(-260, 261, GRID):
            if np.hypot(x, y) < 90:
                continue
            if min(np.hypot(x - bx, y - by) for bx, by in (HM.BOX_LEFT, HM.BOX_RIGHT)) < BOX_KEEP_OUT:
                continue
            g = HM.grasp_tip(ArmStub, x, y, p["h"] / 2.0, p["grasp_depth"], p["reach"])
            if g is not None:
                pts.append((x, y))
    return np.array(pts)


def cmd_analyze(a):
    d = a.dir
    files = sorted(f for f in glob.glob(os.path.join(d, "*.json")) if not f.endswith("objects_truth.json"))
    if not files:
        sys.exit("%s 에 자세별 json 없음" % d)
    H = np.load("H.npy")
    import view_planner as V
    import dofbot_kin as K
    cam = tuple(float(v) for v in V.chain(K.servo_to_q(LOOK))["cam"])
    print("자료 %s (%d 장) | H.npy %s | BASE_GAIN %.2f | 렌즈 %s" % (d, len(files), time.ctime(os.path.getmtime("H.npy")),
                                                              HM.BASE_GAIN, np.round(cam)))
    print("\n[1] 바닥 마커 좌표 오차 (보드 실제 좌표 기준 = 절대 오차, h = 0)")
    print("  %-12s %5s %6s %6s %6s %6s   %s" % ("자세", "마커", "평균", "중앙", "최대", "p90", "치우침 (dx, dy) / 맞춘 이득"))
    per_s1 = {}
    for f in files:
        rec = json.load(open(f))
        s1 = rec["pose"][0]
        rot = rot_of(s1)
        errs, d0, g = [], [], []
        for mid, corners in rec["markers"].items():
            mid = int(mid)
            if not _valid(mid):
                continue
            u, v = np.mean(np.array(corners), axis=0)
            x, y = to_base_rot(H, u, v, 0.0, cam, rot)
            gx, gy = B.marker_center(mid)
            errs.append(np.hypot(x - gx, y - gy))
            d0.append((x - gx, y - gy))
            g.append((HM.to_base(H, u, v, 0.0, cam), (gx, gy)))
        if not errs:
            continue
        e = np.array(errs)
        dd = np.mean(d0, axis=0)
        fit = ""
        if abs(s1 - LOOK[0]) > 1:                               # 원점 둘레 회전각 최소제곱 -> 실제 이득
            num = sum(p[0] * q[1] - p[1] * q[0] for p, q in g)
            den = sum(p[0] * q[0] + p[1] * q[1] for p, q in g)
            ang = np.degrees(np.arctan2(num, den))
            fit = "  이득 %.3f (회전 %.1f 도)" % (ang / (s1 - LOOK[0]), ang)
        print("  s1=%-9g %5d %6.1f %6.1f %6.1f %6.1f   (%+.1f, %+.1f)%s" % (
            s1, len(e), e.mean(), np.median(e), e.max(), np.percentile(e, 90), dd[0], dd[1], fit))
        per_s1.setdefault(s1, []).extend(errs)
    if LOOK[0] in per_s1:
        base = np.mean(per_s1[LOOK[0]])
        print("  -> LOOK 대비 평균 오차 증가: " + ", ".join(
            "s1=%g %+.1f mm" % (s, np.mean(v) - base) for s, v in sorted(per_s1.items()) if s != LOOK[0]))

    truth = {}
    tf = os.path.join(d, "objects_truth.json")
    if os.path.exists(tf):
        for item in json.load(open(tf)):
            name, _, mid = item.rpartition(":")
            truth[name] = B.marker_center(int(mid))
    if truth:
        print("\n[2] 물체 좌표 오차 (마커 중심 위에 올린 물체, YOLO bbox 중심 + 높이 보정 = 실제 집는 좌표)")
        for f in files:
            rec = json.load(open(f))
            for name, (gx, gy) in truth.items():
                c = [o for o in rec.get("objects", []) if o["name"].split(":")[0] == name]
                if not c:
                    print("  s1=%-4g %-18s 검출 안 됨" % (rec["pose"][0], name))
                    continue
                o = min(c, key=lambda o: np.hypot(o["x"] - gx, o["y"] - gy))
                print("  s1=%-4g %-18s (%.0f, %.0f) vs 실제 (%.0f, %.0f) -> %.1f mm%s" % (
                    rec["pose"][0], name, o["x"], o["y"], gx, gy, np.hypot(o["x"] - gx, o["y"] - gy),
                    "  (화면 가장자리)" if o.get("edge") else ""))

    print("\n[3] 관측 범위 (H.npy 화면 네 귀퉁이 -> 바닥, 회전 적용)")
    s1s = sorted(set(json.load(open(f))["pose"][0] for f in files)) or [70, 90, 110]
    quads = {}
    for s1 in s1s:
        q = view_quad(H, cam, rot_of(s1))
        quads[s1] = q
        print("  s1=%-4g 귀퉁이 %s  면적 %.0f cm2" % (s1, [tuple(int(round(v)) for v in p) for p in q],
                                                cv2.contourArea(q.astype(np.float32)) / 100.0))
    ws = workspace()
    vis_c = {s1: np.array([inside(q, x, y) >= 0 for x, y in ws]) for s1, q in quads.items()}
    vis_f = {s1: np.array([inside(q, x, y) >= OBJ_R for x, y in ws]) for s1, q in quads.items()}
    any_c = np.any(list(vis_c.values()), axis=0)
    any_f = np.any(list(vis_f.values()), axis=0)
    cell = GRID * GRID / 100.0
    print("  집을 수 있는 바닥 (큐브 IK, 상자 · 베이스 주변 제외): %.0f cm2" % (len(ws) * cell))
    for s1 in s1s:
        print("    s1=%-4g 중심이 보임 %.0f cm2 (%.0f%%), 물체 전체(반경 %.0f mm)가 들어옴 %.0f cm2 (%.0f%%)" % (
            s1, vis_c[s1].sum() * cell, 100.0 * vis_c[s1].mean(), OBJ_R, vis_f[s1].sum() * cell, 100.0 * vis_f[s1].mean()))
    print("    합집합       중심이 보임 %.0f cm2 (%.0f%%), 물체 전체가 들어옴 %.0f cm2 (%.0f%%)" % (
        any_c.sum() * cell, 100.0 * any_c.mean(), any_f.sum() * cell, 100.0 * any_f.mean()))
    blind = ws[~any_c]
    if len(blind):
        print("  사각지대 (어느 자세에서도 중심이 안 보이는 집기 가능 영역): x %d~%d mm 중 가까운 쪽 x<%d: %.0f cm2, 먼 쪽: %.0f cm2"
              % (blind[:, 0].min(), blind[:, 0].max(), 150, (blind[:, 0] < 150).sum() * cell,
                 (blind[:, 0] >= 150).sum() * cell))
    print("\n[4] 지도 (위 = 먼 쪽 x 큼, 왼쪽 = 로봇 왼쪽 +y).  L=LOOK  <=110 에서만  >=70 에서만  .=사각지대  B=상자")
    wset = set((int(round(x)), int(round(y))) for x, y in ws)
    for x in range(330, 39, -10):
        line = ""
        for y in range(260, -261, -10):
            if min(np.hypot(x - bx, y - by) for bx, by in (HM.BOX_LEFT, HM.BOX_RIGHT)) < 30:
                line += "B"
                continue
            if (x, y) not in wset:
                line += " "
                continue
            ch = "."
            if inside(quads.get(LOOK[0], quads[s1s[0]]), x, y) >= 0:
                ch = "L"
            else:
                for s1, sym in ((110, "<"), (70, ">")):
                    if s1 in quads and inside(quads[s1], x, y) >= 0:
                        ch = sym
                        break
            line += ch
        print("  x=%3d %s" % (x, line))


def main():
    ap = argparse.ArgumentParser(description="베이스 회전 다중 관측 검증")
    sub = ap.add_subparsers(dest="cmd")
    for name in ("check", "capture", "point"):
        p = sub.add_parser(name)
        p.add_argument("--s1", type=float, nargs="+", default=[70.0, 110.0], help="LOOK 다음에 볼 서보 1 각도")
        p.add_argument("--yes", action="store_true", help="시작 확인 질문 생략")
        if name == "capture":
            p.add_argument("--yolo", action="store_true", help="자세마다 YOLO 물체 좌표도 기록")
            p.add_argument("--obj", nargs="*", default=[], help="물체:마커id (물체를 그 마커 중심 위에 올려 둠)")
        if name == "point":
            p.add_argument("--ids", type=int, nargs="*", default=None)
            p.add_argument("--z", type=float, default=20.0)
            p.add_argument("--pause", type=float, default=5.0)
    p = sub.add_parser("analyze")
    p.add_argument("dir")
    a = ap.parse_args()
    if a.cmd == "point" and a.z < 10:
        sys.exit("--z 는 10 mm 이상")
    {"check": cmd_check, "capture": cmd_capture, "point": cmd_point, "analyze": cmd_analyze}.get(
        a.cmd, lambda _a: ap.print_help())(a)


if __name__ == "__main__":
    main()
