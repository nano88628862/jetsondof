#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""L1 객체 검출용 원본 사진 촬영 도구 (SSH 터미널 전용, 모니터 불필요)

- 클래스 순서는 같은 폴더의 obj.names 에서 읽고, 팀 기준 순서와 다르면 실행을 멈춥니다.
- 박스/글씨를 그리지 않은 카메라 원본 프레임만 저장합니다.
- 저장 위치: <이 폴더>/raw_images/<클래스>/<클래스>[_태그]_<YYYYmmdd_HHMMSS_밀리초>.jpg
- 같은 이름이 이미 있으면 덮어쓰지 않고 _1, _2 ... 를 붙입니다. (기존 파일은 절대 수정/삭제 안 함)
- 폴더 이름은 정리용일 뿐, 실제 박스 라벨은 CVAT 에서 직접 붙입니다.

사용법 (젯슨 SSH 터미널, 이 폴더에서):
  python3 capture_dataset.py list                    클래스 번호표
  python3 capture_dataset.py snap aa_battery         1장 찍고 저장 경로 출력
  python3 capture_dataset.py snap 6 -n 5 -i 1 -t vita_nocap   ID 6(defective) 5장, 1초 간격, 태그
  python3 capture_dataset.py shoot                   대화형: 클래스 고르고 Enter 로 계속 촬영
  python3 capture_dataset.py count                   클래스별 장수 / 목표 50장
  python3 capture_dataset.py pack                    CVAT 업로드용 zip 만들기 (원본은 그대로)

클래스는 이름(aa_battery) 또는 YOLO ID(0~6)로 지정합니다.
※ YOLO ID 는 0부터입니다. (LABELING_GUIDE 의 CVAT 키보드 번호 1~7 과 다름)
"""
import argparse
import os
import re
import sys
import threading
import time
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
NAMES_FILE = os.path.join(HERE, "obj.names")
RAW_DIR = os.path.join(HERE, "raw_images")
PREVIEW = os.path.join(HERE, "preview.jpg")          # 미리보기(데이터셋 아님, 계속 덮어씀)
PACK_DIR = os.path.join(HERE, "cvat_upload")
TARGET = 50
EXPECTED = ["aa_battery", "box", "eraser", "vita500_capped",
            "ping_pong_ball", "mini_paper_cup", "defective"]
JPEG_QUALITY = 95
IMG_EXT = (".jpg", ".jpeg", ".png")


# ---------------------------------------------------------------- 클래스
def load_classes():
    with open(NAMES_FILE, encoding="utf-8") as f:
        names = [l.strip() for l in f if l.strip()]
    if names != EXPECTED:
        print("[중지] obj.names 순서가 팀 기준과 다릅니다. 임의로 고치지 않습니다.")
        for i in range(max(len(names), len(EXPECTED))):
            got = names[i] if i < len(names) else "(없음)"
            exp = EXPECTED[i] if i < len(EXPECTED) else "(없음)"
            print("  ID {}: obj.names={:<16} 기준={:<16} {}".format(
                i, got, exp, "" if got == exp else "<-- 다름"))
        sys.exit(2)
    return names


def resolve_class(token, names):
    t = str(token).strip()
    if t.isdigit() and int(t) < len(names):
        return names[int(t)]
    if t in names:
        return t
    return None


def print_classes(names):
    print("YOLO ID  클래스")
    for i, n in enumerate(names):
        print("  {}      {}".format(i, n))


# ---------------------------------------------------------------- 카메라
def video_holders(dev):
    """dev 를 열고 있는 프로세스 (pid, 명령줄) 목록 (같은 사용자 프로세스만 확인 가능)"""
    out = []
    for pid in os.listdir("/proc"):
        if not pid.isdigit() or int(pid) == os.getpid():
            continue
        fd_dir = "/proc/{}/fd".format(pid)
        try:
            for fd in os.listdir(fd_dir):
                if os.readlink(os.path.join(fd_dir, fd)) == dev:
                    with open("/proc/{}/cmdline".format(pid), "rb") as f:
                        cmd = f.read().replace(b"\0", b" ").decode("utf-8", "replace").strip()
                    out.append((pid, cmd))
                    break
        except (OSError, IOError):
            continue
    return out


def open_camera(index, width, height):
    import cv2
    dev = "/dev/video{}".format(index)
    cap = cv2.VideoCapture(index)
    ok = cap.isOpened()
    if ok:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        ok, _ = cap.read()
    if not ok:
        cap.release()
        print("[오류] 카메라 {} 를 열거나 읽을 수 없습니다.".format(dev))
        if not os.path.exists(dev):
            print("  {} 가 없습니다. USB 카메라 연결을 확인하세요 (ls /dev/video*).".format(dev))
        for pid, cmd in video_holders(dev):
            print("  사용 중인 프로세스: PID {}  {}".format(pid, cmd))
            print("  -> 그 프로그램 터미널에서 Ctrl+C 로 끄거나:  kill {}".format(pid))
        sys.exit(1)
    return cap


def warm_up(cap, seconds=1.0):
    """자동 노출/화이트밸런스 안정 + 버퍼에 쌓인 옛 프레임 버리기"""
    end = time.time() + seconds
    n = 0
    while time.time() < end or n < 5:
        cap.read()
        n += 1


# ---------------------------------------------------------------- 저장
def safe_tag(tag):
    if not tag:
        return ""
    t = re.sub(r"[^A-Za-z0-9-]+", "-", tag).strip("-").lower()
    return "_" + t if t else ""


def save_frame(frame, cls, tag=""):
    """원본 프레임을 겹치지 않는 새 파일로 저장 (덮어쓰기 불가: 'xb' 모드)"""
    import cv2
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    if not ok:
        raise RuntimeError("JPEG 인코딩 실패")
    d = os.path.join(RAW_DIR, cls)
    if not os.path.isdir(d):
        os.makedirs(d)
    now = time.time()
    stamp = time.strftime("%Y%m%d_%H%M%S", time.localtime(now)) + "_{:03d}".format(int(now * 1000) % 1000)
    base = "{}{}_{}".format(cls, safe_tag(tag), stamp)
    k = 0
    while True:
        name = base + ("" if k == 0 else "_{}".format(k)) + ".jpg"
        path = os.path.join(d, name)
        try:
            with open(path, "xb") as f:
                f.write(buf.tobytes())
            return path
        except FileExistsError:
            k += 1


def count_images(cls):
    d = os.path.join(RAW_DIR, cls)
    if not os.path.isdir(d):
        return 0
    return sum(1 for f in os.listdir(d) if f.lower().endswith(IMG_EXT))


def report_saved(path, frame, cls):
    print("저장: {}  ({}x{})  [{} 누적 {}장 / 목표 {}]".format(
        path, frame.shape[1], frame.shape[0], cls, count_images(cls), TARGET))


# ---------------------------------------------------------------- 명령
def cmd_list(args, names):
    print_classes(names)


def cmd_count(args, names):
    total = 0
    print("{:<3} {:<16} {:>5}  목표 {}장".format("ID", "클래스", "장수", TARGET))
    for i, n in enumerate(names):
        c = count_images(n)
        total += c
        bar = "#" * min(c * 20 // TARGET, 20)
        print("{:<3} {:<16} {:>5}  [{:<20}] {}".format(
            i, n, c, bar, "OK" if c >= TARGET else "{}장 더".format(TARGET - c)))
    print("합계 {}장   폴더: {}".format(total, RAW_DIR))
    if os.path.isdir(RAW_DIR):
        extra = [d for d in os.listdir(RAW_DIR)
                 if d not in names and os.path.isdir(os.path.join(RAW_DIR, d))]
        if extra:
            print("※ 클래스 목록에 없는 폴더:", ", ".join(sorted(extra)))


def cmd_snap(args, names):
    cls = resolve_class(args.cls, names)
    if cls is None:
        print("[오류] 알 수 없는 클래스: {}".format(args.cls))
        print_classes(names)
        sys.exit(1)
    cap = open_camera(args.cam, args.width, args.height)
    try:
        warm_up(cap)
        for i in range(args.num):
            if i:
                time.sleep(args.interval)
                for _ in range(4):        # 대기 동안 쌓인 옛 프레임 버리기
                    cap.grab()
            ok, frame = cap.read()
            if not ok:
                print("[오류] 프레임을 읽지 못했습니다.")
                sys.exit(1)
            report_saved(save_frame(frame, cls, args.tag), frame, cls)
    finally:
        cap.release()


class Grabber(threading.Thread):
    """백그라운드에서 최신 프레임 유지 + preview.jpg 갱신"""

    def __init__(self, cap, preview_every):
        threading.Thread.__init__(self, daemon=True)
        self.cap, self.every = cap, preview_every
        self.lock = threading.Lock()
        self.frame = None
        self.seq = 0            # 새 프레임마다 +1
        self.used_seq = -1      # 마지막으로 저장한 프레임 번호
        self.running = True

    def run(self):
        import cv2
        last = 0.0
        while self.running:
            ok, f = self.cap.read()
            if not ok:
                time.sleep(0.05)
                continue
            with self.lock:
                self.frame = f
                self.seq += 1
            if self.every > 0 and time.time() - last >= self.every:
                last = time.time()
                tmp = PREVIEW + ".tmp.jpg"
                cv2.imwrite(tmp, f, [cv2.IMWRITE_JPEG_QUALITY, 70])
                os.replace(tmp, PREVIEW)

    def latest(self, timeout=2.0):
        """직전에 저장한 것과 다른 새 프레임을 반환 (같은 프레임 중복 저장 방지)"""
        end = time.time() + timeout
        while time.time() < end:
            with self.lock:
                if self.frame is not None and self.seq != self.used_seq:
                    self.used_seq = self.seq
                    return self.frame.copy()
            time.sleep(0.01)
        return None


SHOOT_HELP = """
  Enter      현재 클래스로 1장 촬영
  +5         5장 연속 촬영 (기본 1초 간격, 숫자 변경 가능)
  0~6/이름   클래스 변경 (YOLO ID 기준: 0=aa_battery ... 6=defective)
  t 태그     파일명 태그 지정 (예: t vita_nocap) / 't' 만 입력하면 태그 해제
  c          클래스별 장수 보기
  h          도움말     q  종료 (Ctrl+C 도 가능)"""


def cmd_shoot(args, names):
    cls = resolve_class(args.cls, names) if args.cls is not None else None
    tag = args.tag or ""
    cap = open_camera(args.cam, args.width, args.height)
    g = Grabber(cap, args.preview)
    g.start()
    ready_at = time.time() + 1.0
    print("카메라 준비 완료. 미리보기 파일(데이터셋 아님, {}초마다 갱신): {}".format(args.preview, PREVIEW))
    print(SHOOT_HELP)
    print_classes(names)
    try:
        while True:
            if cls is None:
                s = input("\n촬영할 클래스 번호/이름 > ").strip()
                if s.lower() == "q":
                    break
                cls = resolve_class(s, names)
                if cls is None:
                    print("알 수 없는 클래스입니다.")
                continue
            s = input("\n[{} (ID {}){}  {}장]  Enter=촬영 > ".format(
                cls, names.index(cls), "  태그=" + safe_tag(tag)[1:] if tag else "",
                count_images(cls))).strip()
            if s == "":
                shots = 1
            elif s.lower() == "q":
                break
            elif s.lower() in ("h", "?"):
                print(SHOOT_HELP)
                continue
            elif s.lower() == "c":
                cmd_count(args, names)
                continue
            elif s.lower() == "t" or s.lower().startswith("t "):
                tag = s[1:].strip()
                print("태그: {}".format(safe_tag(tag)[1:] or "(없음)"))
                continue
            elif re.match(r"^\+\d+$", s):
                shots = int(s[1:])
            else:
                new = resolve_class(s, names)
                if new is None:
                    print("알 수 없는 입력입니다. h = 도움말")
                else:
                    cls = new
                    print(">> 클래스 변경: {} (ID {})".format(cls, names.index(cls)))
                continue
            while time.time() < ready_at:
                time.sleep(0.05)
            for i in range(shots):
                if i:
                    time.sleep(args.interval)
                frame = g.latest()
                if frame is None:
                    print("[오류] 2초 동안 새 프레임이 없습니다. 카메라 연결을 확인하세요.")
                    break
                report_saved(save_frame(frame, cls, tag), frame, cls)
    except (KeyboardInterrupt, EOFError):
        print()
    finally:
        g.running = False
        g.join(timeout=2)
        cap.release()
    cmd_count(args, names)


def cmd_pack(args, names):
    files = []
    for n in names:
        d = os.path.join(RAW_DIR, n)
        if os.path.isdir(d):
            files += [os.path.join(d, f) for f in sorted(os.listdir(d))
                      if f.lower().endswith(IMG_EXT)]
    if not files:
        print("raw_images 에 사진이 없습니다.")
        sys.exit(1)
    seen = set()
    for p in files:
        b = os.path.basename(p)
        if b in seen:
            print("[중지] 파일명 중복: {} (zip 안에서 겹칠 수 있어 중단)".format(b))
            sys.exit(1)
        seen.add(b)
    if not os.path.isdir(PACK_DIR):
        os.makedirs(PACK_DIR)
    out = os.path.join(PACK_DIR, time.strftime("l1_raw_%Y%m%d_%H%M%S.zip"))
    with zipfile.ZipFile(out, "x", zipfile.ZIP_STORED) as z:   # 'x': 기존 zip 덮어쓰기 금지
        for p in files:
            z.write(p, os.path.basename(p))
    print("zip 생성: {}  ({}장, {:.1f} MB)".format(out, len(files), os.path.getsize(out) / 1e6))
    print("원본 사진은 raw_images 에 그대로 있습니다.")


def main():
    p = argparse.ArgumentParser(description="L1 원본 사진 촬영 도구 (SSH 전용)")
    p.add_argument("--cam", type=int, default=0, help="카메라 번호 (기본 0 = /dev/video0)")
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=480)
    sub = p.add_subparsers(dest="cmd")
    sub.add_parser("list", help="클래스 번호표")
    sub.add_parser("count", help="클래스별 장수")
    sub.add_parser("pack", help="CVAT 업로드용 zip 생성")
    s = sub.add_parser("snap", help="바로 촬영 (화면/키 입력 없음)")
    s.add_argument("cls", help="클래스 이름 또는 YOLO ID(0~6)")
    s.add_argument("-n", "--num", type=int, default=1, help="장수 (기본 1)")
    s.add_argument("-i", "--interval", type=float, default=1.0, help="간격 초 (기본 1)")
    s.add_argument("-t", "--tag", default="", help="파일명 태그 (예: vita_nocap)")
    s = sub.add_parser("shoot", help="대화형 촬영 (SSH 터미널에서 Enter)")
    s.add_argument("cls", nargs="?", default=None, help="시작 클래스 (생략 시 물어봄)")
    s.add_argument("-t", "--tag", default="")
    s.add_argument("-i", "--interval", type=float, default=1.0, help="+N 연속 촬영 간격")
    s.add_argument("--preview", type=float, default=0.5, help="preview.jpg 갱신 주기 초 (0=끔)")
    args = p.parse_args()
    if not args.cmd:
        p.print_help()
        sys.exit(0)
    names = load_classes()
    {"list": cmd_list, "count": cmd_count, "snap": cmd_snap,
     "shoot": cmd_shoot, "pack": cmd_pack}[args.cmd](args, names)


if __name__ == "__main__":
    main()
