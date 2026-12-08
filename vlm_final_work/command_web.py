# -*- coding: utf-8 -*-
"""웹 자연어 명령 인터페이스 - 브라우저에서 한국어 명령 -> YOLO 장면 -> 계획기(Gemini 등) JSON -> validator -> 실행기

run_command.py 의 흐름 (관측 · ROI · 장면 · 영상 · 검증 · 로그) 을 함수 그대로 재사용하고, 입력만 웹으로 바꾼 것.

실행 (Jetson, ~/project/vlm.  카메라를 쓰는 다른 프로그램(detect_web / live_web / capture_web)은 먼저 끌 것)
    노트북: planner_server.py + 역방향 터널 (ssh -N -R 8765:127.0.0.1:8765 nano8@<젯슨IP>)  - 기존 그대로
    PYTHONIOENCODING=utf-8 python3 command_web.py            # 127.0.0.1:8095 (Jetson 안에서만 열림)
    노트북 PowerShell: ssh -N -L 8095:127.0.0.1:8095 nano8@<젯슨IP>   -> 브라우저 http://127.0.0.1:8095

구조
    - 카메라 + YOLO(TensorRT) 는 '작업 스레드' 하나만 연다/쓴다. 평소에는 미리보기 프레임을 만들고,
      명령이 들어오면 미리보기를 멈추고 같은 카메라로 관측한다 -> 카메라 중복 점유 없음, CUDA 컨텍스트도 한 스레드
    - 명령은 한 번에 하나만 (작업 중 새 명령은 409 거절). 명령 문자열은 JSON 으로만 다루고 셸로 실행하지 않는다
    - 작업: nl = L3/L4 자연어 (계획기 -> validator -> 실행기), l2 = 고정 분류 (계획기 없이 규칙 -> 실행기)
    - 실행기: robot_executor.Executor (공통). dry = 재검출 · IK · 경로 사전 점검까지 (모터 명령 없음, 기본),
      go = 실제 구동. go 는 --allow-go 로 시작한 서버 + 화면의 '실제 구동 활성화' 체크가 모두 있어야 받는다
      PYTHONIOENCODING=utf-8 python3 command_web.py --allow-go      # 실제 구동을 선택 가능하게 (기본 선택은 여전히 Dry-run)
    - 정지: POST /api/stop (화면 '정지' 버튼) -> 다음 모터 명령 전에 멈추고 LOOK 복귀만 허용
    - 관측은 hm_args(go=False) = dry 이므로 HM.observe 가 팔을 LOOK 으로 옮기지 않는다.
      팔이 LOOK 이 아니면 (3도 초과) 관측하지 않고 오류만 낸다 (좌표가 틀리므로)
"""
from __future__ import print_function

import argparse
import collections
import io
import json
import os
import queue
import signal
import sys
import threading
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.chdir(HERE)                                   # H.npy · log/ 를 상대 경로로 쓰는 기존 코드와 같게

import cv2  # noqa: E402
import requests  # noqa: E402

import numpy as np  # noqa: E402

import homography_move as HM  # noqa: E402
import multi_view as MV  # noqa: E402
import robot_executor as RX  # noqa: E402
import run_command as RC  # noqa: E402
import vla_bridge as VB  # noqa: E402  (14주차 팀 기능: 규칙 계획 대체 · 불량 v2 · 검사기 · sim14)
from validator import validate, mentioned_classes  # noqa: E402
from web_view import WebView, TeeStdout  # noqa: E402

PLANNER_URL = RC.PLANNER_URL                     # http://127.0.0.1:8765 (역방향 터널)
PLANNER_TIMEOUT = float(os.environ.get("PLANNER_TIMEOUT", "20"))   # 초. 2026-12-08: 60 -> 20 (Gemini p95 7 s, 20 s 초과 157 회 중 2 회 -> 규칙 계획기 대체)
MAX_CMD_LEN = 200
LOOK_TOL = 3.0                                   # run_command 와 같은 기준 (도)


# ================================================================ 실행기 (L3 / L4 확장 지점)
def describe_steps(plan, objects, boxes):
    """계획 단계를 사람이 읽는 문장으로 (run_command 출력과 같은 내용)"""
    by_id = {o["id"]: o for o in objects}
    out = []
    for i, st in enumerate(plan.get("steps") or []):
        o = by_id.get(st.get("object_id"), {"id": st.get("object_id"), "name": "?", "x": 0, "y": 0})
        if st.get("action", "place") == "hold":
            out.append(u"%d. id %s %s (%s, %s) mm -> 집어 들고 멈춤" % (i + 1, o["id"], o["name"], o["x"], o["y"]))
        else:
            out.append(u"%d. id %s %s (%s, %s) mm -> %s 박스 %s" % (i + 1, o["id"], o["name"], o["x"], o["y"],
                                                                 st.get("box"), list(boxes.get(st.get("box"), ()))))
    return out


KO_NAME = {"Vita 500": u"비타500", "battery": u"건전지", "cube": u"큐브", "eraser": u"지우개", "paper cup": u"종이컵",
           "table tennis ball": u"탁구공"}
KO_SUB = {"vita": u"비타500", "cup": u"종이컵", "ball": u"탁구공", "cube": u"큐브"}
BOX_KO = {"left": u"왼쪽 박스", "right": u"오른쪽 박스", "center": u"가운데 박스"}


def ko_name(label):
    base, _, sub = (label or u"").partition(":")
    if base == "defective item":
        return u"불량 " + KO_SUB.get(sub, u"물체")
    return KO_NAME.get(base, label or u"?")


def result_sentence(st):
    """R5 최종 결과 문장: 실행기의 실제 결과 (exec.tasks 상태) 만 쓴다. 계획 · Gemini 문장은 쓰지 않음.
    성공 = 실제 구동에서 '완료' (놓은 뒤 원래 자리 비었음 확인) 또는 '들고 정지' (파지 확인). 미확인 · Dry-run 은 성공 아님"""
    if not st:
        return None
    go = st.get("mode") == "go"
    ok, dry, unv, fail, hold, cut = [], [], [], [], [], []
    for t in st.get("tasks") or []:
        state = t.get("state")
        if state == u"대상 아님":
            continue
        name = ko_name(t.get("label") or t.get("target"))
        box = t.get("box")
        to = (u"%s 집어 들고 정지" % name) if box in (None, "none") else (u"%s → %s" % (name, BOX_KO.get(box, box)))
        why = (t.get("detail") or u"").replace(u"\n", u" ")
        why = (u" (%s)" % (why[:60] + (u"…" if len(why) > 60 else u""))) if why else u""
        if go and state in (u"완료", u"들고 정지"):
            ok.append(to)
        elif state == u"dry 통과":
            dry.append(to)
        elif state == u"미확인":
            unv.append(to)
        elif state == u"실패":
            fail.append(name + why)
        elif state in (u"보류", u"차단", u"경로 막힘"):
            hold.append(name + why)
        else:                                                     # 시간 초과 · 정지 · 중단 · 센서 오류 · 진행 중 끊김
            cut.append(u"%s (%s)" % (name, state))
    parts = []
    if ok:
        parts.append(u"성공 %d: %s (놓은 뒤 원래 자리 비었음 확인)" % (len(ok), u", ".join(ok)))
    if dry:
        parts.append(u"Dry-run 사전 점검 통과 %d (실제로 옮기지 않음): %s" % (len(dry), u", ".join(dry)))
    if unv:
        parts.append(u"미확인 %d (놓았지만 원래 자리 확인 못 함 - 성공으로 세지 않음): %s" % (len(unv), u", ".join(unv)))
    if fail:
        parts.append(u"실패 %d: %s" % (len(fail), u", ".join(fail)))
    if hold:
        parts.append(u"보류 %d (파지 안 함): %s" % (len(hold), u", ".join(hold)))
    if cut:
        parts.append(u"중단 %d: %s" % (len(cut), u", ".join(cut)))
    if st.get("result") in ("timeout", "stopped", "aborted", "sensor_error", "error") and st.get("reason"):
        parts.append(u"작업 중단 사유: %s" % st["reason"])
    if not parts:
        parts.append(u"처리한 물체 없음" + (u" (%s)" % st["reason"] if st.get("reason") else u""))
    return (u"결과 (%s): " % (u"실제 구동" if go else u"Dry-run, 모터 없음")) + u" / ".join(parts)


MODES = ("dry", "scan", "go")                    # dry = 모터 없음 (사전 점검까지), scan = 베이스 회전 관측 · 통합 · 계획까지
                                                 # (파지 없음), go = 관측 + 계획 + 허용된 실제 파지. scan / go 는 --allow-go + 화면 확인
TASKS = ("nl", "l2", "view", "fullscan", "home")  # nl = L3/L4 자연어, l2 = 고정 분류, view = 한 자세 관측, fullscan = 전체 탐색,
                                                 # home = LOOK 복귀 (베이스 회전 자세에서만)
OBS_MODES = ("look", "auto")                     # look = 기존 LOOK 한 장, auto = 필요할 때 베이스 회전 다중 관측
ALLOW_GO = False                                 # main 에서 --allow-go 로만 켠다
# L4 형 명령 (수량 · 순서 · 조건 · 제외 · 전체) -> 계획 전에 전체 탐색
FULL_SCAN_WORDS = (u"전부", u"모두", u"모든", u"다 ", u"전체", u"나머지", u"빼고", u"제외", u"말고", u"두 개", u"세 개",
                   u"2개", u"3개", u"개씩", u"먼저", u"다음", u"순서", u"그리고", u"하고", u"남은", u"각각", u"종류별")


def needs_full_scan(cmd):
    c = (cmd or u"") + u" "
    return any(w in c for w in FULL_SCAN_WORDS)


def _vision():
    import vision as Vi
    return Vi


def camera_ctrl(cam, mode):
    """exposure_auto_priority: keep = 바꾸지 않고 읽기만, 0/1 = 설정. detect_web 은 기본으로 0 을 설정한다
    (이 값은 장치에 남으므로 마지막에 실행한 프로그램 값이 이어진다 -> 비교할 때는 두 쪽 모두 명시할 것)"""
    import vision as Vi                                      # 이 파일은 vision 을 전역으로 import 하지 않음 (NameError 방지)
    return Vi.set_exposure_priority(cam, mode)               # vision 공용 (run_command 와 같은 방식)


def look_ambiguous(rows):
    """LOOK 한 장 안에서 거의 같은 상자인데 클래스가 다른 검출 (예: 건전지 / 지우개) 의 클래스 집합 목록"""
    out = []
    for i, r in enumerate(rows or []):
        for q in (rows or [])[i + 1:]:
            if RC.base_name(r[1]) != RC.base_name(q[1]) and MV._iou(r[0].box, q[0].box) >= MV.DUP_IOU:
                out.append(sorted({RC.base_name(r[1]), RC.base_name(q[1])}))
    for r in rows or []:                                   # 가중 투표 충돌 (multi_view.class_decide): 상위 두 클래스
        info = r[5] or {}
        if info.get("class_status") == "conflict":
            out.append(sorted(list(info.get("class_scores") or {})[:2]))
    return out


def level_of(plan):
    n = len(plan.get("steps") or []) if isinstance(plan, dict) else 0
    return "L3" if n == 1 else ("L4" if n > 1 else "-")


# ================================================================ 상태 (HTTP 스레드 <-> 작업 스레드)
class State(object):
    def __init__(self):
        self.lock = threading.Lock()
        self.busy = False
        self.stage = u"대기"
        self.job_seq = 0
        self.current = None                      # 진행 중 작업 (부분 결과)
        self.last = None                         # 마지막 완료 작업
        self.history = collections.deque(maxlen=10)
        self.stop = None                         # 진행 중 작업의 정지 요청 (threading.Event)
        self.planner = {"ok": False, "error": u"확인 전"}
        self.camera = {"ok": False, "msg": u"여는 중"}
        self.arm = {}
        self.scan = None                         # 마지막 다중 관측 통합 결과 (객체 목록 · 관측 범위 · 시간)
        self.views = {}                          # 서보 1 각도 -> 마지막 촬영 (YOLO 표시 JPEG, 시각, 검출 수)
        self.pending_clarify = None              # R6: 마지막 자연어 명령이 되묻기 (clarify) 로 끝났을 때만 {job_id, command, question, t}
        self.view_seq = 0

    def snapshot(self):
        with self.lock:
            views = {str(k): {kk: vv for kk, vv in v.items() if kk != "jpeg"} for k, v in self.views.items()}
            cur = self.current
            elapsed = round(time.time() - cur["_t0"], 1) if isinstance(cur, dict) and cur.get("_t0") else None
            return {"busy": self.busy, "stage": self.stage, "current": self.current, "last": self.last,
                    "history": list(self.history), "planner": self.planner, "camera": self.camera, "arm": self.arm,
                    "scan": self.scan, "views": views, "yolo_model": _vision().YOLO_MODEL, "yolo_engine": _vision().YOLO_ENGINE,
                    "elapsed_s": elapsed, "time_limit_s": RX.JOB_TIME_LIMIT, "path_mode": RX.PATH_MODE,
                    "pending_clarify": pending_view(self.pending_clarify)}


CLARIFY_TTL_S = 300.0                            # 되묻기 답변 유효 시간 (초). 지나면 전체 명령을 다시 입력


def pending_view(pc):
    if not pc or time.time() - pc["t"] > CLARIFY_TTL_S:
        return None
    return {"job_id": pc["job_id"], "command": pc["command"], "question": pc["question"]}


ST = State()
JOBS = queue.Queue(maxsize=1)
STOP = threading.Event()


def set_stage(text, **partial):
    with ST.lock:
        ST.stage = text
        if ST.current is not None:
            ST.current.update(partial)
            ST.current["stage"] = text
    print(u"[%s] %s" % ("작업" if ST.busy else "상태", text))


# ================================================================ 계획기
def ask_planner(command, objects, boxes, image_b64, feedback=None):
    """run_command.ask_planner 와 같은 요청. 실패는 sys.exit 대신 (None, 오류문) 으로 돌려준다"""
    drop = ("votes", "mean_conf", "rep_s1", "h", "block", "warn", "evidence", "merge", "class_scores", "class_reason",
            "dup_fragments", "hold_reason", "distinct_note")              # 화면용 · 근거 필드는 계획기에 보내지 않음
    body = {"command": command, "objects": [{k: v for k, v in o.items() if k not in drop} for o in objects],
            "boxes": list(boxes)}
    if image_b64:
        body["image_jpeg_b64"] = image_b64
    if feedback:
        body["feedback"] = feedback
    try:
        r = requests.post(PLANNER_URL + "/plan", json=body, timeout=PLANNER_TIMEOUT)
    except requests.exceptions.ConnectionError:
        return None, u"계획기에 연결 못 함 (%s). 노트북 planner_server.py 와 역방향 터널 확인" % PLANNER_URL
    except requests.exceptions.Timeout:
        return None, u"계획기 응답 없음 (%d초). 안전을 위해 실행하지 않음" % PLANNER_TIMEOUT
    try:
        out = r.json()
    except ValueError:
        return None, u"계획기 응답이 JSON 이 아님 (HTTP %d)" % r.status_code
    if r.status_code != 200:
        return None, u"계획기 오류 (HTTP %d): %s" % (r.status_code, out.get("error"))
    if not isinstance(out.get("plan"), dict):
        return None, u"계획기 응답에 plan 객체가 없음"
    return out, None


def planner_watch():
    """계획기 /health 를 5 초마다 확인 (기존 서버 재사용, 키는 노트북에만)"""
    while not STOP.is_set():
        try:
            r = requests.get(PLANNER_URL + "/health", timeout=3)
            h = r.json()
            st = {"ok": bool(h.get("ok")), "backend": h.get("backend"), "model": h.get("model"), "error": None}
        except Exception as e:
            st = {"ok": False, "error": u"연결 안 됨 (%s)" % type(e).__name__}
        st["checked"] = time.strftime("%H:%M:%S")
        with ST.lock:
            ST.planner = st
        STOP.wait(5.0)


# ================================================================ 작업 스레드 (카메라 · YOLO 단독 소유)
class Worker(threading.Thread):
    def __init__(self, web, args):
        threading.Thread.__init__(self, name="camera-worker")
        self.daemon = True
        self.web, self.args = web, args
        self.ready = threading.Event()
        self.fatal = None

    def run(self):
        import dofbot_arm as arm
        import vision as Vi
        self.arm, self.Vi = arm, Vi
        cap = det = None
        try:
            self.roi_state = RC.setup_roi(self.args.no_roi, arm.LOOK)      # 기존: 손상 / LOOK 불일치면 중단
            self.a = RC.hm_args(False, False, self.args.conf)             # go=False -> dry (팔 안 움직임)
            self.boxes = {"left": tuple(HM.BOX_LEFT), "right": tuple(HM.BOX_RIGHT)}
            self.H = HM.load_h("H.npy")
            self.cam = HM.look_cam(arm)
            VB.install_defect_v2()                                        # 불량 하위 종류: defect_rules_v2
            det, self.classes = HM.make_det(self.a)
            self.det = det
            self.cam_ctrl = camera_ctrl(self.args.cam, self.args.exposure_priority)   # 카메라 열기 전 (detect_web 과 같은 방식)
            print(u"카메라 exposure_auto_priority = %s (--exposure-priority %s)" % (self.cam_ctrl, self.args.exposure_priority))
            cap = self.cap = Vi.open_camera(self.args.cam)
            self.ctx = dict(arm=arm, cap=cap, det=det, classes=self.classes, H=self.H, cam=self.cam, a=self.a,
                            boxes=self.boxes)              # 공통 실행기 (robot_executor) 가 같은 카메라 · 검출기를 쓴다
            with ST.lock:
                ST.camera = {"ok": True, "msg": u"/dev/video%d 열림 (이 프로세스 단독)" % self.args.cam}
        except SystemExit as e:
            self.fatal = u"시작 실패: %s" % e
        except Exception as e:
            self.fatal = u"시작 실패: %s: %s" % (type(e).__name__, e)
        self.ready.set()
        if self.fatal:
            if det is not None:
                det.close()
            return
        try:
            self.loop()
        finally:
            cap.release()
            det.close()
            print(u"카메라 · 검출기 닫음")

    # ---------------------------------------------------------------- 미리보기 / 작업
    def loop(self):
        fails, last_arm = 0, 0.0
        while not STOP.is_set():
            try:
                job = JOBS.get_nowait()
            except queue.Empty:
                job = None
            if job is not None:
                self.run_job(job)
                continue
            if time.time() - last_arm > 2.0:                       # 팔 자세 표시 (읽기만)
                last_arm = time.time()
                pe = RC.pose_error(self.arm)
                with ST.lock:
                    ST.arm = ({"look": pe[0] <= LOOK_TOL, "err_deg": round(pe[0], 1), "servo": pe[1]} if pe
                              else {"look": None, "msg": u"서보 읽기 실패"})
            ok, img = self.cap.read()
            if not ok or img is None:
                fails += 1
                if fails in (10, 100):
                    with ST.lock:
                        ST.camera = {"ok": False, "msg": u"프레임을 못 읽음 (%d회 연속)" % fails}
                time.sleep(0.05)
                continue
            if fails:
                fails = 0
                with ST.lock:
                    ST.camera = {"ok": True, "msg": u"/dev/video%d 열림 (이 프로세스 단독)" % self.args.cam}
            dets = self.Vi.filter_dets(self.det.detect(img), self.classes)
            out = img.copy()
            r = self.Vi.draw(out, dets)
            out = r if r is not None else out
            cv2.putText(out, "LIVE", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            self.web.update(out)

    def show_still(self, path, text):
        img = cv2.imread(path)
        if img is not None:
            cv2.putText(img, text, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2)
            self.web.update(img)

    def run_job(self, job):
        t0 = time.time()
        res = job
        res["_t0"] = t0                                          # 명령 시작 (계획 · 관측 시간 포함한 180 초 예산 기준)
        res.setdefault("_m0", time.monotonic())                  # 경과 시간 기록용 (시계 변경 영향 없음)
        try:
            self._pipeline(res)
        except SystemExit as e:                                  # 기존 함수의 sys.exit (ROI 오류 등)
            res["error"] = u"중단: %s" % e
        except Exception as e:
            res["error"] = u"%s: %s" % (type(e).__name__, e)
            traceback.print_exc()
        res["total_s"] = round(time.monotonic() - res["_m0"], 2)   # 접수 -> 결과 표시 (monotonic)
        res["stage"] = u"완료" if not res.get("error") else u"오류"
        print(u"[작업 %d] %s (%.1fs)%s" % (res["job_id"], res["stage"], res["total_s"],
                                          (" - " + res["error"]) if res.get("error") else ""))
        plan = res.get("plan") if isinstance(res.get("plan"), dict) else {}
        with ST.lock:
            ST.last = res
            ST.current = None
            ST.busy = False
            ST.stage = u"대기"
            # R6: 자연어 명령이 오류 없이 되묻기로 끝났을 때만 다음 답변과 이을 수 있게 기억. 그 밖의 종료는 기억 없음
            ST.pending_clarify = (dict(job_id=res["job_id"], command=res["command"], question=plan.get("message") or u"",
                                       t=time.time())
                                  if res.get("task") == "nl" and plan.get("status") == "clarify" and not res.get("error") else None)
            ST.history.appendleft({"job_id": res["job_id"], "command": res["command"], "mode": res["mode"],
                                   "level": res.get("level"), "status": (res.get("plan") or {}).get("status"),
                                   "error": res.get("error"), "total_s": res["total_s"]})

    def make_executor(self, res, level):
        """공통 실행기. 진행 상태는 웹 (current.exec) 에, 관측 영상은 미리보기 자리에"""
        def report(st):
            with ST.lock:
                if ST.current is not None:
                    ST.current["exec"] = st
                    ST.current["stage"] = ST.stage = st["phase"]
            self.show_still(HM.OUT_IMG, "%s %s job %d" % (level, res["mode"].upper(), res["job_id"]))
        return RX.Executor(self.ctx, res["mode"] == "go", stop=res["_stop"], report=report, level=level,
                           sweep_ok=res.get("confirm_rotate", False),
                           deadline=res.get("_t0", time.time()) + RX.JOB_TIME_LIMIT)

    # ---------------------------------------------------------------- 베이스 회전 다중 관측
    def make_scanner(self, res):
        def report(text, angle=None, view=None, **kw):        # kw: round / rounds (내장 round() 를 가리지 않게 kw 로 받는다)
            with ST.lock:
                if ST.current is not None:
                    ST.current["stage"] = ST.stage = text
                    if kw.get("round") is not None:
                        ST.current["scan_round"] = u"%d/%d" % (kw["round"], kw.get("rounds") or 1)
                if view is not None and view.get("jpeg"):
                    ST.view_seq += 1
                    ST.views[int(round(view["s1"]))] = dict(jpeg=view["jpeg"], seq=ST.view_seq, name=view["name"],
                                                            t=time.strftime("%H:%M:%S"), n=len(view["dets"]),
                                                            t_total=view.get("t_total"), job_id=res["job_id"])
            if view is not None and view.get("jpeg"):
                img = cv2.imdecode(np.frombuffer(view["jpeg"], np.uint8), 1)
                if img is not None:
                    self.web.update(img)
        return MV.Scanner(self.ctx, res["motion"], res["_stop"], report, sweep_ok=res.get("confirm_rotate"))

    def run_scan(self, res, seq, known=(), rounds=1):
        """관측 + 통합. res["scan"] 과 ST.scan 에 기록. 정지 · 중단이면 status 가 ok 가 아님 (부분 결과는 그대로 보여 줌)"""
        sc = self.make_scanner(res)
        t0 = time.time()
        status, reason = "ok", None
        try:
            views = sc.scan(seq, known, rounds)
        except MV.ScanStop:
            views, status, reason = sc.partial, "stopped", u"사용자 정지 - 지금 자세에서 멈춤 (LOOK 복귀는 'LOOK 복귀' 버튼)"
        except MV.ScanAbort as e:
            views, status, reason = sc.partial, "aborted", str(e)
        fused = MV.fuse(views, self.H, self.cam, self.a) if views else {"objects": [], "coverage": None}
        summary = dict(status=status, reason=reason, job_id=res["job_id"], t=time.strftime("%H:%M:%S"),
                       t_total=round(time.time() - t0, 2), seq=[MV.view_name(s) for s in seq], rounds=rounds,
                       rounds_done=max([v.get("round", 1) for v in views] or [0]),
                       views=[dict(name=v["name"], s1=v["s1"], n=len(v["dets"]), t_move=v.get("t_move"),
                                   t_total=v.get("t_total"), round=v.get("round", 1)) for v in views],
                       objects=fused["objects"], coverage=fused["coverage"],
                       skipped=getattr(sc, "skipped", []))                # 물체 근접으로 건너뛴 회전 시점 (미관측 구역)
        res["scan"] = summary
        res.setdefault("timing", {})["scan_s"] = summary["t_total"]
        with ST.lock:
            ST.scan = summary
        rec = dict(summary, coverage={k: v for k, v in (summary["coverage"] or {}).items() if k != "cells"},
                   dets=[d for v in views for d in v["dets"]], t_epoch=time.time())
        try:
            with io.open(os.path.join(HERE, "log", "multi_view.jsonl"), "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + u"\n")
        except Exception:
            pass
        print(u"[관측] %s %.1fs, 통합 객체 %d개%s" % (status, summary["t_total"], len(fused["objects"]),
                                                (" - " + reason) if reason else ""))
        return summary

    def _observe_job(self, res):
        """버튼: view (한 자세) / fullscan (90 -> 110 -> 70 -> 90) / home (LOOK 복귀)"""
        t = res["task"]
        if t == "fullscan":
            s = self.run_scan(res, MV.FULL_SCAN, rounds=MV.SCAN_ROUNDS)
        elif t == "view":
            s = self.run_scan(res, [res["s1"]])
        else:
            sc = self.make_scanner(res)
            try:
                cur = sc.current()
                observed = [MV.footprint(self.H, self.cam, cur[0])] if cur else []
                known = [dict(x=o["x"], y=o["y"], h=o["h"], name=o["name"]) for o in ((ST.scan or {}).get("objects") or [])]
                sc.goto(MV.LOOK_S1, known, observed)
                set_stage(u"LOOK 복귀 완료")
            except MV.ScanStop:
                res["error"] = u"정지: 이동하지 않음"
            except MV.ScanAbort as e:
                res["error"] = u"LOOK 복귀 안 함: %s (팔 모양이 다르면 터미널: python3 tools/pose_move.py look --go)" % e
            return
        if s["status"] != "ok":
            res["error"] = u"%s: %s" % ({"stopped": u"정지", "aborted": u"관측 중단"}[s["status"]], s["reason"])

    def _l2_job(self, res):
        """L2 고정 분류: 계획기 없이 규칙으로 (비타500 · 종이컵 -> 오른쪽, 나머지 정상 -> 왼쪽, 불량 제외)"""
        set_stage(u"L2 고정 분류 시작 (%s, 관측 %s)" % (res["mode"], res["obs"]))
        res["level"] = "L2"
        scene = None
        if res["obs"] == "auto" or res["mode"] == "scan":
            seq = MV.FULL_SCAN if (res["motion"] and res["obs"] == "auto") else [MV.LOOK_S1]
            if res["obs"] == "auto" and not res["motion"]:
                res["scan_note"] = u"Dry-run: 베이스 회전 관측은 하지 않고 LOOK 한 장만 통합"
            s = self.run_scan(res, seq, rounds=MV.SCAN_ROUNDS)
            if s["status"] != "ok":
                res["error"] = u"관측 %s: %s (분류 안 함)" % (s["status"], s["reason"])
                return
            scene = s["objects"]
        if res["mode"] == "scan":
            set_stage(u"Scan-only: 관측 · 통합까지 (파지 안 함)")
            return
        st = self.make_executor(res, "L2").run_l2(scene=scene)
        res["exec"] = st
        res["result_text"] = result_sentence(st)
        if st["result"] != "ok":
            res["error"] = u"%s: %s" % ({"stopped": u"정지", "aborted": u"안전 중단", "partial": u"일부 실패"}.get(st["result"], st["result"]),
                                       st["reason"])
        RC.log_run({"t": time.time(), "src": "command_web", "task": "l2", "mode": res["mode"], "obs": res["obs"],
                    "go": res["mode"] == "go", "exec": st, "roi": self.roi_state, "result_text": res.get("result_text")})

    def _pipeline(self, res):
        t_job = time.time()
        if res["task"] in ("view", "fullscan", "home"):
            return self._observe_job(res)
        if res["task"] == "l2":
            return self._l2_job(res)
        cmd, mode = res["command"], res["mode"]
        a, boxes = self.a, self.boxes
        # 1. 팔 자세 (dry 이므로 옮기지 않는다)
        set_stage(u"팔 자세 확인")
        pe = RC.pose_error(self.arm)
        if pe is not None and pe[0] > LOOK_TOL:
            raise RuntimeError(u"팔이 LOOK %s 이 아님 (현재 %s, 최대 %.0f도 차이). 좌표가 틀리므로 관측하지 않음"
                               % (self.arm.LOOK, pe[1], pe[0]))
        # 2. 관측 (run_command.observe_roi 그대로: HM.observe + ROI)
        set_stage(u"YOLO 관측")
        t_obs = time.monotonic()
        rows = RX.vote_observe(self.ctx, a)                    # LOOK 3 장 투표 (클래스 다수결 · 좌표 중앙값)
        res.setdefault("timing", {})["look_obs_s"] = round(time.monotonic() - t_obs, 2)
        if rows is None:                                       # 카메라 프레임 없음 -> 물체 없음 으로 계획하지 않는다
            raise RuntimeError(u"카메라 프레임을 얻지 못함 (USB 끊김 등) -> 관측 실패. 카메라 연결 확인 후 서버 재시작")
        objects = RC.scene_of(rows)
        # 자동 다중 관측: L4 형 명령, 또는 L3 대상이 LOOK 에 없음 · 잘림 · 모호
        why = None
        if res["obs"] == "auto":
            wanted = mentioned_classes(cmd)
            hits = [r for r in rows or [] if RC.base_name(r[1]) in wanted]
            amb = [c for c in look_ambiguous(rows) if set(c) & wanted]
            if needs_full_scan(cmd):
                why = u"L4 형 명령 (수량 · 순서 · 조건 · 제외 · 전체)"
            elif wanted and not hits:
                why = u"LOOK 에서 대상 (%s) 미검출" % ", ".join(sorted(wanted))
            elif wanted and all(r[5].get("edge") for r in hits):
                why = u"대상이 LOOK 화면 가장자리에 잘림"
            elif amb:
                why = u"LOOK 에서 클래스 모호 (%s)" % " / ".join(amb[0])
        if VB.wants_inspect(cmd) and rows and why:            # 2026-12-08 I3: 통합 관측 장면으로 통째로 바뀌므로 LOOK 사전 검사 결과는
            res["inspect_skipped"] = u"통합 관측 장면 사용 (%s) - LOOK 사전 검사 생략" % why   # 쓰이지 않음 (Gemini 2~3 회, 4~6 s 절약)
        elif VB.wants_inspect(cmd) and rows:                  # L5: 상태 · 불량을 묻는 명령 -> VLM 검사기 (inspector)
            set_stage(u"VLM 검사 (정상 · 불량)")
            t_in = time.monotonic()
            try:
                ext = RC.inspect_rows(rows, self.cap, self.det, self.classes, cmd, "auto")
                objects = RC.scene_of(rows, ext)
                res["inspect"] = [{k: e.get(k) for k in ("yolo_class", "quality", "defect_kind", "inspection_status")}
                                  for e in ext]
            except Exception as e:
                res["inspect_error"] = u"%s: %s" % (type(e).__name__, e)
            res.setdefault("timing", {})["inspect_s"] = round(time.monotonic() - t_in, 2)
        for o, r in zip(objects, rows or []):
            info = r[5] or {}
            o.setdefault("h", float(r[2]["h"]))
            o["rep_s1"] = 90.0
            o["votes"], o["mean_conf"] = info.get("votes"), info.get("mean_conf")
            o["conf"] = round(float((info.get("mean_conf") or {}).get(RC.base_name(o["name"]), o["conf"])), 2)
            if not info.get("stable", True):
                o["graspable"], o["block"] = False, [u"위치 불안정 (3회 관측 차이 %.0f mm)" % info.get("spread", 0)]
            if VB.unknown_subtype(o["name"]):
                o["graspable"], o["block"] = False, [u"불량 세부 종류 불명 (파지값 없음)"]
            if info.get("class_status") and info["class_status"] != "confirmed":   # 실행기가 파지 전 다른 자세로 재확인 · 보류
                o["class_status"], o["class_reason"] = info["class_status"], info.get("class_reason")
                o["ambiguous"] = info["class_status"] == "conflict"
        exec_objects = objects
        self.show_still(HM.OUT_IMG, "OBSERVED (job %d)" % res["job_id"])
        set_stage(u"장면 %d개" % len(objects), objects=objects, roi=self.roi_state)
        img = None if res.get("no_image") else RC.jpeg_b64(self.cap)
        res["scene_source"] = u"LOOK 한 장"
        # 2-1. 자동 다중 관측 판단 (I3: 검사 앞으로 옮김 - 이 판단은 YOLO 행 · 명령만 쓰고 검사 결과는 쓰지 않는다)
        if why and not res["motion"]:
            res["scan_note"] = u"추가 관측 필요 (%s) - Dry-run 은 회전하지 않으므로 LOOK 통합 장면만 사용" % why
            s = self.run_scan(res, [MV.LOOK_S1], rounds=MV.SCAN_ROUNDS)   # 회전 없이 LOOK 만 통합: 클래스 모호 · 잘림 · 파지 차단 표시 유지
            if s["status"] != "ok":
                res["error"] = u"관측 %s: %s (계획하지 않음)" % (s["status"], s["reason"])
                return
            objects = MV.scene_for_planner(s["objects"])
            exec_objects = s["objects"]
            res["scene_source"] = u"LOOK 통합 (회전 없음)"
            set_stage(u"LOOK 통합 장면 %d개" % len(objects), objects=objects)
        elif why:
            set_stage(u"자동 다중 관측: " + why)
            known = [dict(x=r[3], y=r[4], h=r[2]["h"], name=r[1]) for r in rows or []]
            s = self.run_scan(res, MV.FULL_SCAN, known, rounds=MV.SCAN_ROUNDS)
            if s["status"] != "ok":
                res["error"] = u"관측 %s: %s (계획하지 않음)" % (s["status"], s["reason"])
                return
            objects = MV.scene_for_planner(s["objects"])
            exec_objects = s["objects"]
            img = None                                    # LOOK 한 장과 통합 장면의 범위가 달라 영상은 보내지 않음
            res["scene_source"] = u"다중 관측 통합 (%s, 영상 미전송)" % ", ".join(v["name"] for v in s["views"])
            res["scan_reason"] = why
            set_stage(u"통합 장면 %d개" % len(objects), objects=objects)
        # 3. 계획 + 검증 (실패 시 이유를 붙여 한 번만 다시 - run_command 와 같음)
        set_stage(u"계획기 요청 (%s)" % (ST.planner.get("model") or "?"))
        t_plan = time.monotonic()
        out, err = ask_planner(cmd, objects, boxes, img)
        res["planner_source"] = u"gemini"
        if err:                                                # 네트워크 · 서버 · 시간 초과 -> 팀 규칙 계획기 (planner_rule)
            set_stage(u"Gemini 실패 -> 규칙 계획기")
            plan_r, info = VB.rule_plan(cmd, objects)
            out = {"plan": plan_r, "model": u"planner_rule", "latency_s": round(info["ms"] / 1000.0, 3), "usage": None}
            res["planner_source"] = u"rule (Gemini 실패: %s)" % err
        plan = out["plan"]
        errs = validate(plan, objects, boxes, cmd)
        res.update(plan_first=plan, model=out.get("model"), planner_latency_s=out.get("latency_s"),
                   usage=out.get("usage"))
        if errs and res["planner_source"] == u"gemini":
            set_stage(u"검증 실패 -> 다시 요청", plan=plan, validation_errors=errs)
            out, err = ask_planner(cmd, objects, boxes, img, feedback="; ".join(errs))
            if err:
                plan_r, info = VB.rule_plan(cmd, objects)
                out = {"plan": plan_r, "model": u"planner_rule", "latency_s": round(info["ms"] / 1000.0, 3)}
                res["planner_source"] = u"rule (Gemini 재요청 실패: %s)" % err
            plan = out["plan"]
            errs = validate(plan, objects, boxes, cmd)
            res["retried"] = True
            res["planner_latency_s"] = round((res["planner_latency_s"] or 0) + (out.get("latency_s") or 0), 2)
        res.setdefault("timing", {})["plan_wall_s"] = round(time.monotonic() - t_plan, 2)   # 계획 요청 + 재요청 + 검증 (대기 포함)
        res.update(plan=plan, validation_errors=errs,
                   level=("L5" if (VB.wants_inspect(cmd) and level_of(plan) != "-") else level_of(plan)),
                   steps_desc=describe_steps(plan, objects, boxes) if not errs else [])
        res.setdefault("timing", {})["planner_s"] = res["planner_latency_s"]
        rec = {"t": time.time(), "src": "command_web", "command": cmd, "objects": objects, "plan": plan,
               "errors": errs, "latency_s": res["planner_latency_s"], "go": False, "mode": mode, "obs": res["obs"],
               "scene_source": res["scene_source"], "image": HM.OUT_IMG, "roi": self.roi_state, "model": res.get("model"),
               "planner_source": res.get("planner_source"), "retried": res.get("retried"), "reply": res.get("reply")}      # Gemini 실패 사유 (rule 대체 시)
        # 4. 실행: validator 를 통과한 ok 계획만 공통 실행기로 (dry = 사전 점검까지, go = 실제 구동, scan = 계획까지)
        if errs:
            res["error"] = u"검증 실패 (실행 안 함): " + "; ".join(errs)
        elif plan.get("status") != "ok":
            set_stage(u"계획 %s (실행 안 함)" % plan.get("status"))
        elif mode == "scan":
            set_stage(u"Scan-only: 관측 · 계획 · 검증까지 (파지 안 함)")
        else:
            set_stage(u"실행기: %s" % mode)
            t_exec = time.monotonic()
            st = self.make_executor(res, res["level"]).run_steps(plan["steps"], exec_objects)
            res["timing"]["exec_s"] = round(time.monotonic() - t_exec, 2)              # 파지 · 분류 · 결과 확인 (물체별은 exec.tasks[].t_s)
            res["exec"] = st
            rec["exec"] = st
            res["result_text"] = rec["result_text"] = result_sentence(st)      # R5: 실제 결과만으로 만든 최종 문장
            rec["go"] = mode == "go"
            if st["result"] != "ok":
                res["error"] = u"%s: %s" % ({"stopped": u"정지", "aborted": u"안전 중단", "partial": u"일부 실패"}.get(st["result"], st["result"]),
                                           st["reason"])
        res["timing"]["pipeline_s"] = round(time.time() - t_job, 2)
        res["timing"]["elapsed_s"] = round(time.monotonic() - res.get("_m0", time.monotonic()), 2)  # 명령 접수 -> 결과 (대기열 포함)
        rec["timing"] = dict(res["timing"])
        rec["inspect_skipped"] = res.get("inspect_skipped")
        RC.log_run(rec)


# ================================================================ HTTP
def handle_command(body):
    try:
        req = json.loads(body.decode("utf-8") or "{}")
    except ValueError:
        return 400, {"error": u"JSON 요청이 아님"}
    cmd = req.get("command")
    mode = req.get("mode", "dry")
    task = req.get("task", "nl")
    obs = req.get("obs", "look")
    s1 = None
    if task not in TASKS:
        return 400, {"error": u"알 수 없는 작업 %r" % (task,)}
    if mode not in MODES:
        return 400, {"error": u"알 수 없는 모드 %r" % (mode,)}
    if obs not in OBS_MODES:
        return 400, {"error": u"알 수 없는 관측 모드 %r" % (obs,)}
    if task == "view":
        try:
            s1 = float(req.get("s1"))
        except (TypeError, ValueError):
            s1 = None
        if s1 not in MV.VIEWS:
            return 400, {"error": u"관측 각도는 110 / 90 / 70 만"}
        cmd = u"(%s 관측 %g도)" % (MV.view_name(s1), s1)
    elif task == "fullscan":
        cmd = u"(전체 탐색 90 -> 110 -> 70 -> 90 x %d회)" % MV.SCAN_ROUNDS
    elif task == "home":
        cmd = u"(LOOK 복귀)"
    elif task == "l2":
        cmd = u"(L2 고정 분류)"
    elif not isinstance(cmd, str) or not cmd.strip():
        return 400, {"error": u"명령이 비어 있음"}
    cmd = " ".join(cmd.split())                          # 줄바꿈 · 연속 공백 정리 (문자열로만 다룸)
    reply = None
    if task == "nl" and req.get("reply_to") is not None:  # R6: 되묻기 답변 -> 원래 명령 + 답변 (같은 계획 · 검증 · 안전 경로)
        with ST.lock:
            pc = pending_view(ST.pending_clarify)
        if not pc or pc["job_id"] != req.get("reply_to"):
            return 409, {"error": u"답변할 질문이 없음 (만료 · 취소 · 다른 명령 뒤). 전체 명령을 다시 입력하세요"}
        reply = {"job_id": pc["job_id"], "command": pc["command"], "question": pc["question"], "answer": cmd}
        cmd = u"%s %s" % (pc["command"], cmd)
    if len(cmd) > MAX_CMD_LEN:
        return 400, {"error": u"명령이 너무 김 (%d자 이하)" % MAX_CMD_LEN}
    # 모터 권한: 관측 버튼은 이동이 필요하면, 명령은 scan / go 일 때. 서버 --allow-go + 화면 '실제 구동 활성화' 둘 다 필요
    permitted = ALLOW_GO and req.get("confirm_go") is True
    if task in ("view", "fullscan", "home"):
        motion = permitted
        if task in ("fullscan", "home") and not motion:
            return 403, {"error": u"모터 이동 권한 필요 (서버 --allow-go + 화면 '실제 구동 활성화')"}
    else:
        motion = mode in ("scan", "go")
        if motion and not ALLOW_GO:
            return 403, {"error": u"모터 이동이 꺼진 서버 (command_web.py --allow-go 로 시작해야 함)"}
        if motion and not permitted:
            return 403, {"error": u"실제 구동 확인이 없음 (화면에서 '실제 구동 활성화' 체크)"}
    with ST.lock:
        if ST.busy:
            return 409, {"error": u"이전 명령 처리 중 - 끝난 뒤 다시 보내세요", "job_id": (ST.current or {}).get("job_id")}
        if not ST.camera.get("ok"):
            return 503, {"error": u"카메라 준비 안 됨: %s" % ST.camera.get("msg")}
        if reply is not None and (pending_view(ST.pending_clarify) or {}).get("job_id") != reply["job_id"]:
            return 409, {"error": u"답변할 질문이 없음 (방금 취소 · 만료됨). 전체 명령을 다시 입력하세요"}
        ST.pending_clarify = None                          # 어떤 작업이든 접수되면 이전 질문은 끝 (다시 쓰지 않음)
        ST.busy = True
        ST.job_seq += 1
        ST.stop = threading.Event()
        job = {"job_id": ST.job_seq, "command": cmd, "mode": mode, "task": task, "obs": obs, "s1": s1, "_m0": time.monotonic(),
               "motion": bool(motion), "confirm_rotate": req.get("confirm_rotate") is True,
               "no_image": bool(req.get("no_image")),
               "t": time.strftime("%H:%M:%S"), "stage": u"대기열", "objects": None, "plan": None,
               "validation_errors": None, "error": None, "exec": None, "_stop": ST.stop, "reply": reply}
        ST.current = job
        ST.stage = u"대기열"
    JOBS.put(job)
    print(u"[작업 %d] 접수 (%s, %s): %s" % (job["job_id"], task, mode, cmd))
    return 202, {"accepted": True, "job_id": job["job_id"]}


def handle_stop():
    """진행 중 작업 정지: 다음 모터 명령 전에 멈추고 LOOK 복귀만 허용 (진행 중인 한 동작은 끝까지 감)"""
    with ST.lock:
        if not ST.busy or ST.stop is None:
            return 409, {"error": u"진행 중인 작업 없음"}
        ST.stop.set()
        ST.pending_clarify = None
        jid = (ST.current or {}).get("job_id")
    print(u"[작업 %s] 정지 요청" % jid)
    return 200, {"stopping": True, "job_id": jid}


def make_route(web, args):
    page = PAGE.replace("__PLANNER__", PLANNER_URL).encode("utf-8")

    def j(code, obj):
        return code, "application/json; charset=utf-8", json.dumps(obj, ensure_ascii=False).encode("utf-8")

    def route(method, path, body):
        if method == "GET" and path in ("/", "/index.html"):
            return 200, "text/html; charset=utf-8", page
        if method == "GET" and path == "/api/state":
            s = ST.snapshot()
            with web.cond:
                s["log"] = list(web.lines)[-80:]
            s["modes"] = {"dry": True, "go": ALLOW_GO}
            for k in ("current", "last"):                         # 내부 객체 (정지 이벤트) 는 내보내지 않는다
                if s.get(k):
                    s[k] = {kk: vv for kk, vv in s[k].items() if not kk.startswith("_")}
            return j(200, s)
        if method == "POST" and path == "/api/command":
            return j(*handle_command(body))
        if method == "POST" and path == "/api/stop":
            return j(*handle_stop())
        if method == "POST" and path == "/api/clarify/cancel":       # R6: 되묻기 취소 (이전 명령 정보 버림)
            with ST.lock:
                ST.pending_clarify = None
            return j(200, {"cancelled": True})
        if method == "GET" and path == "/api/sim":
            return j(200, VB.sim_info())
        if method == "GET" and path.startswith("/sim/"):
            data = VB.sim_image(path[len("/sim/"):].split("?")[0])
            return (200, "image/png", data) if data else (404, "text/plain; charset=utf-8", b"not found")
        if method == "POST" and path in ("/api/sim/plan", "/api/sim/run"):
            try:
                req = json.loads(body.decode("utf-8") or "{}")
            except ValueError:
                return j(400, {"error": u"JSON 요청이 아님"})
            cmd = " ".join(str(req.get("command") or "").split())[:MAX_CMD_LEN]
            if not cmd:
                return j(400, {"error": u"명령이 비어 있음"})
            if path.endswith("/run"):
                return j(200, VB.sim_run(cmd, str(req.get("scene") or "pingpong,eraser,wood_cube,battery")))
            with ST.lock:                                    # 지금 장면: 마지막 통합 관측, 없으면 마지막 명령의 LOOK 장면
                objs = ((ST.scan or {}).get("objects") or ((ST.last or {}).get("objects")) or [])
            plan, info = VB.rule_plan(cmd, objs)
            boxes = {"left": tuple(HM.BOX_LEFT), "right": tuple(HM.BOX_RIGHT)}
            return j(200, {"scene": VB.rule_scene(objs), "plan": plan, "validator": validate(plan, objs, boxes, cmd),
                           "info": info, "note": u"모터 없음 · 규칙 계획기 (planner_rule) 미리보기"})
        if method == "GET" and path.startswith("/view/"):           # /view/110.jpg?seq -> 그 각도 마지막 촬영 (YOLO 표시)
            try:
                k = int(path[len("/view/"):].split(".")[0])
            except ValueError:
                return None
            with ST.lock:
                v = ST.views.get(k)
                data = v["jpeg"] if v else None
            if not data:
                return 404, "text/plain; charset=utf-8", u"아직 촬영 없음".encode("utf-8")
            return 200, "image/jpeg", data
        return None
    return route


PAGE = u"""<!doctype html><html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>DOFBOT 명령</title>
<style>
:root{--bg:#0f1115;--card:#181b22;--line:#2a2f3a;--fg:#e7e9ee;--dim:#8b93a3;--ok:#3ecf8e;--bad:#ff6b6b;--warn:#f5b041;--acc:#5b9dff}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.45 system-ui,"Noto Sans KR",sans-serif}
header{display:flex;flex-wrap:wrap;gap:8px;align-items:center;padding:12px 16px;border-bottom:1px solid var(--line)}
header h1{font-size:16px;margin:0 12px 0 0}.pill{padding:3px 10px;border-radius:99px;border:1px solid var(--line);font-size:12px}
.ok{color:var(--ok);border-color:var(--ok)}.bad{color:var(--bad);border-color:var(--bad)}.warn{color:var(--warn);border-color:var(--warn)}
main{display:grid;grid-template-columns:minmax(0,660px) minmax(0,1fr);gap:16px;padding:16px}
@media(max-width:980px){main{grid-template-columns:1fr}}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px;margin-bottom:16px}
.card h2{font-size:13px;margin:0 0 8px;color:var(--dim);font-weight:600}
img#v{width:100%;height:auto;border-radius:6px;background:#000;display:block}
form{display:flex;gap:8px;flex-wrap:wrap}input[type=text]{flex:1;min-width:200px;padding:10px;border-radius:8px;border:1px solid var(--line);background:#0b0d11;color:var(--fg);font-size:15px}
button{padding:10px 18px;border-radius:8px;border:0;background:var(--acc);color:#fff;font-weight:600;cursor:pointer}
button:disabled{background:#3a4150;color:#9aa;cursor:not-allowed}
.modes{display:flex;gap:14px;margin-top:8px;font-size:13px;color:var(--dim)}
.stage{margin-top:8px;font-size:13px}table{width:100%;border-collapse:collapse;font-size:13px}
td,th{padding:4px 6px;border-bottom:1px solid var(--line);text-align:left}th{color:var(--dim);font-weight:500}
pre{margin:0;background:#0b0d11;border:1px solid var(--line);border-radius:6px;padding:8px;overflow:auto;font:12px/1.4 ui-monospace,Consolas,monospace;white-space:pre-wrap;word-break:break-all}
#log{height:240px}.err{color:var(--bad);white-space:pre-wrap}.muted{color:var(--dim)}ul{margin:4px 0;padding-left:18px}
.btns{display:flex;flex-wrap:wrap;gap:6px}.btns button{padding:7px 12px;font-size:13px;background:#2d3a55}
.gal{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:6px;margin-top:8px}
.gal figure{margin:0}.gal img{width:100%;border-radius:4px;background:#000;display:block;min-height:40px}
.gal figcaption{font-size:11px;color:var(--dim);margin-top:2px}
canvas#map{width:100%;max-width:520px;background:#0b0d11;border:1px solid var(--line);border-radius:6px;display:block}
.tbl{overflow-x:auto}.tag{font-size:11px;padding:1px 6px;border-radius:4px;border:1px solid var(--line);margin-right:3px;white-space:nowrap}
</style></head><body>
<header><h1>DOFBOT 자연어 명령</h1><span id="pl" class="pill">계획기 확인 중</span><span id="cm" class="pill">카메라</span>
<span id="ar" class="pill">팔</span><span id="ag" class="pill">각도 -</span><span id="bz" class="pill">대기</span></header>
<main><section>
<div class="card"><img id="v" src="/stream" width="640" height="480" alt="카메라"></div>
<div class="card"><h2>베이스 회전 다중 관측 (서보 1만 회전 · LOOK 팔 모양 그대로)</h2>
<div class="btns"><button data-t="view" data-s="110">왼쪽 관측 110°</button><button data-t="view" data-s="90">중앙 관측 90°</button>
<button data-t="view" data-s="70">오른쪽 관측 70°</button><button data-t="fullscan">전체 탐색 90→110→70→90 × 3회</button>
<button data-t="home">LOOK 복귀</button></div>
<div class="muted" style="font-size:12px;margin-top:6px">회전에는 '실제 구동 활성화' + '회전 경로 확인' 이 필요합니다. 회전 관측 물체는 파지 직전 그 자세에서 다시 재검출 → LOOK 복귀 → 파지.</div>
<div id="sc" class="stage muted">관측 없음</div>
<div class="gal"><figure><img id="g110" alt=""><figcaption id="c110">BASE_LEFT 110°</figcaption></figure>
<figure><img id="g90" alt=""><figcaption id="c90">LOOK 90°</figcaption></figure>
<figure><img id="g70" alt=""><figcaption id="c70">BASE_RIGHT 70°</figcaption></figure></div></div>
<div class="card"><h2>관측 범위 (위 = 먼 쪽, 왼쪽 = 로봇 왼쪽 +y)</h2><canvas id="map" width="520" height="300"></canvas>
<div id="cv" class="muted" style="font-size:12px;margin-top:6px">-</div></div>
<div class="card"><h2>실행 로그</h2><pre id="log"></pre></div>
</section><section>
<div class="card"><h2>명령</h2>
<div class="modes" style="margin:0 0 8px"><label><input type="radio" name="t" value="nl" checked> L3·L4 자연어</label>
<label><input type="radio" name="t" value="l2"> L2 고정 분류 (비타500·종이컵→오른쪽, 나머지 정상→왼쪽)</label></div>
<form id="f"><input id="c" type="text" maxlength="200" placeholder="예: 지우개를 오른쪽 박스에 넣어" autocomplete="off">
<button id="b" type="submit">실행</button><button id="sp" type="button" style="background:var(--bad);display:none">정지</button></form>
<div class="modes"><span>관측</span><label><input type="radio" name="o" value="look" checked> 기존 LOOK</label>
<label><input type="radio" name="o" value="auto"> 자동 다중 관측</label></div>
<div class="modes"><span>실행</span><label><input type="radio" name="m" value="dry" checked> Dry-run (모터 없음)</label>
<label id="scl"><input type="radio" name="m" value="scan" id="scm" disabled> Scan-only (회전 관측 · 계획, 파지 없음)</label>
<label id="gol"><input type="radio" name="m" value="go" id="go" disabled> Real-run (실제 파지)</label>
<label><input type="checkbox" id="ni"> 영상 없이</label></div>
<div class="modes" id="gob" style="display:none;flex-wrap:wrap"><label style="color:var(--warn)"><input type="checkbox" id="gc"> 실제 구동 활성화 (작업대 정리 · 손 치움 확인)</label>
<label style="color:var(--warn)"><input type="checkbox" id="rc" checked> 회전 경로 확인 (로봇 앞 15 cm 안 · 높이 5 cm 넘는 물체 없음 - 카메라 사각지대)</label></div>
<div id="cq" class="stage" style="display:none;border:1px solid var(--warn)"><b style="color:var(--warn)">되묻기</b> <span id="cqq"></span><br><span class="muted">원래 명령: <span id="cqc"></span></span><br>
<label><input type="checkbox" id="ra" checked> 다음 입력을 이 질문의 답변으로 보냄 (원래 명령 + 답변으로 다시 계획 · 검증)</label> <button type="button" id="cx">질문 취소</button></div>
<div class="stage" id="st"></div><div class="err" id="fe"></div></div>
<div class="card"><h2>통합 객체 목록</h2><div id="fo" class="muted tbl">-</div></div>
<div class="card"><h2>실행 진행 (파지 · 이동 · 분류)</h2><div id="rt" style="display:none;margin-bottom:6px"></div><div id="ex" class="muted">-</div></div>
<div class="card"><h2>검출 객체</h2><div id="ob" class="muted">-</div></div>
<div class="card"><h2>JSON 작업 계획</h2><div id="pm" class="muted"></div><pre id="pj">-</pre><div id="sd"></div></div>
<div class="card"><h2>오류</h2><div id="er" class="muted">없음</div></div>
<div class="card"><h2>최근 명령</h2><div id="hi" class="muted">-</div></div>
<div class="card"><h2>시뮬레이터 · 미니 VLA (sim14)</h2><div id="sm" class="muted" style="font-size:12px">-</div>
<form id="sf" style="margin-top:8px"><input id="sc_cmd" type="text" maxlength="200" placeholder="예: 건전지 빼고 전부 왼쪽에 넣어" autocomplete="off">
<button type="button" id="sp1">규칙 계획 미리보기</button><button type="button" id="sp2">시뮬레이터 실행</button></form>
<pre id="so" style="margin-top:8px;max-height:220px">-</pre>
<details style="margin-top:8px"><summary class="muted">결과 (RESULTS.md) · 그림 · 에이전트 로그</summary><pre id="sr" style="max-height:300px">-</pre>
<div id="si" class="gal" style="grid-template-columns:repeat(4,minmax(0,1fr))"></div><pre id="sl" style="max-height:200px;margin-top:6px">-</pre></details></div>
</section></main>
<script>
const $=id=>document.getElementById(id);let busy=false,sending=false,pend=null;
function esc(s){return String(s==null?'':s).replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]))}
function pill(el,cls,txt){el.className='pill '+cls;el.textContent=txt}
function render(s){
 const p=s.planner||{};pill($('pl'),p.ok?'ok':'bad',p.ok?('계획기 '+p.backend+' · '+p.model):('계획기 '+(p.error||'오류')));
 const c=s.camera||{};pill($('cm'),c.ok?'ok':'bad',c.ok?'카메라 OK':'카메라 '+(c.msg||''));
 const a=s.arm||{};pill($('ar'),a.look===true?'ok':(a.look===false?'warn':''),a.look===true?'팔 LOOK':(a.look===false?'팔 LOOK 아님 ('+a.err_deg+'°)':'팔 ?'));
 busy=s.busy;pill($('bz'),busy?'warn':'ok',busy?'처리 중':'대기');$('b').disabled=busy||sending;$('c').disabled=busy;
 $('sp').style.display=busy?'':'none';
 const allow=!!(s.modes&&s.modes.go);const en=allow&&$('gc').checked;$('go').disabled=!en;$('scm').disabled=!en;$('gob').style.display=allow?'':'none';
 $('gol').title=$('scl').title=allow?'':'서버가 --allow-go 없이 시작됨';
 if(!en&&document.querySelector('input[name=m]:checked').value!=='dry'){document.querySelector('input[name=m][value=dry]').checked=true}
 document.querySelectorAll('.btns button').forEach(b=>b.disabled=busy);
 const sv=(s.arm&&s.arm.servo)||null;pill($('ag'),sv?(Math.abs(sv[0]-90)<=3?'ok':'warn'):'',sv?('서보1 '+sv[0]+'° '+({110:'BASE_LEFT',90:'LOOK',70:'BASE_RIGHT'}[Math.round(sv[0]/10)*10]||'')):'각도 ?');
 renderScan(s);
 const r=s.current||s.last;
 pend=s.pending_clarify||null;$('cq').style.display=pend?'':'none';
 if(pend){$('cqq').textContent=pend.question||'(질문 없음)';$('cqc').textContent=pend.command}
 $('rt').style.display=(r&&r.result_text)?'':'none';$('rt').innerHTML=(r&&r.result_text)?'<b>'+esc(r.result_text)+'</b>':'';
 const x=r&&r.exec;if(x){const col={'완료':'ok','dry 통과':'ok','들고 정지':'ok','완료(확인 못 함)':'warn','중단':'bad','실패':'bad','차단':'warn','재시도':'warn','정지':'warn','대상 아님':''};
  $('ex').className='';$('ex').innerHTML='<div>'+esc(x.level)+' · <b>'+(x.mode==='go'?'실제 구동':'Dry-run')+'</b> · '+esc(x.phase)+(x.result?(' · 결과 <b>'+esc(x.result)+'</b>'):'')+'</div>'+
  (x.reason?'<div class="err">'+esc(x.reason)+'</div>':'')+(x.tasks.length?'<table><tr><th>#</th><th>대상</th><th>상자</th><th>좌표</th><th>상태</th></tr>'+x.tasks.map(t=>'<tr><td>'+t.i+'</td><td>'+esc(t.label||t.target)+'</td><td>'+esc(t.box)+'</td><td>'+esc((t.xy||t.plan_xy||[]).join(', '))+'</td><td><span class="'+(col[t.state]||'')+'">'+esc(t.state)+'</span>'+(t.attempt>1?' ('+t.attempt+'회차)':'')+
  ((t.votes||t.hold||t.warn||((t.state==='실패'||t.state==='차단'||t.state==='대상 아님')&&t.detail))?'<br><span class="muted" style="font-size:11px">'+esc([t.votes?'득표 '+t.votes:'',t.hold,t.warn,(t.state==='실패'||t.state==='차단'||t.state==='대상 아님')?t.detail:''].filter(Boolean).join(' · '))+'</span>':'')+'</td></tr>').join('')+'</table>':'')}
 else if(!s.current){$('ex').className='muted';$('ex').textContent=r?'실행 없음':'-'}
 const tm=(r&&r.timing)||{};
 const ex2=(r&&r.exec)||{};
 $('st').innerHTML=r?('<span class="muted">작업 '+r.job_id+' · '+esc(r.command)+' · '+esc(r.mode)+(r.obs?' · 관측 '+esc(r.obs):'')+' · YOLO '+esc(s.yolo_model||'-')+' · 경로 '+esc(s.path_mode==='guard'?'충돌 회피 (연구용)':'기존 (legacy)')+'</span><br>단계: <b>'+esc(r.stage)+'</b>'+
  (s.current&&s.elapsed_s!=null?' · <b>경과 '+s.elapsed_s+' / '+s.time_limit_s+'s</b>':'')+
  (ex2.result?' · 실행 결과 <b>'+esc(ex2.result)+'</b>'+(ex2.reason?' ('+esc(ex2.reason)+')':''):'')+
  ((ex2.returns&&ex2.returns.length)?' · 복귀 검사 '+ex2.returns.length+'회':'')+
  (r.scan_round&&s.current?' · <b>전체 탐색 '+esc(r.scan_round)+'</b>':'')+(r.total_s!=null?' · 전체 '+r.total_s+'s':'')+(tm.scan_s!=null?' · 탐색 '+tm.scan_s+'s':'')+(tm.planner_s!=null?' · Gemini '+tm.planner_s+'s':'')+
  (r.scene_source?'<br><span class="muted">장면: '+esc(r.scene_source)+(r.scan_reason?' ('+esc(r.scan_reason)+')':'')+'</span>':'')+
  (r.scan_note?'<br><span style="color:var(--warn)">'+esc(r.scan_note)+'</span>':'')):'';
 if(r&&r.objects){$('ob').className='';$('ob').innerHTML=r.objects.length?'<table><tr><th>id</th><th>최종 클래스</th><th>x</th><th>y</th><th>conf</th><th>득표 (평균 conf)</th><th>상태</th></tr>'+r.objects.map(o=>'<tr><td>'+o.id+'</td><td>'+esc(o.name)+'</td><td>'+o.x+'</td><td>'+o.y+'</td><td>'+o.conf+'</td><td>'+vt(o)+'</td><td>'+ostate(o)+'</td></tr>').join('')+'</table>':'검출된 물체 없음'}
 else if(!r){$('ob').textContent='-'}
 if(r&&r.plan){$('pj').textContent=JSON.stringify(r.plan,null,2);
  $('pm').innerHTML='모델 '+esc(r.model)+' · 계획기 '+r.planner_latency_s+'s · 수준 '+esc(r.level)+(r.retried?' · 재요청 1회':'')+(r.planner_source?' · 출처 '+esc(r.planner_source):'');
  $('sd').innerHTML=(r.steps_desc&&r.steps_desc.length)?'<ul>'+r.steps_desc.map(x=>'<li>'+esc(x)+'</li>').join('')+'</ul>':(r.plan.message?'<div>'+esc(r.plan.message)+'</div>':'')}
 else if(r&&!s.current){$('pj').textContent='-';$('pm').textContent='';$('sd').innerHTML=''}
 const e=[];if(r&&r.validation_errors&&r.validation_errors.length)e.push('검증: '+r.validation_errors.join('; '));if(r&&r.error)e.push(r.error);
 $('er').className=e.length?'err':'muted';$('er').textContent=e.length?e.join('\\n'):'없음';
 $('hi').innerHTML=(s.history&&s.history.length)?'<table>'+s.history.map(h=>'<tr><td>#'+h.job_id+'</td><td>'+esc(h.command)+'</td><td>'+esc(h.mode)+'</td><td>'+esc(h.status||'-')+'</td><td>'+(h.error?'<span class="err">오류</span>':'')+'</td><td>'+h.total_s+'s</td></tr>').join('')+'</table>':'-';
 const L=$('log'),bottom=L.scrollTop+L.clientHeight>=L.scrollHeight-8;L.textContent=(s.log||[]).join('\\n');if(bottom)L.scrollTop=L.scrollHeight}
const seen={};
function ostate(o){if(o.uncertain||o.countable===false)return '<span style="color:var(--warn)">불확실 중복</span>';
 if(o.graspable===false)return '<span class="err">파지 불가</span>';
 if(o.hold||(o.class_status&&o.class_status!=='confirmed'))return '<span style="color:var(--warn)">보류 (파지 전 재확인)</span>';return '확정'}
function vt(o){const v=o.votes||{},m=o.mean_conf||{};const k=Object.keys(v).sort((a,b)=>v[b]-v[a]||(m[b]||0)-(m[a]||0));
 return k.length?k.map(c=>esc(c)+' '+v[c]+'표 ('+(m[c]!=null?Number(m[c]).toFixed(2):'-')+')').join('<br>'):'-'}
function renderScan(s){
 const vs=s.views||{};for(const k of ['110','90','70']){const v=vs[k];if(v&&seen[k]!==v.seq){seen[k]=v.seq;$('g'+k).src='/view/'+k+'.jpg?'+v.seq}
  $('c'+k).textContent=({110:'BASE_LEFT 110°',90:'LOOK 90°',70:'BASE_RIGHT 70°'}[k])+(v?(' · '+v.t+' · 검출 '+v.n+(v.t_total!=null?' · '+v.t_total+'s':'')+' · 작업 '+v.job_id):' · 촬영 없음')}
 const sc=s.scan;if(!sc){return}
 const st={ok:'ok',stopped:'warn',aborted:'bad'}[sc.status]||'';
 $('sc').className='stage';$('sc').innerHTML='<span class="'+st+'">'+esc(sc.status)+'</span> · 작업 '+sc.job_id+' · '+sc.t+' · 전체 '+sc.t_total+'s · 순서 '+esc(sc.seq.join(' → '))+' · 전체 탐색 '+(sc.rounds_done||1)+'/'+(sc.rounds||1)+'회<br>'+
  sc.views.map(v=>(sc.rounds>1?v.round+'회차 ':'')+esc(v.name)+' '+(v.t_total!=null?v.t_total+'s':'')+' (검출 '+v.n+')').join(' · ')+(sc.reason?'<div class="err">'+esc(sc.reason)+'</div>':'');
 const ob=sc.objects||[];
 $('fo').className='tbl';$('fo').innerHTML=ob.length?'<table><tr><th>id</th><th>최종 클래스</th><th>x</th><th>y</th><th>conf</th><th>득표 (평균 conf)</th><th>관측 (대표)</th><th>횟수</th><th>잘림</th><th>클래스</th><th>파지</th></tr>'+ob.map(o=>
  '<tr><td>'+o.id+'</td><td>'+esc(o.name)+'</td><td>'+o.x+'</td><td>'+o.y+'</td><td>'+o.conf+'</td><td>'+vt(o)+'</td><td>'+esc(o.views.join(', '))+' <span class="muted">('+esc(o.rep_view)+')</span>'+
  (o.missed_views.length?'<br><span class="muted">미검출: '+esc(o.missed_views.join(', '))+'</span>':'')+'</td><td>'+o.n_obs+'</td><td>'+(o.edge?'<span class="warn">잘림</span>':(o.edge_any?'일부':'-'))+'</td><td>'+
  (o.class_split?'<span class="warn">이중 검출→투표</span>':'-')+'</td><td>'+(o.graspable?'<span class="ok">가능</span>':'<span class="bad">차단</span><br><span class="muted">'+esc(o.block.join('; '))+'</span>')+'</td></tr>').join('')+'</table>':'검출된 물체 없음';
 drawMap(sc)}
function drawMap(sc){const c=$('map'),g=c.getContext('2d'),W=c.width,H=c.height;g.clearRect(0,0,W,H);
 const cv=sc.coverage;if(!cv){$('cv').textContent='관측 범위 없음';return}
 const X0=30,X1=340,Y0=-270,Y1=270,px=y=>(Y1-y)/(Y1-Y0)*W,py=x=>(X1-x)/(X1-X0)*H,cs=cv.grid/(Y1-Y0)*W;
 for(const [x,y,k] of cv.cells){g.fillStyle=k===0?'#3a2a2a':(k===2?'#2f4f3a':'#22324a');g.fillRect(px(y)-cs/2,py(x)-cs/2,cs,cs)}
 const col={BASE_LEFT:'#f5b041',LOOK:'#5b9dff',BASE_RIGHT:'#c39bff'};
 for(const [n,pts] of Object.entries(cv.polys)){g.strokeStyle=col[n]||'#fff';g.lineWidth=1.5;g.beginPath();pts.forEach((p,i)=>{const u=px(p[1]),v=py(p[0]);i?g.lineTo(u,v):g.moveTo(u,v)});g.closePath();g.stroke()}
 g.fillStyle='#888';g.fillRect(px(0)-6,py(30)-6,12,12);
 for(const o of sc.objects||[]){g.fillStyle=o.graspable?'#3ecf8e':(o.ambiguous?'#f5b041':'#ff6b6b');g.beginPath();g.arc(px(o.y),py(o.x),6,0,7);g.fill();
  g.fillStyle='#e7e9ee';g.font='11px sans-serif';g.fillText(o.id+' '+o.name.split(':').pop().slice(0,12),px(o.y)+8,py(o.x)+4)}
 $('cv').innerHTML='관측: '+esc(cv.views.join(', '))+' · 집기 가능 바닥 '+cv.workspace_cm2+' cm² 중 관측 '+cv.observed_pct+'% (물체 전체 '+cv.full_pct+'%), 관측 못 함 '+cv.unobserved_cm2+' cm²<br>'+
  '<span style="color:#c86">■</span> 관측 못 함 (물체가 있을 수 있음) <span style="color:#4a7ab0">■</span> 관측함·물체 없음 <span style="color:#4f8f6a">■</span> 물체 근처 · 선: 자세별 화면 범위<br>'+esc(cv.note)}
async function postCmd(body){if(busy||sending)return;sending=true;$('fe').textContent='';
 try{const r=await fetch('/api/command',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
  const j=await r.json();if(!r.ok)$('fe').textContent=j.error||('HTTP '+r.status);}catch(e){$('fe').textContent='전송 실패: '+e}finally{sending=false;tick()}}
document.querySelectorAll('.btns button').forEach(b=>b.onclick=()=>{const t=b.dataset.t;
 if((t==='fullscan'||t==='home'||(t==='view'&&b.dataset.s!=='90'))&&!confirm('로봇팔 베이스가 회전합니다. 팔 주변과 로봇 앞 15 cm 안에 키 큰 물체가 없습니까?'))return;
 postCmd({task:t,s1:b.dataset.s?Number(b.dataset.s):null,confirm_go:$('gc').checked,confirm_rotate:$('rc').checked})});
async function tick(){try{render(await (await fetch('/api/state')).json())}catch(e){pill($('bz'),'bad','서버 연결 끊김')}}
$('gc').onchange=()=>{if(!$('gc').checked)document.querySelector('input[name=m][value=dry]').checked=true;tick()};
$('sp').onclick=async()=>{try{await fetch('/api/stop',{method:'POST'})}catch(e){}tick()};
$('cx').onclick=async()=>{try{await fetch('/api/clarify/cancel',{method:'POST'})}catch(e){}tick()};
document.querySelectorAll('input[name=t]').forEach(e=>e.onchange=()=>{$('c').disabled=e.value==='l2'&&e.checked});
$('f').onsubmit=async ev=>{ev.preventDefault();const task=document.querySelector('input[name=t]:checked').value;
 const cmd=$('c').value.trim();if((task==='nl'&&!cmd)||busy||sending)return;
 const mode=document.querySelector('input[name=m]:checked').value,obs=document.querySelector('input[name=o]:checked').value;
 if(mode==='go'&&!confirm('실제로 로봇팔이 움직입니다 (관측 회전 + 파지). 작업대와 팔 주변이 비었습니까?'))return;
 if(mode==='scan'&&obs==='auto'&&!confirm('베이스가 회전할 수 있습니다 (파지는 안 함). 팔 주변이 비었습니까?'))return;
 $('b').disabled=true;
 const body={task:task,command:cmd,mode:mode,obs:obs,confirm_go:mode!=='dry'&&$('gc').checked,confirm_rotate:$('rc').checked,no_image:$('ni').checked};
 if(task==='nl'&&pend&&$('ra').checked)body.reply_to=pend.job_id;
 postCmd(body)};
async function simLoad(){try{const j=await (await fetch('/api/sim')).json();
 $('sm').innerHTML=(j.runtime?'<span class="ok">시뮬레이터 실행 가능</span>':'<span class="warn">'+esc(j.runtime_note)+'</span>')+'<br>노트북 실행: '+j.laptop_cmds.map(esc).join('<br>');
 $('sr').textContent=j.files['RESULTS.md']||'-';$('sl').textContent=(j.agent_log||[]).join('\\n')||'-';
 $('si').innerHTML=(j.images||[]).map(n=>'<figure><a href="/sim/'+n+'" target="_blank"><img src="/sim/'+n+'"></a><figcaption>'+esc(n)+'</figcaption></figure>').join('')}catch(e){$('sm').textContent='sim14 정보 실패: '+e}}
async function simPost(path){const c=$('sc_cmd').value.trim();if(!c)return;$('so').textContent='...';
 try{const r=await fetch(path,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({command:c})});const j=await r.json();
  $('so').textContent=JSON.stringify(j,null,2)}catch(e){$('so').textContent='실패: '+e}}
$('sp1').onclick=()=>simPost('/api/sim/plan');$('sp2').onclick=()=>simPost('/api/sim/run');$('sf').onsubmit=e=>{e.preventDefault();simPost('/api/sim/plan')};
simLoad();setInterval(tick,700);tick();
</script></body></html>"""


# ================================================================ main
def main():
    ap = argparse.ArgumentParser(description="웹 자연어 명령 (Dry-run)")
    ap.add_argument("--host", default="127.0.0.1", help="기본 127.0.0.1 (SSH 포트 포워딩으로 접속)")
    ap.add_argument("--port", type=int, default=8095)
    ap.add_argument("--cam", type=int, default=0)
    ap.add_argument("--conf", type=float, default=0.5, help="물체 탐색 (검출기) 기준")
    ap.add_argument("--class-conf", type=float, default=None,
                    help="클래스 확정 기준 (multi_view.CLASS_CONF): 잘리지 않고 이 이상인 검출만 확정 근거, 미만은 가중치 낮춤")
    ap.add_argument("--exposure-priority", choices=("keep", "0", "1"), default="0",
                    help="카메라 exposure_auto_priority. 기본 0 = detect_web 과 같은 조건 (keep: 바꾸지 않고 기록만)")
    ap.add_argument("--no-roi", action="store_true", help="roi_config.json 을 쓰지 않음 (run_command 와 같음)")
    ap.add_argument("--allow-go", action="store_true",
                    help="웹에서 실제 구동을 선택할 수 있게 함 (없으면 Dry-run 만. 켜도 기본 선택은 Dry-run)")
    args = ap.parse_args()
    global ALLOW_GO
    ALLOW_GO = bool(args.allow_go)
    if args.class_conf is not None:                       # 지정하면 class_vote.json 보다 우선
        MV.CLASS_CONF = float(args.class_conf)
    print(u"클래스 확정 설정: CLASS_CONF %.2f LOW_CONF_W %.2f EDGE_MINOR_W %.2f EDGE_W %.2f AMBIG_RATIO %.2f (class_vote.json %s)"
          % (MV.CLASS_CONF, MV.LOW_CONF_W, MV.EDGE_MINOR_W, MV.EDGE_W, MV.AMBIG_RATIO,
             u"적용" if os.path.exists(MV.CLASS_CFG) else u"없음 - 기본값"))

    if (getattr(sys.stdout, "encoding", "") or "").lower().replace("-", "") != "utf8":   # nohup / SSH 로케일 대비
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)
    web = WebView(args.port, args.host, u"DOFBOT 명령", page=None, route=None)
    web.route = make_route(web, args)
    sys.stdout = TeeStdout(web, sys.stdout)
    print(u"웹 명령 서버: http://%s:%d  (계획기 %s, 실제 구동 %s)"
          % (args.host, args.port, PLANNER_URL, u"허용 (--allow-go)" if ALLOW_GO else u"꺼짐 - Dry-run 만"))

    signal.signal(signal.SIGTERM, lambda *a: STOP.set())
    threading.Thread(target=planner_watch, name="planner-watch", daemon=True).start()
    w = Worker(web, args)
    w.start()
    w.ready.wait()
    if w.fatal:
        STOP.set()
        web.close()
        sys.exit(w.fatal)
    print(u"준비 완료. 노트북: ssh -N -L %d:127.0.0.1:%d nano8@<젯슨IP>  -> http://127.0.0.1:%d"
          % (args.port, args.port, args.port))
    try:
        while not STOP.is_set() and w.is_alive():
            STOP.wait(0.5)
    except KeyboardInterrupt:
        pass
    STOP.set()
    w.join(10)
    web.close()
    print(u"종료")


if __name__ == "__main__":
    main()
