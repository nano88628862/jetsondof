# -*- coding: utf-8 -*-
"""웹 UI 로 반구 5시점 촬영 (Jetson 에서 실행, 브라우저에서 버튼으로 촬영)

    python3 capture_web.py                      # http://<젯슨IP>:8090
    python3 capture_web.py --port 8091 --conf 0.4

화면
    왼쪽  : 실시간 카메라 (LOOK 자세). 초록 사각형 = 물체를 놓을 권장 구역, 검출 상자 초록 = 촬영 가능, 빨강 = 화면 끝에 잘림
            라벨 · 저장 폴더를 고르고 [촬영] -> auto_capture 와 같은 5시점 촬영
    오른쪽: 저장된 사진 (최근 순). 빨간 테두리 = 물체가 잘린 사진. 선택 삭제 / 잘린 사진 모두 삭제 / ZIP 다운로드

물체가 화면 끝에 잘린 사진은 기본으로 저장하지 않는다 (화면의 '잘린 사진 버리기' 체크).
촬영 옵션 (--R, --conf, --no-track 등) 은 auto_capture.py 와 같다.
카메라는 한 프로그램만 열 수 있으므로 detect_web.py / live_web.py / auto_capture.py 와 동시에 실행할 수 없다.
노트북으로 바로 받으려면 노트북에서:  python capture_sync.py --web
"""
import csv
import io
import json
import os
import re
import sys
import threading
import time
import zipfile

import cv2
import numpy as np

import auto_capture as AC
import vision as Vi
from web_view import WebView, TeeStdout
import label_editor as LE                  # 재학습 모드: 박스별 검수 편집기 (hybrid P1)
import testset_web as TW                   # 장면 기록 항목 · 서보 '읽기' 함수 재사용 (모터 쓰기 없음)
import observe_poses as OP                 # FIRST_LOOK / SECOND_LOOK(LOOK_WIDE) 판정 (원시 펄스 읽기만)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "tools"))
import pose_move as PM                     # 자세 이동: 경로 검사 · 실제 이동 함수 재사용 (--allow-pose-move 일 때만 이동)
import roi_filter as RF                    # P4 작업 영역 (run_command 와 같은 판정)

MOVABLE = ("look", "look_left", "look_right")   # 웹에서 승인 후 이동할 수 있는 관측 자세
MOVE_PLAN_TTL = 60
BASE_VIEWS = {110.0: "BASE_LEFT", 90.0: "LOOK", 70.0: "BASE_RIGHT"}   # multi_view.VIEWS 와 같은 베이스 회전 관측 (서보 1 만)
BASE_MS_PER_DEG = 25                            # 베이스 회전 속도 (도당 ms, 최소 600 ms)                              # 보여 준 이동 계획의 유효 시간 (초)
POSE_LOG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "log", "pose_move.log")

V = AC.V
SUBS = {"images": ".jpg", "white": ".jpg", "fg": ".png", "crops": ".png", "masks": ".png",
        "labels": ".txt", "labels_seg": ".txt", "meta": ".json", "preview": ".jpg"}
# 재학습 데이터 (오검출 바로잡기): [현재 화면 고정 -> 박스 검수] 로 박스마다 클래스를 따로 정해 저장 (label_editor.py).
#   (예전: 고른 '정답 클래스' 하나를 화면의 모든 박스에 붙여 저장 -> 섞인 장면의 라벨이 틀어지는 문제가 있었음)
# 박스 0개 저장(배경)은 '물체 없음 확인' 체크가 있어야 한다 (미검출 물체가 있는 사진이 배경으로 들어가는 것 방지)
CAND_CONF = 0.25                           # 화면 고정 때 다시 검출하는 낮은 임계값 (놓친 물체 후보까지 보여 줌)
RETRAIN_OUT = "retrain_data"
# 재학습 '원본' 촬영 (라벨 없음): 사진 + 장면 기록만. 라벨은 나중에 사람이 (갤러리 [검수] 또는 CVAT)
RAW_OUT = "retrain_raw"
RAW_CONDITIONS = [                          # (id, 설명, 권장 장수)
    ("vita_nocap", "정상 비타500 + 뚜껑 없는 비타500", 10),
    ("vita_label", "정상 비타500 + 라벨 손상 비타500", 10),
    ("vita_mixed", "비타500 + 다른 물체 혼합", 10),
    ("cube_eraser", "불량 큐브 + 지우개", 10),
    ("cube_faces", "불량 큐브의 다양한 면", 10),
    ("other", "기타", 0),
]
CUT = ("none", "partial", "heavy")          # 화면 가장자리에 잘린 정도
CUBE_COLORS = {"green": "초록", "yellow": "노랑", "red": "빨강", "purple": "보라"}
# 자세별 권장 촬영 목표 (사진 수, 저장 제한 아님): (id, 설명, LOOK, LOOK_WIDE)
RAW_TARGETS = [("vita_normal", "정상 비타500", 10, 15), ("missing_cap", "뚜껑 없는 비타500", 10, 15),
               ("damaged_label", "라벨 손상 비타500", 10, 15), ("normal_defect_mix", "정상 · 불량 혼합 장면", 5, 10),
               ("vita_with_other", "비타500 + 다른 물체", 5, 15)]
VITA_DEFECTS = ("missing_cap", "damaged_label")
BACKGROUND = "__background__"
EDGE = 3                                   # 화면 끝에서 이 픽셀 이내면 '잘림'
# 촬영 설정. 팔이 닿는 범위 때문에 거리(R)를 늘리면 좌우 각도가 줄어든다 (Jetson 기구학으로 계산해 고른 값)
#   far : 렌즈~물체 210~240 mm, 좌우 최대 약 ±17 도  (물체를 베이스에서 220~240 mm 에)
#   wide: 렌즈~물체 185~200 mm, 좌우 최대 약 ±30 도  (물체를 195~225 mm 에)
PRESETS = {
    "far": dict(R=240.0, views="front:0:55,left:15:57,right:-15:57,left_wide:25:62,right_wide:-25:62",
                zone=(220.0, 240.0, -25.0, 25.0), text="멀리 (거리 우선, R 240)"),
    "wide": dict(R=200.0, views=None, zone=(195.0, 225.0, -25.0, 25.0), text="가까이 (각도 우선, R 200)"),
}
ZONE = PRESETS["far"]["zone"]              # 권장 위치 x0, x1, y0, y1 (mm, 베이스 기준). 설정에 따라 바뀜
NAME_RE = re.compile(r"^[0-9A-Za-z가-힣_\-]+$")


def is_cut(box, W, H):
    x1, y1, x2, y2 = box
    return x1 <= EDGE or y1 <= EDGE or x2 >= W - 1 - EDGE or y2 >= H - 1 - EDGE


def label_is_cut(path):
    """YOLO 라벨 (정규화 cx cy w h) 로 잘림 판정"""
    try:
        with open(path) as f:
            _, cx, cy, w, h = [float(v) for v in f.read().split()[:5]]
    except Exception:
        return False
    e = 0.006
    return cx - w / 2 <= e or cy - h / 2 <= e or cx + w / 2 >= 1 - e or cy + h / 2 >= 1 - e


# ================================================================ 저장 (잘린 사진 거르기)
class Writer(AC.DatasetWriter):
    def __init__(self, root):
        AC.DatasetWriter.__init__(self, root)
        self.skip_cut = True
        self.kept, self.dropped = [], []

    def save(self, name, label, img, mask, box, row, meta):
        H, W = img.shape[:2]
        b = (Vi.mask_bbox(mask) if mask is not None else None) or box
        if self.skip_cut and b is not None and is_cut(b, W, H):
            self.dropped.append(name)
            return False
        ok = AC.DatasetWriter.save(self, name, label, img, mask, box, row, meta)
        self.kept.append(name)
        return ok

    def delete(self, names):
        names = [n for n in names if NAME_RE.match(n)]
        n_files = 0
        for sub, ext in SUBS.items():
            for n in names:
                p = os.path.join(self.root, sub, n + ext)
                if os.path.exists(p):
                    os.remove(p)
                    n_files += 1
        if os.path.exists(self.csv_path):
            with open(self.csv_path, encoding="utf-8") as f:
                lines = f.readlines()
            keep = [l for l in lines if not any(l.startswith(n + ".jpg,") for n in names)]
            with open(self.csv_path, "w", encoding="utf-8", newline="") as f:
                f.writelines(keep)
        return n_files

    def listing(self):
        d = os.path.join(self.root, "images")
        names = sorted((f[:-4] for f in os.listdir(d) if f.endswith(".jpg")), reverse=True) if os.path.isdir(d) else []
        has_prev = os.path.isdir(os.path.join(self.root, "preview"))
        return [dict(name=n, cut=label_is_cut(os.path.join(self.root, "labels", n + ".txt")),
                     thumb="preview" if has_prev and os.path.exists(os.path.join(self.root, "preview", n + ".jpg"))
                     else "images") for n in names]


class DropFilter(object):
    """run_session 이 버린 사진도 '저장:' 이라고 찍으므로 그 줄을 '버림' 으로 바꿔 보여 준다"""

    def __init__(self, stream, writers):
        self.stream, self.writers, self.buf = stream, writers, ""

    def write(self, s):
        self.buf += s
        while "\n" in self.buf:
            line, self.buf = self.buf.split("\n", 1)
            m = re.match(r"\s+저장: (\S+)\.jpg", line)
            if m and any(m.group(1) in w.dropped for w in self.writers.values()):
                line = "  [버림] %s  (물체가 화면 끝에 잘림 -> 저장 안 함)" % m.group(1)
            self.stream.write(line + "\n")

    def flush(self):
        self.stream.flush()

    def __getattr__(self, k):
        return getattr(self.stream, k)


# ================================================================ 화면
PAGE = r"""<!doctype html><html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>__TITLE__</title>
<style>
:root{--bg:#111;--panel:#1b1b1b;--line:#333;--fg:#eee;--dim:#999;--ok:#3c3;--bad:#e44;--acc:#2a7de1}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font-family:sans-serif;font-size:14px}
header{padding:10px 16px;border-bottom:1px solid var(--line);display:flex;gap:12px;align-items:center}
header b{font-size:16px}#conn{color:var(--dim);font-size:12px}
main{display:flex;flex-wrap:wrap;gap:16px;padding:16px}
.col{display:flex;flex-direction:column;gap:12px;min-width:0}
#left{flex:0 1 660px}#right{flex:1 1 420px}
.card{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:12px}
#v{width:100%;max-width:640px;aspect-ratio:4/3;background:#000;border-radius:6px;display:block}
table{border-collapse:collapse;width:100%}td{padding:3px 6px;vertical-align:top}td:first-child{color:var(--dim);white-space:nowrap;width:90px}
.row{display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin-bottom:8px}
label{color:var(--dim)}input,select{background:#000;color:var(--fg);border:1px solid var(--line);border-radius:4px;padding:6px}
input[type=text]{width:150px}input[type=number]{width:80px}
button{background:#2b2b2b;color:var(--fg);border:1px solid var(--line);border-radius:6px;padding:7px 12px;cursor:pointer}
button:hover{border-color:#666}button:disabled{opacity:.45;cursor:default}
#shot{background:var(--acc);border-color:var(--acc);font-size:18px;font-weight:bold;padding:12px 28px}
.danger{border-color:#733}
#verdict{font-weight:bold}.ok{color:var(--ok)}.bad{color:var(--bad)}
#log{background:#000;border:1px solid var(--line);padding:6px;height:200px;overflow-y:auto;font:12px monospace;white-space:pre-wrap}
#gal{display:grid;grid-template-columns:repeat(auto-fill,minmax(150px,1fr));gap:8px;max-height:72vh;overflow-y:auto}
.it{position:relative;border:2px solid var(--line);border-radius:6px;overflow:hidden;background:#000}
.it.cut{border-color:var(--bad)}.it img{width:100%;display:block;aspect-ratio:4/3;object-fit:cover;cursor:zoom-in}
.it .cap{font-size:11px;padding:3px 5px;color:var(--dim);display:flex;justify-content:space-between;gap:4px}
.it input{position:absolute;top:6px;left:6px;width:18px;height:18px}
.it .tag{position:absolute;top:6px;right:6px;background:var(--bad);color:#fff;font-size:11px;padding:1px 5px;border-radius:4px}
#zoom{position:fixed;inset:0;background:rgba(0,0,0,.88);display:none;align-items:center;justify-content:center;flex-direction:column;gap:8px}
#zoom img{max-width:95vw;max-height:85vh}#zoom div{color:#ccc}
small{color:var(--dim)}
@media (max-width:700px){main{padding:8px}#left,#right{flex:1 1 100%}}
/* ---- 원본 촬영 (한 화면) ---- */
#hdr{display:flex;gap:10px;align-items:center;padding:6px 12px;border-bottom:1px solid var(--line);height:44px}
#hdr b{font-size:15px}.tab{padding:6px 12px}.tab.on{background:var(--acc);border-color:var(--acc)}
#rawview{display:flex;flex-direction:column;height:calc(100vh - 44px);overflow:hidden}
#rtop{display:flex;flex-wrap:wrap;gap:8px 14px;align-items:center;padding:6px 12px;border-bottom:1px solid var(--line);font-size:13px}
.mode{padding:6px 14px;font-weight:bold}.bb{padding:6px 10px}#rbase{display:inline-flex;gap:4px;align-items:center}.mode.on{background:#1c5a2a;border-color:#3c3}
.badge{padding:3px 8px;border-radius:4px;background:#222;border:1px solid #444}.badge.ok{border-color:#3c3;color:#7f7}.badge.bad{border-color:#e44;color:#f88}
#rgrid{flex:1;display:flex;gap:10px;padding:8px 10px;min-height:0}
#vbox{height:100%;aspect-ratio:4/3;max-width:64vw;background:#000;border-radius:6px;display:flex;align-items:center;justify-content:center;flex:none}
#rv{width:100%;height:100%;object-fit:contain;display:block}
#rpanel{flex:1;min-width:300px;display:flex;flex-direction:column;gap:6px;min-height:0}
#rlist{flex:1;overflow-y:auto;background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:6px 8px}
.ogrp{font-weight:bold;margin:2px 0 2px}.ogrp.def{color:#f9a}.orow{display:flex;align-items:center;gap:6px;padding:1px 0;flex-wrap:wrap}
.orow .nm{flex:1;min-width:120px}.orow input[type=number]{width:46px;text-align:center;padding:2px}
.pm{width:30px;padding:2px 0;font-weight:bold}.vis{display:flex;gap:4px;flex-wrap:wrap;width:100%;padding-left:12px}
.vis select{padding:3px;font-size:12px}#rai{font-size:12px;color:var(--dim)}
#rbottom{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:8px;display:flex;flex-direction:column;gap:6px}
#rsum{font-size:14px}#rawsave{background:var(--acc);border-color:var(--acc);font-size:20px;font-weight:bold;padding:12px;width:100%}
#rthumb{height:48px;border-radius:4px;display:none}#rmsg{font-size:13px;white-space:pre-wrap;min-height:18px}
#toast{position:fixed;top:52px;right:14px;padding:10px 16px;border-radius:6px;background:#1c5a2a;display:none;z-index:60;font-weight:bold}
#toast.bad{background:#7a1f1f}#rtargets{display:none;position:fixed;top:90px;left:12px;z-index:55;background:#1b1b1b;border:1px solid #555;border-radius:8px;padding:10px;max-height:80vh;overflow:auto}
#rtargets td{padding:2px 8px;text-align:right}#rtargets td:first-child{text-align:left;width:auto}
#rmove{background:#7a5a10;border-color:#c90;font-weight:bold}#rmvst{font-weight:bold}
#mvdlg{display:none;position:fixed;inset:0;background:rgba(0,0,0,.7);z-index:70;align-items:center;justify-content:center}
#mvbox{background:#1b1b1b;border:2px solid #c90;border-radius:10px;padding:16px;max-width:560px;width:92vw;font-size:14px}
#mvtxt{white-space:pre-wrap;font-family:monospace;font-size:12px;background:#000;padding:8px;border-radius:6px;max-height:40vh;overflow:auto}
#mvgo{background:#7a5a10;border-color:#c90;font-weight:bold;padding:8px 18px}
#roidlg{display:none;position:fixed;inset:0;background:rgba(0,0,0,.85);z-index:72;flex-direction:column;align-items:center;justify-content:center;gap:6px;padding:8px}
#roican{max-width:96vw;max-height:72vh;cursor:crosshair;background:#000;border:1px solid #555}
#roibar{display:flex;flex-wrap:wrap;gap:6px;align-items:center;font-size:13px;max-width:96vw}
.rk.on{outline:2px solid #fff;font-weight:bold}#roimsg{font-size:13px;white-space:pre-wrap;max-width:96vw}
</style></head><body>
<div id="hdr"><b>__TITLE__</b>
  <button class="tab on" data-t="raw">원본 촬영</button><button class="tab" data-t="legacy">5시점 자동 촬영 · 재학습 검수 · 갤러리</button>
  <span id="conn"></span><span id="rdry" class="badge"></span></div>
<section id="rawview">
 <div id="rtop">
  <span>관측 자세</span><span id="rmodes"><button class="mode on" data-m="look">LOOK</button></span>
  <span>실제 자세 <span id="rpose" class="badge">-</span></span>
  <button id="rmove" style="display:none"></button><span id="rmvst"></span>
  <span id="rbase" style="display:none">베이스 <button class="bb" data-s="110">&#9664; BASE_LEFT 110</button><button class="bb" data-d="5">&#9664; 5&#176;</button><button class="bb" data-s="90">LOOK 90</button><button class="bb" data-d="-5">5&#176; &#9654;</button><button class="bb" data-s="70">BASE_RIGHT 70 &#9654;</button><span id="rbs1" class="badge">서보1 -</span></span>
  <span id="rres" class="badge">-</span><span id="rfps" class="badge">-</span>
  <button id="rtgtbtn">촬영 수량 <span id="rcnt">-</span></button>
  <button id="roibtn">작업 영역 (ROI)</button><span id="rroi" class="badge">ROI -</span>
  <button id="inspbtn" title="지금 화면의 ROI 후보를 노트북 VLM 으로 검사 (실시간 검출은 계속)">물체 검사 (VLM)</button>
 </div>
 <div id="rgrid">
  <div id="vbox"><img id="rv" alt="카메라"></div>
  <div id="rpanel">
   <div id="rlist">
    <div id="rai"></div><div id="rinsp" style="font-size:12px;margin:4px 0"></div>
    <div class="ogrp">정상 물체 (실제로 놓은 개수)</div><div id="robjs"></div>
    <div class="ogrp def" style="margin-top:8px">불량품 (개수 · 결함이 보이는 정도)</div><div id="rdefs"></div>
    <details style="margin-top:8px"><summary><small>선택 항목 (교체 묶음 · 잘림 · 메모 · 같은 장면도 저장)</small></summary>
     <div class="row"><label>교체 묶음</label><input type="text" id="rswap" placeholder="예: A1"><button id="rswapnew">새 묶음</button></div>
     <div class="row"><label><input type="checkbox" id="rcutany"> 화면 가장자리에 잘린 물체 있음</label></div>
     <div class="row"><label>메모</label><input type="text" id="rnote" style="width:200px"></div>
     <div class="row"><label><input type="checkbox" id="rforce"> 같은 장면이어도 저장</label></div>
    </details>
   </div>
   <div id="rbottom">
    <div class="row" style="margin:0"><label>장면 ID</label><input type="text" id="rscene" placeholder="(선택)" style="width:120px">
     <button id="rscenenew">새 장면</button>
     <label title="같은 배치를 LOOK · LEFT · RIGHT 에서 찍을 때"><input type="checkbox" id="rkeep"> 저장 후 기록 유지 (여러 자세 촬영)</label></div>
    <div id="rsum"></div>
    <button id="rawsave">원본 1장 저장 <small style="font-weight:normal">(Space)</small></button>
    <div style="display:flex;gap:8px;align-items:center"><img id="rthumb" alt="최근 저장"><div id="rmsg"></div></div>
   </div>
  </div>
 </div>
</section>
<div id="rtargets"></div><div id="toast"></div>
<div id="roidlg">
 <div id="roibar"><b>작업 영역 지정 (LOOK 원본 프레임)</b>
  <button class="rk on" data-k="pick" style="color:#0d0">Pick ROI</button><button class="rk" data-k="left_box" style="color:#09f">Left ROI</button>
  <button class="rk" data-k="right_box" style="color:#c0f">Right ROI</button>
  <button id="roiundo">점 하나 취소</button><button id="roiclr">이 영역 비우기 (미설정)</button>
  <button id="roisnap">화면 다시 찍기</button><button id="roisave" style="background:var(--acc);border-color:var(--acc)">저장</button><button id="roiclose">닫기</button></div>
 <canvas id="roican"></canvas>
 <div id="roimsg"></div></div>
<div id="mvdlg"><div id="mvbox"><b id="mvttl">자세 이동 승인</b><div id="mvtxt"></div>
 <p><label><input type="checkbox" id="mvok"> 작업대 위 물체를 모두 치웠고, 팔 주변에 손 · 물건이 없습니다</label></p>
 <div style="display:flex;gap:10px"><button id="mvgo" disabled>이동 승인</button><button id="mvno">취소 (이동 안 함)</button></div></div></div>
<main id="legacy" style="display:none">
<div class="col" id="left">
  <div class="card"><img id="v" alt="카메라"></div>
  <div class="card">
    <div class="row"><span>판정</span><span id="verdict">-</span></div>
    <div class="row">
      <label>라벨</label><input type="text" id="label" list="labels" value="__LABEL__">
      <datalist id="labels"><option value="defective"><option value="(검출 클래스)"></datalist>
      <label>저장 폴더</label><input type="text" id="out" list="outs" value="__OUT__"><datalist id="outs"></datalist>
    </div>
    <div class="row">
      <label>물체 높이 mm</label><input type="number" id="objh" placeholder="자동">
      <label><input type="checkbox" id="skipcut" checked> 잘린 사진 버리기</label>
    </div>
    <div class="row"><label>촬영 거리</label><select id="preset"></select></div>
    <div class="row"><button id="shot">촬영</button><span id="busy"></span></div>
    <small>초록 사각형 안에 물체를 놓고 [촬영]. 촬영 중에는 팔이 움직이니 손을 넣지 마세요.</small>
  </div>
  <div class="card">
    <div class="row"><b>재학습 데이터 (오검출 바로잡기)</b><span id="rcount"></span></div>
    <div class="row"><label>새 박스 기본 클래스</label><select id="rcls"><option value="">(사용 안 함)</option></select>
      <button id="freeze">현재 화면 고정 → 박스 검수</button></div>
    <small>[현재 화면 고정] 을 누르면 그 순간의 사진이 편집기로 열립니다. 박스마다 클래스를 고르고(확인), 틀린 박스는 삭제,
      놓친 물체는 빈 곳을 드래그해 추가, 모서리로 크기 조절. 모든 박스가 '확인' 이어야 저장됩니다.
      물체가 없는 장면은 '배경' 체크 후 저장. 원본 사진은 그대로, 덮어쓰기 없음. 저장 폴더: retrain_data (학습용 전용)</small>
  </div>
  <div class="card"><table id="s"></table></div>
  <div class="card"><b>로그</b><div id="log"></div></div>
</div>
<div class="col" id="right">
  <div class="card">
    <div class="row"><b>저장된 사진</b><select id="gout"></select><span id="galcount"></span></div>
    <div class="row">
      <button id="selcut">잘린 사진 선택</button><button id="selnone">선택 해제</button>
      <button id="del" class="danger">선택 삭제</button>
      <a id="zip" href="#"><button>ZIP 다운로드</button></a>
    </div>
    <div id="gal"></div>
  </div>
</div>
</main>
<div id="zoom"><img><div></div><button id="zrev">이 사진 검수 → 재학습 데이터(retrain_data)에 새 사본</button></div>
__EDITOR__
<script>
const $=s=>document.querySelector(s);let nlog=-1,gver=-1,items=[];
function out(){return $('#out').value.trim()||'dataset_defective'}
function gout(){return $('#gout').value||out()}
async function api(path,body){const r=await fetch(path,body?{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)}:{});
 const t=await r.text();let j;try{j=JSON.parse(t)}catch(e){j={error:t}}if(!r.ok&&!j.error)j.error=r.status;return j}
async function tick(){try{const r=await api('/api/state');
 $('#conn').textContent='연결됨';
 $('#s').innerHTML=Object.entries(r.stats).map(e=>'<tr><td>'+e[0]+'</td><td>'+e[1]+'</td></tr>').join('');
 const v=$('#verdict');v.textContent=r.verdict.text;v.className=r.verdict.ok?'ok':'bad';
 $('#shot').disabled=r.busy;$('#busy').textContent=r.busy?'촬영 중...':'';
 $('#outs').innerHTML=r.outs.map(o=>'<option value="'+o+'">').join('');
 const G=$('#gout'),gs=r.outs.join('|');if(G.dataset.v!==gs){const cur=G.value||out();G.dataset.v=gs;
  G.innerHTML=r.outs.map(o=>'<option value="'+o+'">'+o+'</option>').join('');if(r.outs.includes(cur))G.value=cur;gver=-1}
 const C=$('#rcls');if(C.options.length<2){C.innerHTML='<option value="">(사용 안 함)</option>'+
  r.classes.map(c=>'<option value="'+c+'">'+c+'</option>').join('')+'<option value="__background__">배경 (물체 없음)</option>'}
 if(document.activeElement!==C)C.value=r.rcls;
 $('#freeze').disabled=r.busy;$('#rcount').innerHTML='<small>retrain_data '+r.rcount+'장 (검수 '+r.rreviewed+')</small>';
 const P=$('#preset');if(!P.options.length){P.innerHTML=r.presets.map(p=>'<option value="'+p[0]+'">'+p[1]+'</option>').join('')}
 if(document.activeElement!==P)P.value=r.preset;
 if(r.log.length!==nlog){const L=$('#log');L.textContent=r.log.join('\n');L.scrollTop=L.scrollHeight;nlog=r.log.length}
 if(r.gver!==gver){gver=r.gver;gallery()}
}catch(e){$('#conn').textContent='서버 연결 끊김'}}
async function gallery(){const g=gout();const r=await api('/api/list?out='+encodeURIComponent(g));if(r.error)return;
 items=r.items;
 $('#galcount').innerHTML='<small>'+items.length+'장 (잘림 '+items.filter(i=>i.cut).length+')</small>';
 $('#zip').href='/zip/'+encodeURIComponent(g);
 $('#gal').innerHTML=items.map(i=>'<div class="it'+(i.cut?' cut':'')+'"><input type="checkbox" data-n="'+i.name+'">'+
  (i.cut?'<span class="tag">잘림</span>':'')+'<img loading="lazy" src="/file/'+encodeURIComponent(g)+'/'+i.thumb+'/'+i.name+'.jpg" data-n="'+i.name+'">'+
  '<div class="cap"><span>'+i.name.replace(/^.*?_(\d{8}_\d{6})_/,'$1 ')+'</span></div></div>').join('');}
$('#gal').addEventListener('click',e=>{if(e.target.tagName==='IMG'){const z=$('#zoom');z.querySelector('img').src=e.target.src;
 z.querySelector('div').textContent=e.target.dataset.n;z.dataset.n=e.target.dataset.n;z.style.display='flex'}});
$('#zrev').onclick=async e=>{e.stopPropagation();const z=$('#zoom');z.style.display='none';
 const r=await api('/api/review_saved',{out:gout(),name:z.dataset.n});if(r.error)return alert(r.error);
 openEditor(r.sid,()=>{gver=-1})};
$('#zoom').onclick=()=>{$('#zoom').style.display='none'};
$('#out').addEventListener('change',()=>{gver=-1});
$('#gout').addEventListener('change',()=>{gver=-1});
$('#rcls').addEventListener('change',async e=>{const r=await api('/api/settings',{rcls:e.target.value});if(r.error)alert(r.error)});
$('#freeze').onclick=async()=>{const r=await api('/api/freeze',{});if(r.error)return alert(r.error);
 openEditor(r.sid,()=>{if([...$('#gout').options].some(o=>o.value==='retrain_data'))$('#gout').value='retrain_data';gver=-1})};
$('#preset').addEventListener('change',async e=>{const r=await api('/api/settings',{preset:e.target.value});if(r.error)alert(r.error)});
$('#selcut').onclick=()=>document.querySelectorAll('#gal input').forEach(c=>{c.checked=items.find(i=>i.name===c.dataset.n).cut});
$('#selnone').onclick=()=>document.querySelectorAll('#gal input').forEach(c=>c.checked=false);
$('#del').onclick=async()=>{const n=[...document.querySelectorAll('#gal input:checked')].map(c=>c.dataset.n);
 if(!n.length)return alert('삭제할 사진을 선택하세요');if(!confirm(n.length+'장을 삭제할까요? (되돌릴 수 없음)'))return;
 const r=await api('/api/delete',{out:gout(),names:n});if(r.error)alert(r.error);gver=-1};
$('#shot').onclick=async()=>{const st=await api('/api/state');
 if(!st.verdict.ok&&!confirm(st.verdict.text+'\n그래도 촬영할까요?'))return;
 let lab=$('#label').value.trim();if(lab==='(검출 클래스)')lab='';
 const r=await api('/api/capture',{label:lab,out:out(),obj_h:parseFloat($('#objh').value)||null,skip_cut:$('#skipcut').checked,preset:$('#preset').value});
 if(r.error)alert(r.error);else if([...$('#gout').options].some(o=>o.value===out())){$('#gout').value=out();gver=-1}};
let RAW=null,MODE='look',SAVING=false,MOVING=false,MVTOKEN=null;
function setTab(t){document.querySelectorAll('.tab').forEach(b=>b.classList.toggle('on',b.dataset.t===t));
 $('#rawview').style.display=t==='raw'?'flex':'none';$('#legacy').style.display=t==='raw'?'none':'flex';
 $('#rv').src=t==='raw'?'/stream':'';$('#v').src=t==='raw'?'':'/stream';api('/api/ui_mode',{mode:t})}
document.querySelectorAll('.tab').forEach(b=>b.onclick=()=>setTab(b.dataset.t));
$('#rmodes').addEventListener('click',e=>{const b=e.target.closest('.mode');if(!b||b.disabled)return;MODE=b.dataset.m;
 document.querySelectorAll('.mode').forEach(x=>x.classList.toggle('on',x===b));rSummary();if(RAW)rawInit()});
function moveTarget(){/* 선택한 자세와 실제 자세가 다를 때 다음 이동 목표 (LEFT<->RIGHT 는 LOOK 먼저) */
 if(!RAW||!RAW.allow_move||RAW.move_lock||RAW.moving||MOVING)return null;const ps=RAW.pose_state;
 if(!ps||!ps.match||ps.match===MODE||!RAW.movable.includes(MODE)||!RAW.movable.includes(ps.match))return null;
 return (RAW.side.includes(ps.match)&&RAW.side.includes(MODE))?'look':MODE}
$('#rmove').onclick=async()=>{const t=moveTarget();if(!t)return;$('#rmove').disabled=true;
 let r;try{r=await api('/api/pose_plan',{target:t})}finally{$('#rmove').disabled=false}
 if(r.error){toast('이동 계획 거부',false);$('#rmsg').className='bad';$('#rmsg').textContent='이동 안 함: '+r.error;return}
 MVTOKEN=r.token;$('#mvttl').textContent='자세 이동 승인: '+r.from+' → '+r.to;
 $('#mvtxt').textContent='현재 (실측): '+JSON.stringify(r.cur)+'\n목표: '+JSON.stringify(r.target)+'\n이동 시간 '+r.ms+' ms\n'+r.lines.join('\n')+
  (r.via_look?'\n\n※ LEFT ↔ RIGHT 는 LOOK 을 거칩니다. LOOK 도착 후 다시 승인 받습니다.':'');
 $('#mvok').checked=false;$('#mvgo').disabled=true;$('#mvdlg').style.display='flex'};
$('#mvok').onchange=()=>{$('#mvgo').disabled=!$('#mvok').checked};
let BMOV=false;/* 베이스 회전: 누르면 바로 서보 1 만 회전 (승인 · 경로 검사 없음) */
$('#rbase').addEventListener('click',async e=>{const b=e.target.closest('.bb');if(!b||BMOV)return;BMOV=true;
 document.querySelectorAll('.bb').forEach(x=>x.disabled=true);const q=b.dataset.s!=null?{s1:+b.dataset.s}:{delta:+b.dataset.d};let r;
 try{r=await api('/api/base_rotate',q)}finally{BMOV=false;document.querySelectorAll('.bb').forEach(x=>x.disabled=false)}
 if(r.error)toast('베이스 회전 안 됨: '+r.error,false);else toast(r.text,true);rawInit()});
function mvClose(){$('#mvdlg').style.display='none';MVTOKEN=null}
$('#mvno').onclick=()=>{if(MVTOKEN)api('/api/pose_cancel',{token:MVTOKEN});mvClose();toast('이동 취소 (모터 명령 없음)',true)};
$('#mvgo').onclick=async()=>{if(!$('#mvok').checked||!MVTOKEN)return;const tk=MVTOKEN;$('#mvdlg').style.display='none';MVTOKEN=null;
 MOVING=true;$('#rawsave').disabled=true;$('#rmvst').textContent='이동 중 - 팔 주변에 손 넣지 마세요';$('#rmvst').style.color='#fc6';
 let r;try{r=await api('/api/pose_move',{token:tk,confirm_clear:true})}finally{MOVING=false;$('#rawsave').disabled=false}
 const m=$('#rmsg');if(r.error){m.className='bad';m.textContent='이동 실패/거부: '+r.error;toast('이동 실패',false)}
 else{m.className='ok';m.textContent=r.text;toast(r.to+' 도착 확인',true)}rawInit()};
function rvisSel(){return '<select class="rvv"><option value="">결함 보임?</option><option value="visible">보임</option><option value="partial">일부 보임</option><option value="hidden">안 보임 (영상으로 판단 불가)</option></select>'}
function rowHtml(cls,key,text,dis,def){return '<div class="orow"'+(dis?' style="opacity:.45"':'')+'><span class="nm">'+text+(dis?' <small>(실물 없음)</small>':'')+'</span>'+
 '<button class="pm" data-d="-1"'+(dis?' disabled':'')+'>−</button><input type="number" min="0" max="9" value="0" class="'+cls+'" data-'+key+'"'+(dis?' disabled':'')+'>'+
 '<button class="pm" data-d="1"'+(dis?' disabled':'')+'>+</button>'+(def?'<div class="vis ps"></div>':'')+'</div>'}
function rInst(inp){if(!inp.classList.contains('rdn'))return;const sp=inp.parentNode.querySelector('.ps'),n=Math.max(0,Math.min(9,+inp.value||0));
 const cur=[...sp.querySelectorAll('.inst')];while(cur.length>n)cur.pop().remove();
 for(let i=cur.length;i<n;i++){const e=document.createElement('span');e.className='inst';e.innerHTML='#'+(i+1)+' '+rvisSel();sp.appendChild(e)}}
function modeName(m){const x=RAW&&RAW.modes.find(o=>o.key===m);return x?x.name:m}
function rSummary(){if(!RAW)return;const i=rawInfo(),t=[];
 RAW.objects.forEach(o=>{if(i.normal_objects[o.cls])t.push(o.text+' '+i.normal_objects[o.cls])});
 RAW.defects.forEach(d=>{const v=i.defects[d[0]];if(v)t.push('<span style="color:#f9a">'+d[1]+' '+v.count+'</span>')});
 $('#rsum').innerHTML='<b>'+modeName(MODE)+'</b> · 저장될 기록(사람 입력): '+(t.length?t.join(', '):'<span class="bad">물체 없음</span>')+(i.scene_id?' · 장면 '+i.scene_id:'')}
$('#rlist').addEventListener('click',e=>{const b=e.target.closest('.pm');if(!b)return;const inp=b.parentNode.querySelector('input[type=number]');
 inp.value=Math.max(0,Math.min(9,(+inp.value||0)+(+b.dataset.d)));rInst(inp);rSummary()});
document.addEventListener('input',e=>{if(e.target.classList&&(e.target.classList.contains('ron')||e.target.classList.contains('rdn'))){rInst(e.target);rSummary()}if(e.target.id==='rscene')rSummary()});
document.addEventListener('change',e=>{if(e.target.classList&&e.target.classList.contains('rvv'))rSummary()});
async function rawInit(){const r=await api('/api/raw_state');if(r.error)return;const first=!RAW;RAW=r;
 if(first){
  $('#robjs').innerHTML=r.objects.map(o=>rowHtml('ron','c="'+o.cls,o.text,!o.available,false)).join('');
  $('#rdefs').innerHTML=r.defects.map(o=>rowHtml('rdn','d="'+o[0],o[1],false,true)).join('');rSummary()}
 const ms=r.modes.filter(o=>o.registered||o.key!=='look_wide'),sig=ms.map(o=>o.key+o.registered).join('|');
 if(!ms.some(o=>o.key===MODE&&o.registered))MODE='look';
 const MB=$('#rmodes');if(MB.dataset.v!==sig){MB.dataset.v=sig;
  MB.innerHTML=ms.map(o=>'<button class="mode" data-m="'+o.key+'"'+(o.registered?'':' disabled')+' title="'+
   (o.registered?'등록 자세 '+JSON.stringify(o.servo):o.name+' 미등록: python3 observe_poses.py set '+o.key+' s1,s2,s3,s4,s5')+'">'+o.name+'</button>').join('')}
 document.querySelectorAll('.mode').forEach(x=>x.classList.toggle('on',x.dataset.m===MODE));
 const mt=moveTarget(),MV=$('#rmove');MV.style.display=mt?'inline-block':'none';
 if(mt)MV.textContent=(mt!==MODE?'LOOK 경유: 먼저 LOOK 으로 이동':modeName(mt)+' 으로 이동')+' (승인 필요)';
 const S=$('#rmvst');if(r.move_lock){S.textContent='이동 잠김: '+r.move_lock+' (웹 재시작 전까지 이동 금지)';S.style.color='#f88'}
 else if(r.moving||MOVING){S.textContent='이동 중 - 팔 주변에 손 넣지 마세요';S.style.color='#fc6'}else S.textContent='';
 $('#rawsave').disabled=SAVING||MOVING||r.moving;
 const ps=r.pose_state,P=$('#rpose');
 if(!ps){P.textContent='읽는 중';P.className='badge'}else{P.textContent=ps.text+(ps.age!=null?' ('+ps.age+'초 전)':'');
  P.className='badge '+(ps.match===MODE||(MODE==='look'&&ps.look_base)?'ok':'bad')}
 $('#rbase').style.display=r.allow_move?'inline-flex':'none';
 {const a0=ps&&ps.angles?ps.angles[0]:null;$('#rbs1').textContent='서보1 '+(a0!=null?Math.round(a0):'-')}
 $('#rres').textContent='카메라 '+r.resolution;$('#rfps').textContent='화면 '+r.fps+' FPS';
 $('#rdry').textContent=r.dry?'--dry (모터 명령 없음)':(r.allow_move?'자세 이동 모드 (이동마다 승인)':'모터 사용 모드 (웹 자세 이동 없음)');
 $('#rdry').className='badge '+(r.dry?'ok':'bad');
 const R=$('#rroi'),ro=r.roi;R.title=ro.text;
 R.textContent=ro.state==='ok'?(ro.active?'ROI 적용 중':'ROI 설정됨 (LOOK 아님 - 미적용)'):(ro.state==='unset'?'ROI 미설정 (모든 검출이 후보)':'ROI 오류: '+ro.text);
 R.className='badge '+(ro.state==='ok'&&ro.active?'ok':'bad');
 const I=r.insp||{},ST={agreed:'#7f7',conflict:'#f88',unknown:'#fc6',not_checked:'#aaa'};$('#inspbtn').disabled=I.state==='running';
 $('#rinsp').innerHTML=(I.text?'<b>VLM 검사</b> '+I.text:'')+(I.items||[]).map(it=>{const v=it.vlm||{},f=it.features||{};
  return '<div style="border-top:1px solid #333;padding:2px 0">YOLO <b>'+it.yolo+'</b> '+it.conf+
   ' | 규칙 '+(it.rule||'-')+(f.width!=null?' (폭 '+f.width.toFixed(0)+'mm, 갈색 '+Math.round(100*f.brown)+'%)':'')+' 가로/세로 '+f.aspect+
   '<br>VLM '+(v.physical_class||'-')+' / '+(v.quality||'-')+' / '+(v.defect_kind||'-')+' '+(v.latency_s!=null?v.latency_s+'s':'')+(it.cached?' (재사용)':'')+
   ' → <b style="color:'+(ST[it.status]||'#fff')+'">'+it.status+'</b>'+(it.conflict?' ('+it.conflict+')':'')+
   ' · 파지 '+(it.grasp_profile||'미확정')+(v.reason?'<br><small>근거: '+v.reason+(v.error?' · '+v.error:'')+'</small>':'')+'</div>'}).join('');
 const c=r.counts_by_mode,cm=ms.filter(o=>o.registered||(c[o.key]&&c[o.key].images)),E={images:0,cat:{},objects:{}},C=k=>c[k]||E;
 $('#rcnt').textContent=cm.map(o=>o.name+' '+C(o.key).images).join(' · ');
 $('#rai').textContent='AI 예측 (참고, 기록에 안 들어감): '+(r.ai_pred.length?r.ai_pred.join(', '):'-');
 const tg=(t,k)=>k==='look'?' / '+t[2]:(k==='look_wide'?' / '+t[3]:''),tot={look:' / 40',look_wide:' / 70'};
 $('#rtargets').innerHTML='<b>자세별 촬영 수량 (사진 수 / 권장, 저장 제한 아님)</b><table><tr><td></td>'+cm.map(o=>'<td>'+o.name+'</td>').join('')+'</tr>'+
  r.targets.map(t=>'<tr><td>'+t[1]+'</td>'+cm.map(o=>'<td>'+(C(o.key).cat[t[0]]||0)+tg(t,o.key)+'</td>').join('')+'</tr>').join('')+
  '<tr><td><b>전체 사진</b></td>'+cm.map(o=>'<td>'+C(o.key).images+(tot[o.key]||'')+'</td>').join('')+'</tr>'+
  '<tr><td colspan="'+(cm.length+1)+'"><small>물체 수 (한 사진에 여러 개 가능)</small></td></tr>'+
  r.objects.concat(r.defects.map(d=>({cls:d[0],text:d[1]}))).map(o=>'<tr><td>'+o.text+'</td>'+cm.map(m=>'<td>'+(C(m.key).objects[o.cls]||0)+'</td>').join('')+'</tr>').join('')+
  '</table><small>LOOK 에는 모드 기록이 없는 예전 사진 '+c.legacy+'장 포함</small>'}
$('#rtgtbtn').onclick=()=>{const t=$('#rtargets');t.style.display=t.style.display==='block'?'none':'block'};
/* ---- P4 작업 영역 (ROI): 원본 프레임을 원본 해상도 canvas 에 그리고, 클릭 위치를 원본 픽셀로 환산 ---- */
let ROIS={pick:[],left_box:[],right_box:[]},RK='pick',RIMG=null;
const RCOL={pick:'#00dc00',left_box:'#00a0ff',right_box:'#c800ff'},RNM={pick:'Pick ROI',left_box:'Left ROI',right_box:'Right ROI'};
function roiOpen(){return $('#roidlg').style.display==='flex'}
function roiDraw(){const c=$('#roican'),g=c.getContext('2d');if(!RIMG)return;g.drawImage(RIMG,0,0);
 for(const k in ROIS){const P=ROIS[k];if(!P.length)continue;g.strokeStyle=RCOL[k];g.fillStyle=RCOL[k];g.lineWidth=2;g.beginPath();
  P.forEach((p,i)=>i?g.lineTo(p[0],p[1]):g.moveTo(p[0],p[1]));if(P.length>2)g.closePath();g.stroke();
  P.forEach(p=>{g.beginPath();g.arc(p[0],p[1],k===RK?5:3,0,7);g.fill()});
  g.font='15px sans-serif';g.fillText(RNM[k]+(P.length<3?' (점 '+P.length+'개, 3개 이상 필요)':''),P[0][0]+6,Math.max(16,P[0][1]-6))}
 const ps=RAW&&RAW.pose_state;
 $('#roimsg').textContent='원본 '+c.width+'x'+c.height+' · 지금 고른 영역: '+RNM[RK]+' — 화면을 눌러 꼭짓점을 둘레 순서대로 찍으세요.\n'+
  Object.keys(ROIS).map(k=>RNM[k]+': '+(ROIS[k].length?ROIS[k].length+'점':'미설정')).join(' · ')+
  '   (상자 안이 LOOK 에서 안 보이면 Left/Right 는 비워 둬도 됨)'+
  (ps&&ps.match==='look'?'':'\n※ 실제 팔이 LOOK 이 아님 → 저장 거부됩니다 ('+(ps?ps.text:'자세 읽기 없음')+')')}
function roiSnap(){const im=new Image();im.onload=()=>{RIMG=im;const c=$('#roican');c.width=im.naturalWidth;c.height=im.naturalHeight;roiDraw()};
 im.onerror=()=>{$('#roimsg').textContent='현재 프레임을 받지 못함'};im.src='/api/roi_frame?t='+Date.now()}
$('#inspbtn').onclick=async()=>{const r=await api('/api/inspect',{});if(r.error)toast('검사 안 함: '+r.error,false);else{toast('VLM 검사 시작',true);rawInit()}};
$('#roibtn').onclick=()=>{ROIS={pick:[],left_box:[],right_box:[]};const r=RAW&&RAW.roi&&RAW.roi.rois;
 if(r)for(const k in ROIS)if(r[k])ROIS[k]=r[k].map(p=>[p[0],p[1]]);$('#roidlg').style.display='flex';roiSnap()};
document.querySelectorAll('.rk').forEach(b=>b.onclick=()=>{RK=b.dataset.k;document.querySelectorAll('.rk').forEach(x=>x.classList.toggle('on',x===b));roiDraw()});
$('#roican').addEventListener('click',e=>{const c=$('#roican'),b=c.getBoundingClientRect();
 const x=(e.clientX-b.left-c.clientLeft)*c.width/c.clientWidth,y=(e.clientY-b.top-c.clientTop)*c.height/c.clientHeight;   // 표시 크기 -> 원본 픽셀
 ROIS[RK].push([Math.round(Math.min(c.width-1,Math.max(0,x))*10)/10,Math.round(Math.min(c.height-1,Math.max(0,y))*10)/10]);roiDraw()});
$('#roiundo').onclick=()=>{ROIS[RK].pop();roiDraw()};
$('#roiclr').onclick=()=>{ROIS[RK]=[];roiDraw()};
$('#roisnap').onclick=roiSnap;
$('#roiclose').onclick=()=>{$('#roidlg').style.display='none'};
$('#roisave').onclick=async()=>{const c=$('#roican');if(!RIMG)return;const rois={};for(const k in ROIS)rois[k]=ROIS[k].length?ROIS[k]:null;
 const r=await api('/api/roi_save',{size:[c.width,c.height],rois:rois});
 if(r.error){$('#roimsg').textContent='저장 안 됨: '+r.error;toast('ROI 저장 실패',false)}
 else{$('#roidlg').style.display='none';toast('ROI 저장됨',true);rawInit()}};
function rawInfo(){const o={},d={};
 document.querySelectorAll('.ron').forEach(e=>{if(+e.value)o[e.dataset.c]=+e.value});
 document.querySelectorAll('.rdn').forEach(e=>{if(+e.value)d[e.dataset.d]={count:+e.value,instances:[...e.parentNode.querySelectorAll('.rvv')].map(s=>({visibility:s.value}))}});
 return {observe_mode:MODE,scene_id:$('#rscene').value.trim(),normal_objects:o,defects:d,swap_group:$('#rswap').value.trim(),cut_any:$('#rcutany').checked,note:$('#rnote').value,force:$('#rforce').checked}}
function rReset(){document.querySelectorAll('.ron,.rdn').forEach(e=>{e.value=0;rInst(e)});$('#rcutany').checked=false;$('#rnote').value='';$('#rscene').value='';rSummary()}
function toast(t,ok){const e=$('#toast');e.textContent=t;e.className=ok?'':'bad';e.style.display='block';clearTimeout(e._t);e._t=setTimeout(()=>e.style.display='none',ok?1500:4000)}
$('#rswapnew').onclick=()=>{const t=new Date();$('#rswap').value='S'+[t.getHours(),t.getMinutes(),t.getSeconds()].map(v=>String(v).padStart(2,'0')).join('')};
$('#rscenenew').onclick=()=>{const t=new Date();$('#rscene').value='C'+[t.getMonth()+1,t.getDate(),t.getHours(),t.getMinutes(),t.getSeconds()].map(v=>String(v).padStart(2,'0')).join('');rSummary()};
async function rawSave(){if(SAVING)return;const i=rawInfo(),m=$('#rmsg');
 if(MOVING||(RAW&&RAW.moving)){m.className='bad';m.textContent='팔 이동 중 - 도착 확인 뒤 저장';toast('이동 중 저장 불가',false);return}
 if($('#mvdlg').style.display==='flex')return;
 if(!Object.keys(i.normal_objects).length&&!Object.keys(i.defects).length){m.className='bad';m.textContent='실제로 놓은 물체의 개수를 입력하세요';toast('물체 개수 없음',false);return}
 for(const k in i.defects)if(i.defects[k].instances.some(x=>!x.visibility)){m.className='bad';m.textContent='불량품마다 결함이 보이는 정도를 고르세요';toast('결함 보임 정도 필요',false);return}
 SAVING=true;$('#rawsave').disabled=true;m.className='';m.textContent='저장 중 (자세 확인 → 새 프레임)...';
 let r;try{r=await api('/api/raw_save',i)}finally{SAVING=false;$('#rawsave').disabled=false}
 if(r.error){m.className='bad';m.textContent='저장 실패: '+r.error;toast('저장 실패',false)}
 else{m.className=r.warn?'bad':'ok';m.textContent=r.name+' ('+modeName(r.observe_mode)+') '+r.summary+(r.warn?'\n주의: '+r.warn:'');toast('저장됨',true);
  const th=$('#rthumb');th.src='/file/retrain_raw/images/'+r.name+'.jpg';th.style.display='block';
  $('#rforce').checked=false;if(!$('#rkeep').checked)rReset();rawInit();gver=-1}}
$('#rawsave').onclick=rawSave;
document.addEventListener('keydown',e=>{
 if(e.key==='Escape'&&$('#mvdlg').style.display==='flex'){$('#mvno').click();return}
 if(roiOpen()){if(e.key==='Escape')$('#roidlg').style.display='none';return}      // ROI 지정 중에는 Space 저장 안 함
 if(e.key==='Escape'){$('#zoom').style.display='none';$('#rtargets').style.display='none';if($('#ed')&&$('#ed').style.display==='block')$('#ecancel').click();return}
 if(e.code!=='Space'&&e.key!==' ')return;const t=e.target.tagName;
 if(t==='INPUT'||t==='SELECT'||t==='TEXTAREA'||t==='BUTTON'||$('#rawview').style.display==='none'||($('#ed')&&$('#ed').style.display==='block'))return;
 e.preventDefault();if(e.repeat)return;rawSave()});
setTab('raw');rawInit();setInterval(rawInit,1500);
setInterval(tick,700);tick();
</script></body></html>"""


# ================================================================ 서버 상태
class App(object):
    def __init__(self, a, Hm):
        self.a, self.Hm = a, Hm
        self.lock = threading.Lock()
        self.req = None
        self.busy = False
        self.gver = 0
        self.writers = {}
        self.verdict = dict(ok=False, text="준비 중")
        self.outs_base = os.getcwd()
        self.preset = "far"
        self.poly = None
        self.classes = []                   # 검출 모델 클래스 (학습 데이터 클래스 순서와 같음)
        self.rcls = ""                      # 재학습 정답 클래스 ('' = 사용 안 함)
        self.last = (None, [])              # 최신 실시간 프레임과 검출 (현재 화면 저장용)
        self.snaps = LE.Snapshots()          # 고정한 화면 (박스 검수 편집기)
        self.freeze_done = threading.Event()
        self.freeze_sid = None
        self.freeze_err = None
        self.raw_done = threading.Event()        # 원본 저장 요청 (메인 스레드가 처리)
        self.raw_result = None
        self.raw_last = (None, 0.0)              # (직전 저장 썸네일, 시각) 같은 장면 반복 방지
        self.session = time.strftime("%Y%m%d_%H%M%S") + "_train"
        self.pose_reader = None
        self.look = None
        self.ui_mode = "raw"                      # 웹 탭: raw (원본 촬영) / legacy (5시점 · 검수 · 갤러리)
        self.fps = 0.0
        self.pose_state = None                    # 주기적으로 읽은 실제 자세 판정 (화면 표시용)
        self.last_view = 0.0
        self.pose_tol = OP.DEFAULT_TOL
        self.allow_move = False                   # --allow-pose-move 일 때만 True (--dry 와 함께 쓸 수 없음)
        self.move_ms = 3000
        self.moving = False                       # 자세 이동 중: 저장 · 추가 이동 요청 거부
        self.move_lock = None                     # 이동 실패 이유. 있으면 웹 재시작 전까지 이동 금지
        self.move_plan = None                     # 사용자에게 보여 준 이동 계획 (승인 토큰, 1 회용)
        self.move_done = threading.Event()
        self.move_result = None
        self.cam_size = None                      # 실제 카메라 프레임 (가로, 세로)
        self.roi = dict(state="unset", text="ROI 미설정", flt=None)   # P4 작업 영역 (roi_config.json)
        self.insp = dict(state="idle", items=[], text="")            # P5 VLM 검사 (버튼, 별도 스레드)
        self.insp_cache = None

    def roi_reload(self):
        """roi_config.json 읽기 + 해상도 · LOOK 확인. 손상 · 불일치면 state=error (표시만, 후보 판정 안 함)"""
        try:
            cfg = RF.load()
            if cfg is None:
                self.roi = dict(state="unset", text="ROI 미설정 - 모든 검출이 작업 후보 (기존 동작)", flt=None)
            else:
                RF.check_context(cfg, self.cam_size, OP.read_first_look())
                f = RF.Filter(cfg)
                self.roi = dict(state="ok", text=f.summary(), flt=f)
        except RF.RoiError as e:
            self.roi = dict(state="error", text="ROI 오류: %s" % e, flt=None)
        print("[ROI] " + self.roi["text"])

    def roi_active(self):
        """화면 표시 · 후보 판정에 쓸 필터 (ROI 정상 + 실제 팔이 LOOK 일 때만)"""
        ps = self.pose_state
        if self.roi["flt"] is not None and ps and ps.get("match") == "look":
            return self.roi["flt"]
        return None

    def rcount(self):
        d = os.path.join(RETRAIN_OUT, "images")
        return len([f for f in os.listdir(d) if f.endswith(".jpg")]) if os.path.isdir(d) else 0

    def rreviewed(self):
        """검수 편집기로 저장한 장 수 (meta 에 reviewed=true)"""
        d = os.path.join(RETRAIN_OUT, "meta")
        n = 0
        for f in (os.listdir(d) if os.path.isdir(d) else []):
            if f.endswith(".json"):
                try:
                    with open(os.path.join(d, f), encoding="utf-8") as fh:
                        n += bool(json.load(fh).get("reviewed"))
                except Exception:
                    pass
        return n

    def writer(self, out):
        if not NAME_RE.match(out):
            raise ValueError("폴더 이름은 영문 · 숫자 · _ · - 만: %r" % out)
        if out not in self.writers:
            self.writers[out] = Writer(out)
        return self.writers[out]

    def outs(self):
        r = [d for d in sorted(os.listdir(self.outs_base))
             if os.path.isdir(os.path.join(d, "images")) and NAME_RE.match(d)]
        return r

    # -------------------------------------------------------- HTTP
    def route(self, method, path, body):
        from urllib.parse import urlparse, parse_qs, unquote
        u = urlparse(path)
        p, q = u.path, parse_qs(u.query)
        js = lambda o, code=200: (code, "application/json; charset=utf-8", json.dumps(o, ensure_ascii=False).encode("utf-8"))
        if method == "GET" and p == "/api/state":
            with web.cond:
                stats, log = dict(web.stats), list(web.lines)
            return js(dict(stats=stats, log=log, busy=self.busy, gver=self.gver, verdict=self.verdict, outs=self.outs(),
                           preset=self.preset, presets=[(k, v["text"]) for k, v in PRESETS.items()],
                           classes=self.classes, rcls=self.rcls, rcount=self.rcount(), rreviewed=self.rreviewed()))
        if method == "POST" and p == "/api/settings" and "rcls" in body.decode("utf-8"):
            d = json.loads(body.decode("utf-8") or "{}")
            c = d.get("rcls") or ""
            if c and c != BACKGROUND and c not in self.classes:
                return js(dict(error="알 수 없는 클래스: %r" % c), 400)
            self.rcls = c
            print("[재학습] 정답 클래스: %s" % ({"": "사용 안 함", BACKGROUND: "배경 (라벨 없음)"}.get(c, c)))
            return js(dict(ok=True))
        if method == "POST" and p == "/api/ui_mode":
            d = json.loads(body.decode("utf-8") or "{}")
            self.ui_mode = "legacy" if d.get("mode") == "legacy" else "raw"
            return js(dict(ok=True))
        if method == "GET" and p == "/api/raw_state":
            self.last_view = time.time()
            c, total = raw_counts()
            poses = OP.load_poses()
            ps = dict(self.pose_state) if self.pose_state else None
            if ps:
                ps["age"] = int(time.time() - ps.pop("t", time.time()))
            img, dets = self.last
            return js(dict(poses={m: dict(servo=v["servo"], reachable=v.get("command_reachable", True)) for m, v in poses.items()},
                           modes=[dict(key=k, name=OP.MODES[k], registered=k in poses, servo=poses[k]["servo"] if k in poses else None)
                                  for k in OP.ORDER],
                           movable=list(MOVABLE), side=list(OP.SIDE), allow_move=self.allow_move, moving=self.moving,
                           move_lock=self.move_lock,
                           pose_state=ps, counts_by_mode=raw_counts_by_mode(), targets=RAW_TARGETS, dry=bool(self.a.dry),
                           resolution="%dx%d" % (img.shape[1], img.shape[0]) if img is not None else "-", fps=round(self.fps, 1),
                           ai_pred=roi_tags(self, dets),
                           insp=self.insp,
                           roi=dict(state=self.roi["state"], text=self.roi["text"], active=self.roi_active() is not None,
                                    size=list(self.cam_size) if self.cam_size else None,
                                    rois=({k: (None if P is None else P.tolist()) for k, P in self.roi["flt"].rois.items()}
                                          if self.roi["flt"] is not None else None)),
                           objects=[dict(cls=k, text=t + (" (%s)" % CUBE_COLORS[self.a.cube_color] if k == "cube" and self.a.cube_color else ""),
                                         available=(k != "cube" or self.a.have_normal_cube))
                                                               for k, t in TW.NORMAL_OBJECTS],
                           defects=TW.DEFECTS, positions=TW.POSITIONS, counts=c, total=total, dir=os.path.abspath(RAW_OUT)))
        if method == "POST" and p == "/api/inspect":             # P5: 지금 화면의 ROI 후보를 VLM 으로 검사 (별도 스레드)
            with self.lock:
                if self.insp["state"] == "running":
                    return js(dict(error="검사 중"), 409)
                img, dets = self.last
                if img is None:
                    return js(dict(error="카메라 프레임 없음"), 503)
                self.insp = dict(state="running", items=[], text="검사 중...", t=time.time())
            threading.Thread(target=inspect_job, args=(self, img.copy(), list(dets)), daemon=True).start()
            return js(dict(ok=True))
        if method == "GET" and p == "/api/roi_frame":            # ROI 지정용 현재 원본 프레임 (원본 해상도 그대로)
            img, _ = self.last
            if img is None:
                return js(dict(error="카메라 프레임 없음"), 503)
            return (200, "image/jpeg", TW.jpeg(img))
        if method == "POST" and p == "/api/roi_save":
            d = json.loads(body.decode("utf-8") or "{}")
            return js(*self.roi_save(d))
        if method == "POST" and p in ("/api/pose_plan", "/api/pose_move", "/api/pose_cancel"):
            d = json.loads(body.decode("utf-8") or "{}")
            if p == "/api/pose_cancel":
                with self.lock:
                    if self.move_plan and self.move_plan["token"] == d.get("token"):
                        self.move_plan = None
                        pose_log("[웹] 사용자 취소 (모터 명령 없음)")
                return js(dict(ok=True))
            if not self.allow_move:
                return js(dict(error="이 실행에서는 자세 이동 금지 (%s). 실제 이동은 --allow-pose-move 로 실행했을 때만" %
                                     ("--dry" if self.a.dry else "--allow-pose-move 없음")), 403)
            if self.move_lock:
                return js(dict(error="이동 잠김: %s (웹을 다시 시작하기 전까지 이동 금지)" % self.move_lock), 409)
            if p == "/api/pose_move" and d.get("confirm_clear") is not True:
                return js(dict(error="작업대 비움 · 이동 승인 확인이 없음"), 400)
            with self.lock:
                if self.busy or self.req is not None or self.moving:
                    return js(dict(error="촬영 · 저장 · 이동 중"), 409)
                if p == "/api/pose_plan":
                    if d.get("target") not in MOVABLE:
                        return js(dict(error="이동할 수 없는 목표: %r" % d.get("target")), 400)
                    self.req = dict(type="pose_plan", target=d["target"])
                else:
                    pl = self.move_plan
                    if not pl or pl["token"] != d.get("token"):
                        return js(dict(error="승인한 이동 계획이 없음 (다시 [이동] 을 누를 것)"), 409)
                    if time.time() - pl["t"] > MOVE_PLAN_TTL:
                        self.move_plan = None
                        return js(dict(error="이동 계획이 %d 초 지나 만료됨 (다시 [이동])" % MOVE_PLAN_TTL), 409)
                    self.move_plan = None                     # 1 회용
                    self.req = dict(type="pose_move", plan=pl)
                    self.moving = True
                self.move_done.clear()
                self.busy = True
            if not self.move_done.wait(5.0 if p == "/api/pose_plan" else 30.0):
                return js(dict(error="시간 초과 (터미널 로그 확인)"), 504)
            r = self.move_result
            return js(r, 400 if r.get("error") else 200)
        if method == "POST" and p == "/api/base_rotate":
            d = json.loads(body.decode("utf-8") or "{}")
            if not self.allow_move:
                return js(dict(error="베이스 회전은 --allow-pose-move 실행에서만"), 403)
            try:
                q = dict(s1=float(d["s1"])) if d.get("s1") is not None else dict(delta=float(d.get("delta") or 0))
            except (TypeError, ValueError):
                return js(dict(error="각도 값이 잘못됨"), 400)
            with self.lock:
                if self.busy or self.req is not None or self.moving:
                    return js(dict(error="촬영 · 저장 · 이동 중"), 409)
                self.req = dict(type="base_rotate", **q)
                self.moving = True
                self.move_done.clear()
                self.busy = True
            if not self.move_done.wait(15.0):
                return js(dict(error="시간 초과 (터미널 로그 확인)"), 504)
            r = self.move_result
            return js(r, 400 if r.get("error") else 200)
        if method == "POST" and p == "/api/raw_save":
            try:
                d = json.loads(body.decode("utf-8") or "{}")
                info = clean_raw_info(d, self.a.have_normal_cube)
            except (ValueError, TypeError) as e:
                return js(dict(error=str(e)), 400)
            with self.lock:
                if self.moving:
                    return js(dict(error="팔 이동 중 - 도착 확인 뒤 저장"), 409)
                if self.busy or self.req is not None:
                    return js(dict(error="촬영 · 저장 중"), 409)
                self.raw_done.clear()
                self.req = dict(type="raw", info=info, force=bool(d.get("force")))
                self.busy = True                         # 저장이 끝날 때까지 다른 요청 · 자세 주기 읽기 멈춤
            if not self.raw_done.wait(10.0):
                return js(dict(error="시간 초과"), 504)
            r = self.raw_result
            return js(r, 400 if r.get("error") else 200)
        if method == "POST" and p == "/api/freeze":
            with self.lock:
                if self.busy or self.req is not None:
                    return js(dict(error="촬영 중"), 409)
                self.freeze_done.clear()
                self.req = dict(type="freeze")
            if not self.freeze_done.wait(5.0):
                return js(dict(error="화면 고정 시간 초과"), 504)
            if self.freeze_err:
                return js(dict(error=self.freeze_err), 500)
            return js(dict(ok=True, sid=self.freeze_sid))
        if method == "POST" and p == "/api/review_saved":
            return js(*self.review_saved(json.loads(body.decode("utf-8") or "{}")))
        if p.startswith("/edit/"):
            return LE.handle(method, p, body, self.snaps, self.classes, RETRAIN_OUT,
                             lambda boxes: "rv_" + ("-".join(sorted({AC._safe(b["cls"]) for b in boxes}))[:60] or "background"),
                             lambda s: dict(purpose="train", source="capture_web.retrain", **s["extra"]),
                             CAND_CONF, self.rcls if self.rcls in self.classes else None)
        if method == "POST" and p == "/api/snap":
            if not self.rcls:
                return js(dict(error="정답 클래스를 먼저 고르세요"), 400)
            with self.lock:
                if self.busy or self.req is not None:
                    return js(dict(error="촬영 중"), 409)
                self.req = dict(type="snap", cls=self.rcls)
            return js(dict(ok=True))
        if method == "POST" and p == "/api/settings":
            d = json.loads(body.decode("utf-8") or "{}")
            if d.get("preset") not in PRESETS:
                return js(dict(error="알 수 없는 설정: %r" % d.get("preset")), 400)
            self.set_preset(d["preset"])
            print("[설정] 촬영 거리: %s, 권장 구역 x %.0f~%.0f mm" % (PRESETS[self.preset]["text"], ZONE[0], ZONE[1]))
            return js(dict(ok=True))
        if method == "GET" and p == "/api/list":
            w = self.writer(q.get("out", [self.a.out])[0])
            return js(dict(items=w.listing()))
        if method == "GET" and p.startswith("/file/"):
            parts = [unquote(x) for x in p.split("/")[2:]]
            if len(parts) != 3 or parts[1] not in SUBS or not NAME_RE.match(parts[0]) \
                    or not NAME_RE.match(os.path.splitext(parts[2])[0]):
                return (404, "text/plain", b"not found")
            f = os.path.join(parts[0], parts[1], parts[2])
            if not os.path.isfile(f):
                return (404, "text/plain", b"not found")
            with open(f, "rb") as fh:
                data = fh.read()
            ct = {".jpg": "image/jpeg", ".png": "image/png", ".json": "application/json"}.get(
                os.path.splitext(f)[1], "text/plain; charset=utf-8")
            return (200, ct, data)
        if method == "GET" and p.startswith("/zip/"):
            out = unquote(p[5:])
            if not NAME_RE.match(out) or not os.path.isdir(out):
                return (404, "text/plain", b"not found")
            bio = io.BytesIO()
            with zipfile.ZipFile(bio, "w", zipfile.ZIP_STORED) as z:
                for root, _, files in os.walk(out):
                    for fn in files:
                        z.write(os.path.join(root, fn))
            return (200, "application/zip", bio.getvalue())
        if method == "POST" and p == "/api/capture":
            d = json.loads(body.decode("utf-8") or "{}")
            self.writer(d.get("out") or self.a.out)          # 이름 검사
            if self.allow_move:
                return js(dict(error="--allow-pose-move 실행에서는 5시점 자동 촬영 금지 (자세 이동은 승인 절차로만)"), 403)
            with self.lock:
                if self.busy or self.req is not None:
                    return js(dict(error="이미 촬영 중"), 409)
                self.req = d
            return js(dict(ok=True))
        if method == "POST" and p == "/api/delete":
            d = json.loads(body.decode("utf-8") or "{}")
            if self.busy:
                return js(dict(error="촬영 중에는 삭제할 수 없음"), 409)
            w = self.writer(d.get("out") or self.a.out)
            n = w.delete(d.get("names") or [])
            print("[삭제] %s: %d 장 (%d 파일)" % (w.root, len(d.get("names") or []), n))
            self.gver += 1
            return js(dict(ok=True, files=n))
        return None

    def roi_save(self, d):
        """ROI 저장: 실제 팔이 LOOK 이고 (원시 펄스 판정, 6 초 이내) 화면 해상도가 지금 카메라와 같을 때만. 반환 (dict, code)"""
        if self.moving:
            return dict(error="팔 이동 중"), 409
        ps = self.pose_state
        if not ps or ps.get("match") != "look" or time.time() - ps.get("t", 0) > 6.0:
            return dict(error="실제 팔이 LOOK 이 아님 (또는 자세 읽기 없음): %s - ROI 는 LOOK 영상에서만 저장" %
                              (ps["text"] if ps else "읽기 없음")), 409
        try:
            size = (int(d["size"][0]), int(d["size"][1]))
        except (KeyError, TypeError, ValueError, IndexError):
            return dict(error="size 없음"), 400
        if self.cam_size is None or size != tuple(self.cam_size):
            return dict(error="화면 해상도 %s 가 지금 카메라 %s 와 다름 - [ROI 화면 다시 찍기]" % (size, self.cam_size)), 409
        rois = d.get("rois") or {}
        if set(rois) - set(RF.KEYS):
            return dict(error="알 수 없는 ROI: %s" % sorted(set(rois) - set(RF.KEYS))), 400
        try:
            RF.save({k: rois.get(k) for k in RF.KEYS}, size, OP.read_first_look(), servo_actual=ps.get("angles"),
                    note=str(d.get("note") or "")[:200])
        except RF.RoiError as e:
            return dict(error=str(e)), 400
        self.roi_reload()
        print("[ROI 저장] %s -> %s" % (RF.ROI_FILE, self.roi["text"]))
        return dict(ok=True, text=self.roi["text"], state=self.roi["state"]), 200

    def review_saved(self, d):
        """저장된 사진(자동 촬영 / 예전 재학습)을 기존 라벨로 미리 채워 편집기에 연다.
        저장은 retrain_data 에 '새 사본' (원본 폴더 · 원본 라벨은 그대로). 예전 retrain_data 사진이면 원본 meta 에
        superseded_by 를 남겨 학습 때 중복으로 들어가지 않게 한다. 반환 (dict, code)"""
        out, name = d.get("out") or "", d.get("name") or ""
        if not (NAME_RE.match(out) and NAME_RE.match(name)):
            return dict(error="잘못된 이름"), 400
        ip = os.path.join(out, "images", name + ".jpg")
        img = cv2.imread(ip) if os.path.isfile(ip) and os.path.getsize(ip) > 0 else None
        if img is None:
            return dict(error="사진을 읽을 수 없음: %s" % ip), 404
        try:
            with io.open(os.path.join(out, "classes.txt"), encoding="utf-8") as f:
                src_names = [l.strip() for l in f if l.strip()]
        except IOError:
            src_names = list(self.classes)
        H, W = img.shape[:2]
        pre = LE.read_yolo_labels(os.path.join(out, "labels", name + ".txt"), src_names, self.classes, W, H)
        src = dict(source_folder=out, source_image=name + ".jpg", source_classes=src_names, source_labels=pre)
        mp = os.path.join(out, "meta", name + ".json")             # 원본 촬영 장면 기록 (retrain_raw) 을 검수본에 이어 붙임
        if out == RAW_OUT and os.path.exists(mp):
            try:
                with io.open(mp, encoding="utf-8") as f:
                    src["source_meta"] = {k: v for k, v in json.load(f).items() if k not in ("model_predictions",)}
            except (IOError, ValueError):
                pass
        sid = self.snaps.put(img, pre, dict(src, dest=os.path.abspath(RETRAIN_OUT)),
                             saver=lambda s, boxes, extra: self.save_review_copy(s, boxes, extra, out, name),
                             prefill=True, mode="저장된 사진 검수 (%s/%s, 기존 라벨 %d개)" % (out, name, len(pre)))
        print("[검수] %s/%s 열기: 기존 라벨 %d 개 (classes.txt %s)" % (out, name, len(pre), src_names))
        return dict(ok=True, sid=sid), 200

    def save_review_copy(self, s, boxes, extra, out, name):
        extra = dict(extra, purpose="train", **{k: v for k, v in s["extra"].items() if k != "dest"})
        new, n = LE.save_reviewed(RETRAIN_OUT, "rv_" + ("-".join(sorted({AC._safe(b["cls"]) for b in boxes}))[:60] or "background"),
                                  s["img"], boxes, list(self.classes), s["dets"], extra)
        if os.path.abspath(out) == os.path.abspath(RETRAIN_OUT):       # 예전 재학습 사진 -> 대체됨 표시 (meta 만)
            mp = os.path.join(RETRAIN_OUT, "meta", name + ".json")
            m = {}
            if os.path.exists(mp):
                with io.open(mp, encoding="utf-8") as f:
                    m = json.load(f)
            m.update(superseded_by=new, reviewed=False)
            os.makedirs(os.path.dirname(mp), exist_ok=True)
            with io.open(mp + ".tmp", "w", encoding="utf-8") as f:
                f.write(json.dumps(m, ensure_ascii=False))
            os.replace(mp + ".tmp", mp)
        self.gver += 1
        return new, n

    def set_preset(self, name):
        global ZONE
        self.preset = name
        ZONE = PRESETS[name]["zone"]
        self.poly = zone_poly(self.Hm)

    def take(self):
        with self.lock:
            r, self.req = self.req, None
            if r is not None:
                self.busy = True
            return r


# ================================================================ 실시간 화면
def zone_poly(Hm):
    if Hm is None:
        return None
    Hi = np.linalg.inv(Hm)
    x0, x1, y0, y1 = ZONE
    pts = []
    for x, y in ((x0, y0), (x0, y1), (x1, y1), (x1, y0)):
        u = Hi.dot([x, y, 1.0])
        pts.append((u[0] / u[2], u[1] / u[2]))
    return np.array(pts, np.int32).reshape(-1, 1, 2)


def live_frame(app, cap, det, mover):
    poly = app.poly
    a = app.a
    img = Vi.fresh_frame(cap, 0)
    if img is None:
        return None, None
    H, W = img.shape[:2]
    dets = Vi.filter_dets(det.detect(img), a.cls)
    tgt = max(dets, key=lambda d: d.conf) if dets else None
    vis = Vi.draw(img, dets, tgt)
    app.last = (img, dets)
    if getattr(app, "ui_mode", "legacy") == "raw" and not app.rcls:
        vis = Vi.draw(img, dets)
        cv2.putText(vis, "AI prediction (reference only)", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1, cv2.LINE_AA)
        if app.cam_size != (W, H):                    # 실제 프레임 해상도 기준으로 ROI 다시 확인
            app.cam_size = (W, H)
            app.roi_reload()
        flt = app.roi_active()
        if flt is not None:
            RF.draw(vis, flt, dets)
        else:
            msg = {"unset": "ROI: not set (all detections are candidates)", "error": "ROI ERROR - see web panel"}.get(
                app.roi["state"], "ROI hidden: arm not at LOOK")
            cv2.putText(vis, msg, (8, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255) if app.roi["state"] == "error" else (0, 200, 255),
                        1, cv2.LINE_AA)
        return vis, [("상태", "원본 촬영"), ("AI 예측", ", ".join("%s %.2f" % (d.name, d.conf) for d in dets) or "-")]
    if app.rcls:                                  # 재학습 모드: 저장될 라벨을 노란색으로 미리 보여 줌
        vis = img.copy()
        draw_relabel(vis, dets, app.rcls)
        return vis, [("상태", "재학습 데이터 모드 - [현재 화면 고정 → 박스 검수]"),
                     ("새 박스 기본 클래스", app.rcls if app.rcls != BACKGROUND else "-"),
                     ("모델 판정", ", ".join("%s %.2f" % (d.name, d.conf) for d in dets) or "-")]
    if poly is not None:
        cv2.polylines(vis, [poly], True, (0, 220, 0), 2, cv2.LINE_AA)
        p = poly.reshape(-1, 2)
        cv2.putText(vis, "place here", (int(p[:, 0].min()), int(p[:, 1].max()) + 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 0), 2, cv2.LINE_AA)
    st = [("상태", "대기 (LOOK)"), ("저장 위치", os.path.abspath(a.out)), ("촬영 거리", PRESETS[app.preset]["text"])]
    if tgt is None:
        verdict = dict(ok=False, text="물체가 안 보임 - 초록 사각형 안에 놓으세요 (나무 책상 위)")
    else:
        cut = is_cut(tgt.box, W, H)
        obj_h = AC.OBJ_H.get(tgt.name, 40.0)
        C, _ = AC.locate(tgt, obj_h, app.Hm, AC.look_pose(mover.look))
        where = "-"
        inside = False
        if C is not None:
            inside = ZONE[0] <= C[0] <= ZONE[1] and ZONE[2] <= C[1] <= ZONE[3]
            where = "(%.0f, %.0f) mm  %s" % (C[0], C[1], "권장 구역 안" if inside else "권장 구역 밖")
        st += [("검출", "%s  %.2f" % (tgt.name, tgt.conf)), ("위치", where)]
        x1, y1, x2, y2 = [int(v) for v in tgt.box]
        if cut:
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 255), 3)
            verdict = dict(ok=False, text="물체가 화면 끝에 잘림 - 로봇 쪽 / 가운데로 옮기세요")
        elif not inside and C is not None:
            dx = "로봇 쪽으로" if C[0] > ZONE[1] else ("로봇에서 멀리" if C[0] < ZONE[0] else "")
            dy = "오른쪽으로" if C[1] > ZONE[3] else ("왼쪽으로" if C[1] < ZONE[2] else "")
            verdict = dict(ok=False, text="권장 구역 밖 - %s 옮기면 5장 모두 잘 나옵니다" % " ".join(t for t in (dx, dy) if t))
        else:
            verdict = dict(ok=True, text="촬영 가능")
    app.verdict = verdict
    color = (0, 200, 0) if verdict["ok"] else (0, 0, 255)
    cv2.putText(vis, "READY" if verdict["ok"] else "MOVE OBJECT", (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA)
    return vis, st


def draw_relabel(vis, dets, cls):
    """재학습 모드 실시간 화면: 박스는 모델이 낸 원래 클래스 그대로 (저장 라벨은 편집기에서 정함)"""
    if cls != BACKGROUND:
        for d in dets:
            x1, y1, x2, y2 = [int(v) for v in d.box]
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 255), 2)
            cv2.putText(vis, "%s %.2f" % (d.name, d.conf), (x1, max(14, y1 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
        return
    if cls == BACKGROUND:
        cv2.putText(vis, "BACKGROUND (no labels)", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)
        for d in dets:                            # 배경인데 검출이 있으면 = 지금 고치려는 오검출
            x1, y1, x2, y2 = [int(v) for v in d.box]
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 255), 1)
        return
    for d in dets:
        x1, y1, x2, y2 = [int(v) for v in d.box]
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 255), 2)
        cv2.putText(vis, "%s (was %s)" % (cls, d.name), (x1, max(14, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)


def raw_counts():
    """물체(정상 클래스 / 불량 세부 종류) 별로 그 물체가 들어간 사진 수 (사람이 넣은 기록 기준)"""
    c, total = {}, 0
    d = os.path.join(RAW_OUT, "meta")
    for f in (os.listdir(d) if os.path.isdir(d) else []):
        if not f.endswith(".json"):
            continue
        try:
            with io.open(os.path.join(d, f), encoding="utf-8") as fh:
                m = json.load(fh)
        except (IOError, ValueError):
            continue
        for k in list((m.get("normal_objects") or {})) + list((m.get("defects") or {})):
            c[k] = c.get(k, 0) + 1
        total += 1
    return c, total


def raw_categories(m):
    """meta -> 권장 목표 항목 (사진 단위)"""
    n = m.get("normal_objects") or {}
    d = m.get("defects") or {}
    types = set(d)
    for v in d.values():
        for x in v.get("instances") or []:
            types.update(x.get("defect_types") or [])
            types.update(e.get("type") for e in x.get("extra_defects") or [])
    has_vita = "Vita 500" in n or bool(types & set(VITA_DEFECTS))
    other = any(k != "Vita 500" for k in n) or any(k not in VITA_DEFECTS for k in d)
    cats = set()
    if "Vita 500" in n:
        cats.add("vita_normal")
    for t in VITA_DEFECTS:
        if t in types:
            cats.add(t)
    if n and d:
        cats.add("normal_defect_mix")
    if has_vita and other:
        cats.add("vita_with_other")
    return cats


def raw_counts_by_mode():
    """{look|look_wide: {images, cat{항목: 사진 수}, objects{클래스/결함: 물체 수}}, legacy: 모드 기록 없는 예전 사진 수}"""
    out = {m: dict(images=0, cat={}, objects={}) for m in OP.ORDER}
    legacy = 0
    d = os.path.join(RAW_OUT, "meta")
    for f in (os.listdir(d) if os.path.isdir(d) else []):
        if not f.endswith(".json"):
            continue
        try:
            with io.open(os.path.join(d, f), encoding="utf-8") as fh:
                m = json.load(fh)
        except (IOError, ValueError):
            continue
        mode = m.get("observe_mode")
        if mode is None:
            legacy += 1
            mode = "look"
        o = out.setdefault(mode, dict(images=0, cat={}, objects={}))
        o["images"] += 1
        for c in raw_categories(m):
            o["cat"][c] = o["cat"].get(c, 0) + 1
        for k, v in (m.get("normal_objects") or {}).items():
            o["objects"][k] = o["objects"].get(k, 0) + int(v)
        for k, v in (m.get("defects") or {}).items():
            o["objects"][k] = o["objects"].get(k, 0) + int(v.get("count", 0))
    out["legacy"] = legacy
    return out


def raw_summary(info):
    t = ["%s %d" % (dict(TW.NORMAL_OBJECTS).get(k, k), n) for k, n in info["normal_objects"].items()]
    t += ["%s %d" % (dict(TW.DEFECTS).get(k, k), v["count"]) for k, v in info["defects"].items()]
    return ", ".join(t)


def clean_raw_info(d, have_normal_cube=False):
    """원본 촬영 기록 검사. 필수: 물체 개수 (정상/불량), 불량은 물체마다 결함 보임 정도.
    선택: 교체 묶음, 잘린 물체 있음, 메모. 촬영 조건 · AI 검출 결과로 물체 기록을 바꾸지 않는다"""
    allowed = {k for k, _ in TW.NORMAL_OBJECTS if k != "cube" or have_normal_cube}
    objs = {}
    for k, n in (d.get("normal_objects") or {}).items():
        n = int(n)
        if n <= 0:
            continue
        if k not in allowed:
            raise ValueError("지금 기록할 수 없는 물체: %s" % k)
        objs[k] = n
    defs = {}
    for k, v in (d.get("defects") or {}).items():
        n = int(v.get("count", 0))
        if k not in dict(TW.DEFECTS) or n <= 0:
            continue
        xs = list(v.get("instances") or [])
        if len(xs) != n:
            raise ValueError("%s: 결함 보임 정보 개수(%d) 가 개수(%d) 와 다름" % (k, len(xs), n))
        for x in xs:
            if x.get("visibility") not in ("visible", "partial", "hidden"):
                raise ValueError("결함 보임 값이 잘못됨: %r" % x.get("visibility"))
        defs[k] = dict(count=n, physical_class=LE.DEFECT_TYPES.get(k),
                       instances=[dict(visibility=x["visibility"]) for x in xs])
    if not (objs or defs):
        raise ValueError("실제로 놓은 물체의 개수를 입력하세요")
    swap = str(d.get("swap_group") or "")[:20]
    if swap and not NAME_RE.match(swap):
        raise ValueError("교체 묶음 이름은 영문 · 숫자 · _ · - 만")
    mode = d.get("observe_mode", "look")
    if mode not in OP.MODES:
        raise ValueError("알 수 없는 촬영 모드: %r" % mode)
    scene = str(d.get("scene_id") or "")[:30]
    if scene and not NAME_RE.match(scene):
        raise ValueError("장면 ID 는 영문 · 숫자 · _ · - 만")
    for v in defs.values():                                   # 결함이 영상에 안 보이면 '영상만으로 판단 불가' 기록
        for x in v["instances"]:
            x["visual_evidence"] = x["visibility"] != "hidden"
    hidden = sum(1 for v in defs.values() for x in v["instances"] if x["visibility"] == "hidden")
    return dict(observe_mode=mode, observe_pose=OP.MODES[mode], scene_id=scene or None,
                split_group=scene or None, defects_hidden=hidden,
                defects_hidden_note=("결함이 영상에 보이지 않는 불량품 %d 개: 물리적으로는 불량이지만 영상만으로 판단 불가" % hidden) if hidden else None,
                normal_objects=objs, defects=defs, cut_any=bool(d.get("cut_any")), swap_group=swap or None,
                note=str(d.get("note") or "")[:300], normal_cube_available=bool(have_normal_cube),
                record_source="user_input", record_note="물체 기록은 사람이 입력한 값 (촬영 조건 · AI 검출로 바꾸지 않음)")


def save_raw(app, img, dets, info, force, pose_c=None):
    """재학습 원본 저장: images (원본) + preview (모델 예측 그림, '라벨 아님' 표시) + meta. 라벨 파일은 만들지 않음
    pose_c: observe_poses.check_for_save 를 통과한 판정 (없으면 여기서 읽어 검사)"""
    root = LE.assert_train_dest(RAW_OUT)
    if pose_c is None:
        poses = OP.load_poses()
        ok, why, pose_c = OP.check_for_save(info["observe_mode"], app.pose_reader.read() if app.pose_reader else None,
                                            poses, getattr(app, "pose_tol", OP.DEFAULT_TOL))
        if not ok:
            return dict(error=why)
    pose = dict(ok=True, text=pose_c["text"], servo=pose_c["angles"], max_err_deg=pose_c["errs"].get(info["observe_mode"]),
                errs_by_pose=pose_c["errs"], method="원시 펄스 (observe_poses)")
    th = TW.thumb(img)
    last, t_last = app.raw_last
    if time.time() - t_last < 1.0:
        return dict(error="너무 빠름 (1 초 간격)")
    if last is not None and not force:
        dd = float(np.mean(np.abs(th - last)))
        if dd < 2.0:
            return dict(error="직전 저장과 거의 같은 장면 (차이 %.1f). 물체를 옮기거나 '같아도 저장' 체크" % dd)
    for sub in ("images", "preview", "meta"):
        os.makedirs(os.path.join(root, sub), exist_ok=True)
    H, W = img.shape[:2]
    name = LE.unique_name(root, "raw")                       # 이름에 물체 종류를 넣지 않음 (기록은 meta)
    LE._excl_write(os.path.join(root, "images", name + ".jpg"), TW.jpeg(img))
    vis = Vi.draw(img, dets)
    cv2.putText(vis, "MODEL PREDICTION - NOT A LABEL", (8, H - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
    LE._excl_write(os.path.join(root, "preview", name + ".jpg"), TW.jpeg(vis, 80))
    meta = dict(name=name, image=name + ".jpg", purpose="train", label_status="unlabeled", synthetic=False,
                session=app.session, captured_at=time.strftime("%Y-%m-%dT%H:%M:%S"), width=W, height=H,
                camera=dict(requested="640x480", actual="%dx%d" % (W, H)), pose=pose, look=app.look,
                servo_actual=pose["servo"], observe_pose_target=OP.load_poses()[info["observe_mode"]]["servo"],
                model=dict(engine=getattr(app.a, "engine", None) or Vi.YOLO_ENGINE, yaml=getattr(app.a, "yaml", None) or Vi.YOLO_YAML,
                           conf=app.a.conf, classes=list(app.classes)),
                model_predictions=LE.dets_to_json(dets),
                model_predictions_note="모델 예측 (정답 아님). 정답 라벨은 사람이 따로 (갤러리 [검수] 또는 CVAT)")
    meta.update(info)
    if "cube" in info["normal_objects"]:                      # 정상 원목 큐브 색 (실행 옵션 --cube-color, 사람이 지정)
        meta["cube_color"] = getattr(app.a, "cube_color", None)
    LE._excl_write(os.path.join(root, "meta", name + ".json"), json.dumps(meta, ensure_ascii=False, indent=1).encode("utf-8"))
    app.raw_last = (th, time.time())
    warn = info.get("defects_hidden_note")
    return dict(ok=True, name=name, warn=warn, summary=raw_summary(info), observe_mode=info["observe_mode"])


def pose_poller(app, interval=2.0):
    """화면을 보고 있을 때만 2 초마다 실제 자세 판정 (원시 펄스 읽기만). 저장 · 촬영 중이거나 다른 팔 제어 프로그램이
    실행 중이면 쉰다 (I2C 버스 공유)"""
    while True:
        time.sleep(interval)
        try:
            if time.time() - app.last_view > 5.0 or app.busy or app.req is not None:
                continue
            other = TW.motor_process_running()
            if other:
                app.pose_state = dict(match=None, text="팔 제어 프로그램 실행 중 - 읽기 쉼", t=time.time())
                continue
            set_pose_state(app, app.pose_reader.read())
        except Exception as e:
            app.pose_state = dict(match=None, text="자세 읽기 오류: %s" % e, t=time.time())


INSPECT_MAX = 4          # 버튼 한 번에 검사할 최대 물체 수 (응답 시간 제한)


def inspect_job(app, img, dets):
    """P5 검사 (웹 버튼, 별도 스레드 - 실시간 검출은 계속). ROI 후보만 (ROI 미적용이면 모든 검출), 사용자가 직접 누른
    검사이므로 정상 클래스도 검사. 규칙(OpenCV) 특징은 팔이 LOOK 이고 H.npy 가 있을 때만 (폭 mm 는 LOOK 기준)"""
    import inspector as IN
    items, t0 = [], time.time()
    try:
        import homography_move as HM
        if not getattr(app, "_hm_rules", False):
            HM.load_params(HM.PARAMS_FILE)                     # _defect_rules 반영 (읽기만)
            app._hm_rules = True
        flt = app.roi_active()
        ps = app.pose_state or {}
        look = ps.get("match") == "look"                       # 자세 읽기 실패 · LOOK 아님 -> 폭(mm) 기반 규칙 판정 생략
        pose_txt = ps.get("text", "자세 읽기 없음")
        cands = [d for d in dets if flt is None or flt.judge(d.box)["candidate"]]
        skipped = len(dets) - len(cands)
        app.insp_cache = app.insp_cache or IN.Cache()
        for i, d in enumerate(sorted(cands, key=lambda d: -d.conf)[:INSPECT_MAX]):
            info, label, sub = {}, d.name, None
            if look and app.Hm is not None:
                label = HM.label_of(d, img, app.Hm, info)
                sub = info.get("sub")
            elif IN.is_defect_class(d.name):
                info["note"] = "LOOK 아님 또는 H.npy 없음 - 규칙 판정 안 함"
            v = app.insp_cache.get(img, d.box, d.name, sub)
            if v is None:
                v = IN.inspect(img, d.box, tag="web %s" % d.name)
                app.insp_cache.put(img, d.box, d.name, sub, v)
            f = IN.fuse(d.name, sub, label, v)
            x1, y1, x2, y2 = d.box
            items.append(dict(id=i, yolo=d.name, conf=round(float(d.conf), 2), label=label, rule=sub,
                              features=dict({k: round(float(val), 3) for k, val in info.items() if isinstance(val, float)},
                                            aspect=round((x2 - x1) / max(1.0, y2 - y1), 2)),
                              vlm=f.get("vlm"), status=f["inspection_status"], conflict=f.get("conflict"),
                              grasp_profile=f["grasp_profile"], cached=bool(v.get("cached"))))
            IN.log(dict(t=time.time(), src="capture_web", yolo_class=d.name, conf=round(float(d.conf), 3),
                        box=[round(b, 1) for b in d.box], label=label, fused=f, vlm_raw=v.get("raw")))
            app.insp = dict(state="running", items=list(items), text="검사 중... %d/%d" % (len(items), min(len(cands), INSPECT_MAX)))
        app.insp = dict(state="done", items=items, t=time.time(),
                        text="%d 개 검사, %.1f 초%s%s" % (len(items), time.time() - t0,
                                                     " (ROI 밖/상자 안 %d 개 제외)" % skipped if skipped else "",
                                                     "" if look else " - 규칙 판정 생략 (검사 시점 자세: %s)" % pose_txt))
    except Exception as e:
        app.insp = dict(state="done", items=items, text="검사 오류: %s: %s" % (type(e).__name__, e))
    print("[P5 검사] " + app.insp["text"])


def roi_tags(app, dets):
    """화면 'AI 예측' 목록: 검출은 모두 보여 주고 ROI 판정 (후보 / 제외) 만 덧붙인다"""
    flt = app.roi_active()
    out = []
    for d in dets:
        t = "%s %.2f" % (d.name, d.conf)
        if flt is not None:
            j = flt.judge(d.box)
            t += " [후보]" if j["candidate"] else (" [ROI 밖-제외]" if j["zone"] == "outside" else " [상자 안-제외]")
        out.append(t)
    return out


def pose_log(msg):
    """터미널 + log/pose_move.log (덧붙이기, 지우지 않음)"""
    line = "%s [capture_web] %s" % (time.strftime("%Y-%m-%d %H:%M:%S"), msg)
    print(line)
    try:
        os.makedirs(os.path.dirname(POSE_LOG), exist_ok=True)
        with io.open(POSE_LOG, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except (IOError, OSError) as e:
        print("[주의] pose_move.log 기록 실패: %s" % e)


def base_look(angles, tol):
    """서보 2~5 가 LOOK 과 tol 이내 (LOOK 팔 모양) 이면 베이스 정보 dict, 아니면 None"""
    look = OP.read_first_look()
    if not angles or look is None or any(v is None for v in angles[:5]):
        return None
    if max(abs(a - b) for a, b in zip(angles[1:5], look[1:5])) > tol:
        return None
    s1 = float(angles[0])
    near = min(BASE_VIEWS, key=lambda k: abs(k - s1))
    view = BASE_VIEWS[near] if abs(near - s1) <= tol else "BASE_%d" % int(round(s1))
    return dict(s1=round(s1, 1), view=view, offset_deg=round(s1 - look[0], 1), rotated=abs(s1 - look[0]) > tol)


def set_pose_state(app, angles):
    """자세 판정 + 베이스 회전 LOOK (서보 1 만 다름) 표시"""
    c = OP.classify(angles, OP.load_poses(), app.pose_tol)
    st = dict(match=c["match"], text=c["text"], angles=c["angles"], t=time.time())
    b = base_look(angles, app.pose_tol) if c["ok_read"] else None
    if b and b["rotated"] and c["match"] is None:
        st.update(look_base=True, base=b, text="LOOK 팔 모양 + 베이스 %s (서보1 %.0f)" % (b["view"], b["s1"]))
    app.pose_state = st


def base_rotate_exec(app, req):
    """베이스 회전: 서보 1 만 바꾸고 서보 2~5 는 지금 값 유지 (dofbot_arm 안전 계층 = 서보 범위만). 승인 · 경로 검사 없음"""
    if app.pose_reader is None or app.pose_reader.dev is None:
        return dict(error="서보 읽기 불가")
    other = TW.motor_process_running()
    if other:
        return dict(error="다른 팔 제어 프로그램 실행 중: %s" % other)
    cur = app.pose_reader.read()
    if cur is None or any(v is None for v in cur):
        return dict(error="서보 읽기 실패: %s" % cur)
    clamp = [min(max(v, lo), hi) for v, (lo, hi) in zip(cur, OP.CMD_RANGE)]
    s1 = float(req["s1"]) if req.get("s1") is not None else clamp[0] + float(req.get("delta") or 0)
    s1 = min(max(s1, 0.0), 180.0)
    target = [s1] + clamp[1:5]
    ms = int(max(600, abs(s1 - clamp[0]) * BASE_MS_PER_DEG))
    pose_log("[베이스 회전] 서보1 %.1f -> %.1f (%d ms, 서보 2~5 유지 %s)" % (clamp[0], s1, ms, [round(v, 1) for v in clamp[1:5]]))
    after, err = PM.execute_move(app.pose_reader, clamp, target, ms)
    set_pose_state(app, after)
    a1 = after[0] if after and after[0] is not None else None
    pose_log("[베이스 회전] 도착 실제 %s (최대 오차 %s)" % (after, err))
    b = base_look(after, app.pose_tol) if after and None not in after else None
    name = b["view"] if b else "서보1 %.0f" % s1
    return dict(ok=True, s1=a1, err=err, text="베이스 %s (서보1 실제 %s)" % (name, "%.0f" % a1 if a1 is not None else "?"))


def pose_current(app, poses):
    """현재 자세 판정 + 이동 가능 여부 검사 (읽기만). 반환 (오류 문자열 또는 None, 판정, 범위 안 값)"""
    if app.pose_reader is None or app.pose_reader.dev is None:
        return "서보 읽기 불가", None, None
    other = TW.motor_process_running()
    if other:
        return "다른 팔 제어 프로그램 실행 중: %s" % other, None, None
    cur = app.pose_reader.read()
    c = OP.classify(cur, poses, app.pose_tol)
    if not c["ok_read"]:
        return c["text"], c, None
    if c["match"] not in MOVABLE:
        return "현재 자세가 LOOK / LEFT / RIGHT 가 아님 (%s) - 웹에서 이동 안 함. tools/pose_move.py 로 확인" % c["text"], c, None
    clamp = [min(max(v, lo), hi) for v, (lo, hi) in zip(cur, OP.CMD_RANGE)]
    return None, c, clamp


def pose_plan(app, target):
    """이동 계획 (모터 명령 없음): 현재 자세 확인 · LEFT<->RIGHT 직접 이동 금지 · pose_move.check_path"""
    poses = OP.load_poses()
    if target not in MOVABLE or target not in poses:
        return dict(error="%s 미등록 또는 이동 불가" % OP.MODES.get(target, target))
    if not poses[target].get("command_reachable", True):
        return dict(error="%s 는 명령 범위 밖 자세" % poses[target]["name"])
    err, c, clamp = pose_current(app, poses)
    if err:
        return dict(error=err)
    start = c["match"]
    if start == target:
        return dict(error="이미 %s" % poses[target]["name"])
    if start in OP.SIDE and target in OP.SIDE:
        return dict(error="LEFT ↔ RIGHT 직접 이동 금지 - 먼저 LOOK 으로 (각각 승인)")
    ok, lines = PM.check_path(clamp, poses[target]["servo"])
    if not ok:
        pose_log("[계획 거부] %s -> %s 경로 검사 실패: %s" % (poses[start]["name"], poses[target]["name"], " / ".join(lines)))
        return dict(error="경로 검사 실패 - 이동 안 함\n" + "\n".join(lines))
    import uuid
    app.move_plan = dict(token=uuid.uuid4().hex, target=target, start=start, t=time.time())
    pose_log("[계획] %s -> %s, 현재 %s, 목표 %s, 승인 대기" % (poses[start]["name"], poses[target]["name"], c["angles"],
                                                         poses[target]["servo"]))
    return dict(ok=True, token=app.move_plan["token"], from_=start, to_=target, **{
        "from": poses[start]["name"], "to": poses[target]["name"], "cur": c["angles"], "target": poses[target]["servo"],
        "ms": app.move_ms, "lines": lines, "via_look": False})


def pose_move_exec(app, plan):
    """승인된 계획 실행 (메인 스레드). 직전 다시 읽어 계획 때 자세 그대로인지 · 경로 검사 다시 -> pose_move.execute_move
    -> 실제 서보값으로 도착 확인. 실패하면 app.move_lock (재시작 전까지 이동 금지)"""
    poses = OP.load_poses()
    tgt = poses.get(plan["target"])
    name = OP.MODES[plan["target"]]
    if tgt is None:
        return dict(error="%s 미등록" % name)
    err, c, clamp = pose_current(app, poses)
    if err:
        pose_log("[이동 안 함] %s" % err)
        return dict(error=err)
    if c["match"] != plan["start"]:
        msg = "승인 뒤 자세가 바뀜 (%s) - 이동 안 함" % c["text"]
        pose_log("[이동 안 함] " + msg)
        return dict(error=msg)
    ok, lines = PM.check_path(clamp, tgt["servo"])
    if not ok:
        pose_log("[이동 안 함] 경로 검사 실패: " + " / ".join(lines))
        return dict(error="경로 검사 실패 - 이동 안 함\n" + "\n".join(lines))
    pose_log("[이동 시작] 사용자 승인 (웹 확인란) %s -> %s, 현재 %s, 목표 %s, %d ms" % (
        OP.MODES[plan["start"]], name, c["angles"], tgt["servo"], app.move_ms))
    try:
        after, e = PM.execute_move(app.pose_reader, clamp, tgt["servo"], app.move_ms)
    except Exception as ex:
        app.move_lock = "이동 중 오류 %s: %s" % (type(ex).__name__, ex)
        pose_log("[실패] " + app.move_lock)
        return dict(error=app.move_lock)
    c2 = OP.classify(after, poses, app.pose_tol)
    app.pose_state = dict(match=c2["match"], text=c2["text"], angles=c2["angles"], t=time.time())
    if c2["match"] != plan["target"]:
        app.move_lock = "%s 도착 확인 실패: 실제 %s (%s)" % (name, after, c2["text"])
        pose_log("[실패] " + app.move_lock)
        return dict(error=app.move_lock)
    pose_log("[도착] %s 실제 서보 %s, 목표와 최대 오차 %s도" % (name, after, e))
    return dict(ok=True, to=name, servo_actual=after, max_err_deg=e,
                text="%s 도착 확인: 실제 서보 %s (최대 오차 %s도). 이제 촬영 가능" % (name, after, e))


def save_snap(app, cls):
    """(예전 방식, 호환용) 현재 화면을 retrain_data 에 저장. 반환: (이름, 박스 수)
    고친 점: 박스마다 모델이 낸 자기 클래스로 저장 (예전: 모든 박스를 cls 하나로).
             배경(cls=BACKGROUND)인데 검출이 있으면 저장 거부 (미검출/오검출 사진이 빈 라벨로 들어가는 것 방지).
    검수 전 라벨이므로 meta 에 reviewed=false 를 남긴다. 화면에서는 [현재 화면 고정 → 박스 검수] 를 쓸 것"""
    import datetime
    img, dets = app.last
    if img is None:
        raise RuntimeError("프레임 없음")
    for sub in ("images", "labels", "preview"):
        os.makedirs(os.path.join(RETRAIN_OUT, sub), exist_ok=True)
    H, W = img.shape[:2]
    tag = "background" if cls == BACKGROUND else AC._safe(cls)
    name = "%s_%s" % (tag, datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3])
    if cls == BACKGROUND and dets:
        raise RuntimeError("배경으로 저장하려는데 검출이 %d 개 있음 -> [현재 화면 고정 → 박스 검수] 에서 확인할 것" % len(dets))
    if os.path.exists(os.path.join(RETRAIN_OUT, "images", name + ".jpg")):
        raise RuntimeError("같은 이름이 이미 있음: %s" % name)
    lines = []
    if cls != BACKGROUND:
        for d in dets:
            cid = app.classes.index(d.name)
            x1, y1, x2, y2 = [min(max(float(v), 0.0), lim) for v, lim in zip(d.box, (W, H, W, H))]
            lines.append("%d %.6f %.6f %.6f %.6f" % (cid, (x1 + x2) / 2 / W, (y1 + y2) / 2 / H, (x2 - x1) / W, (y2 - y1) / H))
    os.makedirs(os.path.join(RETRAIN_OUT, "meta"), exist_ok=True)
    with open(os.path.join(RETRAIN_OUT, "meta", name + ".json"), "w", encoding="utf-8") as f:
        json.dump(dict(name=name, reviewed=False, review_tool="save_snap(legacy)", purpose="train",
                       model_dets=LE.dets_to_json(dets)), f, ensure_ascii=False)
    cv2.imwrite(os.path.join(RETRAIN_OUT, "images", name + ".jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    with open(os.path.join(RETRAIN_OUT, "labels", name + ".txt"), "w") as f:
        f.write("\n".join(lines) + ("\n" if lines else ""))
    vis = img.copy()
    draw_relabel(vis, dets, cls)
    cv2.imwrite(os.path.join(RETRAIN_OUT, "preview", name + ".jpg"), vis, [cv2.IMWRITE_JPEG_QUALITY, 80])
    with open(os.path.join(RETRAIN_OUT, "classes.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(app.classes) + "\n")      # 클래스 id 순서 (학습 데이터와 같음)
    return name, len(lines)


# ================================================================ 메인
web = None


def main():
    global web
    ap = AC.build_parser()
    ap.description = "웹 UI 로 반구 5시점 촬영"
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--engine", default=None,
                    help="YOLO 엔진 (yolo 폴더 기준 상대경로 가능). 기본: vision.YOLO_ENGINE (set v7)")
    ap.add_argument("--yaml", default=None, help="엔진과 짝인 클래스 목록 (기본 vision.YOLO_YAML)")
    ap.add_argument("--have-normal-cube", action="store_true", help="정상 원목 큐브 실물이 있을 때 (원본 촬영 기록용)")
    ap.add_argument("--cube-color", choices=sorted(CUBE_COLORS), default=None,
                    help="정상 원목 큐브 색 (meta 에 기록). 주면 --have-normal-cube 도 켜짐")
    ap.add_argument("--no-pose-check", action="store_true", help="서보 각도를 읽지 않음 (이 경우 원본 저장은 거부됨)")
    ap.add_argument("--pose-tol", type=float, default=OP.DEFAULT_TOL, help="관측 자세 허용 오차 (도, 서보마다)")
    ap.add_argument("--allow-pose-move", action="store_true",
                    help="원본 촬영 화면에서 LOOK/LEFT/RIGHT 이동 허용 (이동마다 웹 승인). --dry 와 함께 쓸 수 없음. "
                         "이 모드에서는 시작 시 LOOK 자동 이동 · 5시점 자동 촬영을 하지 않음")
    ap.add_argument("--pose-ms", type=int, default=3000, help="자세 이동 시간 ms (기본 3000, pose_move.py 와 같음)")
    ap.set_defaults(out="dataset_defective", label="defective", R=PRESETS["far"]["R"])
    a = ap.parse_args()
    if a.allow_pose_move and a.dry:
        ap.error("--dry 에서는 모터 구동 금지: --allow-pose-move 와 함께 쓸 수 없음")
    if a.allow_pose_move and a.no_pose_check:
        ap.error("--allow-pose-move 는 서보 읽기가 필요함 (--no-pose-check 와 함께 쓸 수 없음)")
    if a.cube_color:
        a.have_normal_cube = True
    a.user_views = a.views                 # --views 를 직접 주면 설정보다 우선

    Hm = np.load(a.homography) if os.path.exists(a.homography) else None
    if Hm is None:
        print("[주의] %s 없음 -> 권장 구역 표시 · 위치 판정 없이 동작" % a.homography)
    app = App(a, Hm)
    title = "DOFBOT 촬영"
    web = WebView(a.port, a.host, title, page=PAGE.replace("__LABEL__", a.label or "").replace("__OUT__", a.out)
                  .replace("__EDITOR__", LE.EDITOR_HTML),
                  route=app.route)
    sys.stdout = DropFilter(TeeStdout(web, sys.__stdout__), app.writers)   # 걸러진 줄이 터미널 · 웹 로그 양쪽에
    print("웹 UI: http://<젯슨IP>:%d" % a.port)

    det = Vi.make_detector("yolo" if a.det == "auto" else a.det, a.conf, a.model_dir, a.yolo_dir, a.onnx, a.names,
                           engine=a.engine, yaml_path=a.yaml)
    a.det = det.kind
    app.classes = list(det.names)
    app.look = TW.read_look()
    app.pose_reader = OP.Reader(not a.no_pose_check)
    app.pose_tol = a.pose_tol
    app.move_ms = a.pose_ms
    if a.allow_pose_move:
        if app.pose_reader.dev is None:
            sys.exit("--allow-pose-move: 서보 읽기 실패 (%s) - 실행 안 함" % app.pose_reader.err)
        app.allow_move = True
        pose_log("[시작] 자세 이동 모드 (이동마다 웹 승인, 실패 시 잠금). 시작할 때 팔을 움직이지 않음")
    poses = OP.load_poses()
    print("원본 촬영: 저장 %s, 자세 확인 %s, 등록 자세 %s" % (
        os.path.abspath(RAW_OUT), "켬 (원시 펄스 읽기만)" if app.pose_reader.dev else "끔 (%s)" % app.pose_reader.err,
        {v["name"]: v["servo"] for v in poses.values()}))
    if "look_wide" not in poses:
        print("SECOND_LOOK(LOOK_WIDE) 미등록 -> 웹에서 SECOND_LOOK 저장 불가. 등록: python3 observe_poses.py register-wide")
    if app.pose_reader.dev is not None:
        threading.Thread(target=pose_poller, args=(app,), daemon=True).start()
    print("검출기: %s (%d 클래스)" % (a.det, len(det.names)))
    cap = Vi.open_camera(a.cam, V.IMG_W, V.IMG_H)
    V.IMG_W, V.IMG_H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    app.cam_size = (V.IMG_W, V.IMG_H)
    app.roi_reload()                                        # 실시간 첫 프레임에서 실제 해상도로 다시 확인
    mover = AC.Mover(a.dry or a.allow_pose_move, a.grip)   # 자세 이동 모드: 기존 Mover 는 명령 없음 (이동은 승인 절차로만)
    mover.cur = None
    mover.home()
    time.sleep(1.5)
    app.set_preset("wide" if a.R < 220 else "far")
    status = {}

    def show(vis):
        st = [("상태", "촬영 중"), ("저장 위치", os.path.abspath(a.out))]
        if mover.cur is not None:
            st.append(("현재 서보", str([int(round(v)) for v in mover.cur])))
        st += list(status.items())
        web.update(vis, st)

    fps_n, fps_t = 0, time.time()
    print("준비 완료. 브라우저에서 물체 위치를 맞추고 [촬영]")
    try:
        while True:
            req = app.take()
            if req is None:
                vis, st = live_frame(app, cap, det, mover)
                if vis is not None:
                    web.update(vis, st)
                    fps_n += 1
                    if time.time() - fps_t >= 2.0:
                        app.fps, fps_n, fps_t = fps_n / (time.time() - fps_t), 0, time.time()
                continue
            if req.get("type") == "base_rotate":
                try:
                    app.move_result = base_rotate_exec(app, req)
                except Exception as e:
                    app.move_result = dict(error="%s: %s" % (type(e).__name__, e))
                    pose_log("[베이스 회전 오류] " + app.move_result["error"])
                finally:
                    app.moving = False
                    app.busy = False
                    app.move_done.set()
                continue
            if req.get("type") in ("pose_plan", "pose_move"):
                try:
                    if req["type"] == "pose_plan":
                        app.move_result = pose_plan(app, req["target"])
                    else:
                        app.move_result = pose_move_exec(app, req["plan"])
                except Exception as e:
                    app.move_result = dict(error="%s: %s" % (type(e).__name__, e))
                    if req["type"] == "pose_move":
                        app.move_lock = "이동 처리 오류 " + app.move_result["error"]
                    pose_log("[오류] " + app.move_result["error"])
                finally:
                    app.moving = False
                    app.busy = False
                    app.move_done.set()
                continue
            if req.get("type") == "raw":
                try:
                    ang = app.pose_reader.read() if app.pose_reader else None
                    bl = base_look(ang, app.pose_tol) if req["info"]["observe_mode"] == "look" else None
                    chk = ([OP.read_first_look()[0]] + list(ang[1:])) if bl and bl["rotated"] else ang
                    ok, why, pc = OP.check_for_save(req["info"]["observe_mode"], chk, OP.load_poses(), app.pose_tol)
                    if ok and bl:                                 # 베이스 회전 LOOK: 실제 각도 · 베이스 정보 기록
                        pc = dict(pc, angles=list(ang), text=pc["text"] + (" + 베이스 %s (서보1 %.1f)" % (bl["view"], bl["s1"]) if bl["rotated"] else ""))
                        req["info"] = dict(req["info"], base_rotation=bl)
                    if not ok:
                        app.raw_result = dict(error=why)
                        print("[원본 저장 거부] %s" % why)
                        continue
                    img = Vi.fresh_frame(cap, 3)                  # 자세 확인 뒤의 새 프레임 (쌓인 프레임 버림)
                    if img is None:
                        raise RuntimeError("카메라 프레임 없음")
                    dets = det.detect(img)                        # 참고용 예측 (저장 프레임 그대로)
                    app.last = (img, dets)
                    app.raw_result = save_raw(app, img, dets, req["info"], req["force"], pc)
                    if app.raw_result.get("ok"):
                        print("[원본 저장] %s/%s  기록: %s  (모델 예측 %d 개 - 라벨 아님)" % (
                            RAW_OUT, app.raw_result["name"], app.raw_result["summary"], len(dets)))
                except Exception as e:
                    app.raw_result = dict(error="%s: %s" % (type(e).__name__, e))
                    print("[오류] 원본 저장 실패: %s" % app.raw_result["error"])
                finally:
                    app.busy = False
                    app.gver += 1
                    app.raw_done.set()
                continue
            if req.get("type") == "freeze":
                try:
                    img, _ = app.last
                    if img is None:                              # 시작 직후 (실시간 화면이 아직 없음)
                        img = Vi.fresh_frame(cap, 0)
                    if img is None:
                        raise RuntimeError("카메라 프레임 없음")
                    tr = getattr(det, "det", None)                 # YoloDetector.det = TrtYolo
                    old = getattr(tr, "conf_thres", None)
                    try:
                        if tr is not None:
                            tr.conf_thres = min(old, CAND_CONF)
                        cdets = det.detect(img)
                    finally:
                        if tr is not None:
                            tr.conf_thres = old
                    app.freeze_sid = app.snaps.put(img, LE.dets_to_json(cdets), dict(
                        model_engine=getattr(a, "engine", None) or Vi.YOLO_ENGINE, live_conf=a.conf, cand_conf=CAND_CONF))
                    app.freeze_err = None
                    print("[재학습] 화면 고정: 검출 %d 개 (conf>=%.2f) -> 편집기에서 검수" % (len(cdets), CAND_CONF))
                except Exception as e:
                    app.freeze_err = "화면 고정 실패: %s" % e
                    print("[오류] " + app.freeze_err)
                finally:
                    app.busy = False
                    app.freeze_done.set()
                continue
            if req.get("type") == "snap":
                try:
                    name, nbox = save_snap(app, req["cls"])
                    print("[재학습] 저장 %s  (%s, 박스 %d 개)" % (
                        name, "배경" if req["cls"] == BACKGROUND else req["cls"], nbox))
                except Exception as e:
                    print("[오류] 현재 화면 저장 실패: %s" % e)
                finally:
                    app.busy = False
                    app.gver += 1
                continue
            try:
                a.out = req.get("out") or a.out
                a.label = req.get("label") or None
                a.obj_h = float(req["obj_h"]) if req.get("obj_h") else None
                if req.get("preset") in PRESETS:
                    app.set_preset(req["preset"])
                pr = PRESETS[app.preset]
                a.R, a.views = pr["R"], (a.user_views or pr["views"])
                w = app.writer(a.out)
                w.skip_cut = bool(req.get("skip_cut", True))
                w.kept, w.dropped = [], []
                app.verdict = dict(ok=False, text="촬영 중 - 팔이 움직입니다")
                print("\n===== 촬영 시작: 라벨 %s, 폴더 %s, %s =====" % (a.label or "(검출 클래스)", a.out, pr["text"]))
                ok = AC.run_session(a, cap, det, w, mover, Hm, show)
                msg = "결과: 저장 %d 장, 잘려서 버림 %d 장" % (len(w.kept), len(w.dropped))
                status["마지막 촬영"] = msg if ok or w.dropped else "실패 (로그 확인)"
                print(msg)
            except Exception as e:
                print("[오류] %s" % e)
                try:
                    mover.back_to_look(None, 0.0)
                except Exception:
                    pass
            finally:
                app.busy = False
                app.gver += 1
    except KeyboardInterrupt:
        print("\n종료 -> LOOK 복귀")
        mover.back_to_look(None, 0.0)
    finally:
        cap.release()
        det.close()
        sys.stdout = sys.__stdout__
        web.close()


if __name__ == "__main__":
    main()
