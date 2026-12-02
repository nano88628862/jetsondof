# -*- coding: utf-8 -*-
"""LOOK 자세 테스트셋 / 검증셋 촬영 웹 (팔을 움직이지 않음, Jetson 에서 실행)

    python3 testset_web.py                       # http://<젯슨IP>:8092 , 저장: ~/project/datasets/look_v1/test
    python3 testset_web.py --split val           # 검증셋 (임계값 · 투표 설정 조정용)
    python3 testset_web.py --dataset look_v2     # 데이터셋 버전 (예: 학교에서 정상 큐브 추가 후)

원칙
  - 모터 명령을 보내는 코드를 import 하지 않는다 (dofbot_arm 미사용). 서보 각도는 '읽기'만 해서 LOOK 인지 확인
    (--no-pose-check 면 읽지도 않음). 팔은 미리 LOOK 에 있어야 한다 (capture_web / run_command --look 등으로)
  - 원본 사진만 저장 (박스 그림 없음). 박스 그린 사진은 preview/ 에 따로
  - 모델 검출 결과는 meta 의 model_predictions 에 '예측'으로만 기록. 정답 라벨은 CVAT 에서 사람이 만든다
  - 같은 이름 덮어쓰기 없음 (O_EXCL), 직전 저장과 거의 같은 장면 · 1 초 이내 연속 저장은 거부
  - 세션 ID 에 split 이 들어가고 한 세션은 한 split 에만 저장 (분할 사이 누수 방지)
  - [연속 프레임] 은 실제로 서로 다른 카메라 프레임 N 장을 bursts/ 에 저장 (Temporal Voting 평가용)
카메라는 한 프로그램만 열 수 있으므로 detect_web / capture_web / run_command 와 동시에 실행하지 말 것.
"""
import argparse
import datetime
import io
import json
import os
import re
import sys
import threading
import time

import cv2
import numpy as np

import label_editor as LE  # noqa: E402  (DATA_ROOT 보다 먼저)
import vision as Vi
from web_view import WebView, TeeStdout

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_ROOT = LE.EVAL_ROOT                     # ~/project/datasets (학습 데이터 retrain_data 와 분리)

# 촬영 조건 (id, 설명, 목표 장수). 목표는 권장치
CONDITIONS = [
    ("pos_single", "정상 물체 1개 - 위치 변경", 10),
    ("mixed_normal", "여러 종류 정상 물체 혼합", 10),
    ("battery_eraser", "건전지 + 지우개 혼합", 5),
    ("same_class_multi", "같은 종류 여러 개", 5),
    ("defect_mixed", "불량품 + 정상 물체 혼합", 10),
    ("rot_occl_shadow", "회전 · 부분 가림 · 그림자", 5),
    ("background", "빈 작업대 / 배경", 5),
    ("other", "기타", 0),
]
# 물체 (YOLO 클래스 기준). 정상 큐브는 지금 실물이 없어 기본 비활성 (--have-normal-cube 로 켬)
NORMAL_OBJECTS = [("Vita 500", "비타500"), ("battery", "건전지"), ("eraser", "지우개"),
                  ("paper cup", "미니 종이컵"), ("table tennis ball", "탁구공"), ("cube", "정상 원목 큐브")]
DEFECTS = [("missing_cap", "뚜껑 없는 비타500"), ("damaged_label", "라벨 손상 비타500"),
           ("dented_ball", "찌그러진 탁구공"), ("stained_cube", "얼룩 원목 큐브 (초록, 수정테이프)"),
           ("dented_cup", "찌그러진 미니 종이컵")]
POSITIONS = ["P1", "P2", "P3", "P4", "P5", "P6"]    # 경진대회 안내문의 배치 구역 이름. 로봇 좌표 아님 -> 메타데이터로만 씀
POSITIONS_NOTE = "P1~P6 = 경진대회 안내문의 물체 배치 구역 (검출 성능 분석용 메타데이터, 로봇 좌표 · H.npy 와 무관)"
NAME_RE = re.compile(r"^[0-9A-Za-z_\-]+$")


# ---------------------------------------------------------------- 서보 읽기 (쓰기 없음)
def read_look():
    """dofbot_arm.py 의 LOOK 값을 import 없이 읽는다 (import 하면 모터 드라이버가 같이 올라오므로)"""
    with io.open(os.path.join(HERE, "dofbot_arm.py"), encoding="utf-8") as f:
        m = re.search(r"^LOOK\s*=\s*\[([^\]]+)\]", f.read(), re.M)
    return [float(v) for v in m.group(1).split(",")] if m else None


class PoseReader(object):
    """dofbot_i2c.Arm_Device 의 read 함수만 쓴다. 실패하면 None (자세 확인 불가)"""

    def __init__(self, enabled=True):
        self.dev, self.err = None, None
        self.lock = threading.Lock()              # 이 프로그램 안에서 I2C 읽기가 겹치지 않게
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
            try:
                v = [self.dev.Arm_serial_servo_read(i) for i in range(1, 6)]
                return None if all(x is None for x in v) else [None if x is None else float(x) for x in v]
            except Exception as e:
                self.err = "%s: %s" % (type(e).__name__, e)
                return None


# 팔을 움직일 수 있는 프로그램 (실행 중이면 자세 주기 읽기를 쉰다: I2C 버스를 같이 쓰므로)
MOTOR_SCRIPTS = ("run_command.py", "homography_move.py", "capture_web.py", "auto_capture.py", "yolo_track.py", "pose_move.py",
                 "click_move.py", "pick_place_l2.py", "live_web.py", "dofbot_arm", "measure_pose.py", "servo_dir_test.py")


def motor_process_running():
    """다른 프로세스가 팔을 움직일 수 있으면 그 명령줄 (--dry 로 실행된 것은 제외). 없으면 None"""
    me = os.getpid()
    for pid in os.listdir("/proc"):
        if not pid.isdigit() or int(pid) == me:
            continue
        try:
            with open("/proc/%s/cmdline" % pid, "rb") as f:
                cmd = f.read().replace(b"\0", b" ").decode("utf-8", "replace")
        except (IOError, OSError):
            continue
        if "python" in cmd and any(k in cmd for k in MOTOR_SCRIPTS) and "--dry" not in cmd and "testset_web" not in cmd:
            return cmd.strip()[:80]
    return None


def pose_poller(app, interval):
    """화면을 보고 있을 때만 interval 초마다 서보 각도를 읽어 자세 표시를 갱신 (읽기만, 쓰기 없음).
    저장 중이거나 팔 제어 프로그램이 실행 중이면 쉬고, 읽기 실패가 이어지면 간격을 30 초로 늘린다"""
    fails = 0
    while True:
        time.sleep(interval if fails < 3 else 30.0)
        r = poll_once(app)
        fails = fails + 1 if r == "fail" else (0 if r == "read" else fails)


def poll_once(app, motor_check=None):
    """한 번 확인. 반환: skip / busy / read / fail"""
    if app.reader is None or app.reader.dev is None:
        return "skip"
    if time.time() - app.last_view > 5.0 or app.req is not None:
        return "skip"                                    # 아무도 안 보고 있거나 저장 중
    other = (motor_check or motor_process_running)()
    if other:
        app.pose = dict(app.pose, ok=None, text="팔 제어 프로그램 실행 중이라 자세 읽기 쉼 (%s)" % other, t=time.time())
        return "busy"
    now = app.reader.read()
    st = pose_status(now, app.look)
    st["t"] = time.time()
    app.pose = st
    return "fail" if now is None else "read"


def pose_status(now, look, tol=3.0):
    """읽힌 서보만 비교. 하나라도 tol 넘게 다르면 LOOK 아님, 모두 맞지만 못 읽은 서보가 있으면 확인 불가(None)"""
    if now is None or look is None:
        return dict(ok=None, text="자세 확인 불가", servo=now)
    pairs = [(i + 1, a, b) for i, (a, b) in enumerate(zip(now, look)) if a is not None]
    miss = [i + 1 for i, a in enumerate(now) if a is None]
    err = max(abs(a - b) for _, a, b in pairs)
    if err > tol:
        bad = ", ".join("서보%d %.0f(LOOK %.0f)" % (i, a, b) for i, a, b in pairs if abs(a - b) > tol)
        return dict(ok=False, max_err_deg=round(err, 1), servo=now, text="LOOK 아님! " + bad)
    if miss:
        return dict(ok=None, max_err_deg=round(err, 1), servo=now,
                    text="일부 확인 (서보 %s 못 읽음, 나머지 오차 %.0f도)" % (miss, err))
    return dict(ok=True, max_err_deg=round(err, 1), servo=now, text="LOOK (오차 %.0f도)" % err)


# ---------------------------------------------------------------- 저장
def thumb(img):
    return cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (80, 60), interpolation=cv2.INTER_AREA).astype(np.float32)


def excl_write(path, data):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o664)
    with os.fdopen(fd, "wb") as f:
        f.write(data)


def jpeg(img, q=95):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
    if not ok:
        raise RuntimeError("JPEG 인코딩 실패")
    return buf.tobytes()


def preds(dets):
    return [dict(cls=d.name, conf=round(float(d.conf), 3), box=[round(v, 1) for v in d.box]) for d in dets]


class Store(object):
    def __init__(self, root, split, dataset, model):
        self.root, self.split, self.dataset, self.model = root, split, dataset, model
        self.dir = os.path.join(root, dataset, split)
        for sub in ("images", "preview", "meta", "bursts"):
            d = os.path.join(self.dir, sub)
            if not os.path.isdir(d):
                os.makedirs(d)
        self.session = "%s_%s" % (datetime.datetime.now().strftime("%Y%m%d_%H%M%S"), split)
        self.last_thumb, self.last_t = None, 0.0
        self.lock = threading.Lock()
        self._check_other_splits()

    def _check_other_splits(self):
        """다른 split 폴더에 같은 세션 ID 가 있으면 중지 (있을 수 없지만 방어)"""
        base = os.path.join(self.root, self.dataset)
        for sp in os.listdir(base) if os.path.isdir(base) else []:
            if sp != self.split and os.path.isdir(os.path.join(base, sp, "meta")):
                for f in os.listdir(os.path.join(base, sp, "meta")):
                    if self.session in f:
                        sys.exit("세션 ID 충돌: %s 이 %s 에도 있음" % (self.session, sp))

    def counts(self):
        c, total = {}, 0
        d = os.path.join(self.dir, "meta")
        for f in os.listdir(d):
            if not f.endswith(".json"):
                continue
            try:
                with io.open(os.path.join(d, f), encoding="utf-8") as fh:
                    m = json.load(fh)
            except Exception:
                continue
            k = m.get("condition", "other")
            c[k] = c.get(k, 0) + 1
            total += 1
        nb = len([x for x in os.listdir(os.path.join(self.dir, "bursts")) if os.path.isdir(os.path.join(self.dir, "bursts", x))])
        return c, total, nb

    def check_dup(self, img, force, min_gap=1.0, min_diff=2.0):
        now = time.time()
        if now - self.last_t < min_gap:
            return "너무 빠름 (%.1f 초 간격). 잠시 후 다시" % min_gap
        if self.last_thumb is not None and not force:
            d = float(np.mean(np.abs(thumb(img) - self.last_thumb)))
            if d < min_diff:
                return "직전 저장과 거의 같은 장면 (차이 %.1f < %.1f). 물체를 옮기거나 '같아도 저장' 체크" % (d, min_diff)
        return None

    def name(self, cond):
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        return "%s_%s_%s" % (self.split, cond, stamp)

    def save_one(self, img, vis, dets, info):
        with self.lock:
            name = self.name(info["condition"])
            excl_write(os.path.join(self.dir, "images", name + ".jpg"), jpeg(img))
            excl_write(os.path.join(self.dir, "preview", name + ".jpg"), jpeg(vis, 80))
            meta = self.meta(name, img, dets, info)
            excl_write(os.path.join(self.dir, "meta", name + ".json"),
                       json.dumps(meta, ensure_ascii=False, indent=1).encode("utf-8"))
            self.last_thumb, self.last_t = thumb(img), time.time()
            return name

    def save_burst(self, frames, info):
        """frames: [(img, dets, t)]"""
        with self.lock:
            name = self.name(info["condition"]) + "_burst"
            bdir = os.path.join(self.dir, "bursts", name)
            os.makedirs(bdir)                         # 이미 있으면 FileExistsError
            rec = []
            for i, (img, dets, t) in enumerate(frames):
                fn = "f%02d.jpg" % i
                excl_write(os.path.join(bdir, fn), jpeg(img))
                rec.append(dict(file=fn, t=round(t, 3), model_predictions=preds(dets)))
            meta = self.meta(name, frames[0][0], [], info)
            meta.pop("model_predictions")
            meta.update(burst=True, n_frames=len(frames), frames=rec,
                        span_s=round(frames[-1][2] - frames[0][2], 3))
            excl_write(os.path.join(bdir, "burst.json"), json.dumps(meta, ensure_ascii=False, indent=1).encode("utf-8"))
            self.last_thumb, self.last_t = thumb(frames[-1][0]), time.time()
            return name

    def meta(self, name, img, dets, info):
        H, W = img.shape[:2]
        m = dict(name=name, image=name + ".jpg", dataset=self.dataset, split=self.split, session=self.session,
                 captured_at=datetime.datetime.now().isoformat(), width=W, height=H,
                 model=self.model, model_predictions=preds(dets),
                 model_predictions_note="모델 예측 (정답 아님). 정답은 CVAT 에서 사람이 라벨링",
                 label_status="unlabeled", synthetic=False)
        m.update(info)
        return m


# ---------------------------------------------------------------- 화면
PAGE = r"""<!doctype html><html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>__TITLE__</title>
<style>
:root{--bg:#111;--panel:#1b1b1b;--line:#333;--fg:#eee;--dim:#999;--ok:#3c3;--bad:#e44;--acc:#2a7de1}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font-family:sans-serif;font-size:14px}
header{padding:10px 16px;border-bottom:1px solid var(--line);display:flex;gap:12px;align-items:center;flex-wrap:wrap}
main{display:flex;flex-wrap:wrap;gap:16px;padding:16px}.col{display:flex;flex-direction:column;gap:12px;min-width:0}
#left{flex:0 1 660px}#right{flex:1 1 380px}
.card{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:12px}
#v{width:100%;max-width:640px;aspect-ratio:4/3;background:#000;border-radius:6px;display:block}
.row{display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin-bottom:8px}
label{color:var(--dim)}input,select{background:#000;color:var(--fg);border:1px solid var(--line);border-radius:4px;padding:5px}
button{background:#2b2b2b;color:var(--fg);border:1px solid var(--line);border-radius:6px;padding:7px 12px;cursor:pointer}
button:disabled{opacity:.45}#save{background:var(--acc);border-color:var(--acc);font-size:17px;font-weight:bold;padding:11px 24px}
table{border-collapse:collapse;width:100%}td{padding:3px 6px;vertical-align:top}td:first-child{color:var(--dim);white-space:nowrap}
.obj{display:flex;gap:6px;align-items:center;margin:3px 0}.obj input[type=number]{width:52px}
.off{opacity:.45}#msg{font-weight:bold;white-space:pre-wrap}.ok{color:var(--ok)}.bad{color:var(--bad)}
#log{background:#000;border:1px solid var(--line);padding:6px;height:150px;overflow-y:auto;font:12px monospace;white-space:pre-wrap}
.split{padding:3px 8px;border-radius:4px;font-weight:bold;background:#553;color:#ffd}
small{color:var(--dim)}@media (max-width:700px){main{padding:8px}#left,#right{flex:1 1 100%}}
</style></head><body>
<header><b>__TITLE__</b><span class="split" id="split"></span><span id="pose"></span><span id="conn"></span></header>
<main><div class="col" id="left">
 <div class="card"><img id="v" src="/stream" alt="카메라"></div>
 <div class="card">
  <div class="row"><label>촬영 조건</label><select id="cond"></select></div>
  <div class="row"><label><input type="checkbox" id="force"> 같아도 저장 (의도적으로 비슷한 장면)</label></div>
  <div class="row"><button id="save">사진 1장 저장</button>
   <button id="burst">연속 프레임 저장</button><input type="number" id="nb" value="10" min="3" max="30" style="width:60px"><small>장</small></div>
  <div id="msg"></div>
  <small>팔은 움직이지 않습니다. 장면을 바꿀 때마다 아래 '장면 기록' 을 맞게 고친 뒤 저장하세요.</small>
 </div>
 <div class="card"><table id="s"></table></div>
 <div class="card"><b>로그</b><div id="log"></div></div>
</div>
<div class="col" id="right">
 <div class="card"><b>장면 기록 (이 사진에 있는 실제 물체)</b>
  <div><small>개수를 넣으면 물체마다 배치 구역(P1~P6, 선택)을 고를 수 있습니다. P1~P6 는 대회 안내문의 구역 이름이며 로봇 좌표가 아닙니다.</small></div>
  <div id="objs"></div><div style="margin-top:6px"><b>불량품</b> <small>물체마다 결함이 카메라에 보이는 정도(필수)와 구역(선택)</small></div><div id="defs"></div>
  <div class="row" style="margin-top:6px"><label>조명/기타</label><input type="text" id="note" style="width:100%"></div>
 </div>
 <div class="card"><b>저장 수량</b><table id="cnt"></table></div>
 <div class="card"><div class="row"><b>저장한 사진 · 정답 라벨</b><span id="rcnt"></span><button id="rref">새로고침</button></div>
  <small>[라벨링] = 모델 박스 없이 사람이 처음부터 정답 박스를 그림 (CVAT 로 해도 됨, 사진마다 둘 중 하나만). 라벨은 이 split 폴더에만 저장.</small>
  <div id="recent" style="max-height:300px;overflow-y:auto;margin-top:6px"></div></div>
</div></main>
__EDITOR__
<script>
const $=s=>document.querySelector(s);let nlog=-1,init=false;
async function api(p,b){const r=await fetch(p,b?{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(b)}:{});
 const t=await r.text();try{return JSON.parse(t)}catch(e){return {error:t}}}
function esc(s){return String(s).replace(/[&<>"]/g,m=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[m]))}
function build(r){
 $('#cond').innerHTML=r.conditions.map(c=>'<option value="'+c[0]+'">'+esc(c[1])+(c[2]?' (목표 '+c[2]+')':'')+'</option>').join('');
 POS=r.positions;
 $('#objs').innerHTML=r.objects.map(o=>'<div class="obj'+(o.available?'':' off')+'"><input type="number" min="0" max="9" value="0" class="on" data-c="'+esc(o.cls)+'"'+(o.available?'':' disabled')+'> '+esc(o.text)+(o.available?'':' <small>(실물 없음 - 학교에서 추가 예정)</small>')+' <span class="ps"></span></div>').join('');
 $('#defs').innerHTML=r.defects.map(o=>'<div class="obj"><input type="number" min="0" max="9" value="0" class="dn" data-d="'+o[0]+'"> '+esc(o[1])+' <span class="ps"></span></div>').join('');
 init=true}
let POS=[];
function posSel(){return '<select class="pp"><option value="">구역 -</option>'+POS.map(p=>'<option>'+p+'</option>').join('')+'</select>'}
function visSel(){return '<select class="vv"><option value="">결함 보임?</option><option value="visible">보임</option><option value="partial">일부</option><option value="hidden">안 보임</option></select>'}
function renderInst(inp){const sp=inp.parentNode.querySelector('.ps'),n=Math.max(0,Math.min(9,+inp.value||0)),def=inp.classList.contains('dn');
 const cur=[...sp.querySelectorAll('.inst')];
 while(cur.length>n)cur.pop().remove();
 for(let i=cur.length;i<n;i++){const s=document.createElement('span');s.className='inst';s.innerHTML=' #'+(i+1)+' '+(def?visSel():'')+posSel();sp.appendChild(s)}}
document.addEventListener('input',e=>{if(e.target.classList&&(e.target.classList.contains('on')||e.target.classList.contains('dn')))renderInst(e.target)});
function info(){const o={},op={},d={};
 document.querySelectorAll('.on').forEach(e=>{if(+e.value){o[e.dataset.c]=+e.value;op[e.dataset.c]=[...e.parentNode.querySelectorAll('.pp')].map(s=>s.value)}});
 document.querySelectorAll('.dn').forEach(e=>{if(+e.value)d[e.dataset.d]={count:+e.value,instances:[...e.parentNode.querySelectorAll('.inst')].map(s=>({visibility:s.querySelector('.vv').value,position:s.querySelector('.pp').value}))}});
 return {condition:$('#cond').value,normal_objects:o,object_positions:op,defects:d,note:$('#note').value,force:$('#force').checked}}
function check(i){const n=Object.keys(i.normal_objects).length+Object.keys(i.defects).length;
 if(i.condition==='background'&&n)return '빈 배경 조건인데 물체가 기록돼 있습니다';
 if(i.condition!=='background'&&!n)return '장면 기록에 물체가 없습니다. 실제 물체 개수를 입력하세요 (빈 작업대면 조건을 "빈 작업대"로)';
 for(const k in i.defects)if(i.defects[k].instances.some(x=>!x.visibility))return '불량품마다 결함이 보이는 정도를 고르세요';
 return null}
async function send(kind){const i=info(),e=check(i);if(e)return show(e,false);
 if(i.condition==='background'&&!confirm('정말 작업대에 물체가 하나도 없습니까?\n(모델이 못 본 물체가 있으면 배경이 아닙니다)'))return;
 i.n=+$('#nb').value;$('#save').disabled=$('#burst').disabled=true;show(kind==='burst'?'연속 프레임 저장 중...':'저장 중...',true);
 const r=await api('/api/'+kind,i);$('#save').disabled=$('#burst').disabled=false;
 if(r.error)show('저장 실패: '+r.error,false);else{show('저장: '+r.name+(r.warn?'\n주의: '+r.warn:''),!r.warn);$('#force').checked=false;recent()}}
async function recent(){const r=await api('/api/recent');if(r.error)return;
 $('#rcnt').innerHTML='<small>'+r.items.length+'장 중 라벨 '+r.items.filter(i=>i.labeled).length+'</small>';
 $('#recent').innerHTML=r.items.map(i=>'<div class="obj"><small>'+esc(i.name)+'</small> '+(i.labeled?'<span class="ok">라벨 있음</span>':'<button data-n="'+esc(i.name)+'">라벨링</button>')+'</div>').join('')}
$('#recent').addEventListener('click',async e=>{const n=e.target.dataset.n;if(!n)return;const r=await api('/api/label',{name:n});
 if(r.error)return alert(r.error);openEditor(r.sid,()=>recent())});
$('#rref').onclick=recent;setTimeout(recent,500);
function show(t,ok){const m=$('#msg');m.textContent=t;m.className=ok?'ok':'bad'}
$('#save').onclick=()=>send('save');$('#burst').onclick=()=>send('burst');
async function tick(){try{const r=await api('/api/state');if(!init)build(r);$('#conn').textContent='연결됨';
 $('#split').textContent=r.dataset+' / '+r.split+' · 세션 '+r.session;
 const P=$('#pose');P.textContent='자세: '+r.pose.text+(r.pose_age!=null?' ('+r.pose_age+'초 전)':'');P.className=r.pose.ok===false?'bad':(r.pose.ok?'ok':'');
 $('#s').innerHTML=Object.entries(r.stats).map(e=>'<tr><td>'+esc(e[0])+'</td><td>'+esc(e[1])+'</td></tr>').join('');
 $('#cnt').innerHTML='<tr><td>사진 합계</td><td>'+r.total+' 장 · 연속 프레임 '+r.bursts+' 묶음</td></tr>'+
  r.conditions.map(c=>'<tr><td>'+esc(c[1])+'</td><td>'+(r.counts[c[0]]||0)+(c[2]?' / '+c[2]:'')+'</td></tr>').join('')+
  '<tr><td>저장 폴더</td><td>'+esc(r.dir)+'</td></tr>';
 if(r.log.length!==nlog){const L=$('#log');L.textContent=r.log.join('\n');L.scrollTop=L.scrollHeight;nlog=r.log.length}
}catch(e){$('#conn').textContent='서버 연결 끊김'}}
setInterval(tick,800);tick();
</script></body></html>"""


class App(object):
    def __init__(self, a, store, look, reader):
        self.a, self.store, self.look, self.reader = a, store, look, reader
        self.lock = threading.Lock()
        self.req, self.done, self.result = None, threading.Event(), None
        self.pose = pose_status(None, look)
        self.last_view = 0.0                       # 브라우저가 마지막으로 상태를 물은 시각
        self.snaps = LE.Snapshots()

    def objects(self):
        return [dict(cls=c, text=t, available=(c != "cube" or self.a.have_normal_cube)) for c, t in NORMAL_OBJECTS]

    def clean_info(self, d):
        cond = d.get("condition")
        if cond not in [c[0] for c in CONDITIONS]:
            raise ValueError("알 수 없는 촬영 조건: %r" % cond)
        allowed = {o["cls"] for o in self.objects() if o["available"]}
        objs = {k: int(v) for k, v in (d.get("normal_objects") or {}).items() if int(v) > 0}
        bad = [k for k in objs if k not in allowed]
        if bad:
            raise ValueError("지금 기록할 수 없는 물체: %s" % bad)
        def pos_ok(p):
            if p in ("", None):
                return None
            if p not in POSITIONS:
                raise ValueError("알 수 없는 배치 구역: %r" % p)
            return p
        opos = {}
        for k, n in objs.items():
            ps = list((d.get("object_positions") or {}).get(k) or [])
            if len(ps) > n:
                raise ValueError("%s: 구역 개수가 물체 개수보다 많음" % k)
            opos[k] = [pos_ok(p) for p in ps] + [None] * (n - len(ps))
        defs = {}
        for k, v in (d.get("defects") or {}).items():
            if k not in dict(DEFECTS) or int(v.get("count", 0)) <= 0:
                continue
            n = int(v["count"])
            inst = list(v.get("instances") or [])
            if len(inst) != n:
                raise ValueError("%s: 물체별 정보 개수(%d) 가 개수(%d) 와 다름" % (k, len(inst), n))
            for x in inst:
                if x.get("visibility") not in ("visible", "partial", "hidden"):
                    raise ValueError("결함 보임 값이 잘못됨: %r" % x.get("visibility"))
            defs[k] = dict(count=n, instances=[dict(visibility=x["visibility"], position=pos_ok(x.get("position")))
                                               for x in inst])
        if cond == "background" and (objs or defs):
            raise ValueError("빈 배경 조건인데 물체가 기록됨")
        if cond != "background" and not (objs or defs):
            raise ValueError("장면 기록에 물체가 없음")
        used = {p for ps in opos.values() for p in ps if p} | {x["position"] for v in defs.values()
                                                               for x in v["instances"] if x["position"]}
        return dict(condition=cond, positions=sorted(used), normal_objects=objs, object_positions=opos, defects=defs,
                    note=str(d.get("note") or "")[:300],
                    normal_cube_available=bool(self.a.have_normal_cube), positions_note=POSITIONS_NOTE)

    # ---------------------------------------------------------- 정답 라벨 (사람, 모델 박스 없이)
    def recent(self, n=40):
        d = self.store.dir
        names = sorted((f[:-4] for f in os.listdir(os.path.join(d, "images")) if f.endswith(".jpg")), reverse=True)[:n]
        return [dict(name=x, labeled=os.path.exists(os.path.join(d, "labels", x + ".txt"))) for x in names]

    def open_label(self, name):
        if not NAME_RE.match(name or ""):
            raise ValueError("잘못된 이름")
        d = self.store.dir
        ip = os.path.join(d, "images", name + ".jpg")
        img = cv2.imread(ip) if os.path.isfile(ip) and os.path.getsize(ip) > 0 else None
        if img is None:
            raise ValueError("사진 없음: %s" % name)
        if os.path.exists(os.path.join(d, "labels", name + ".txt")):
            raise ValueError("이미 정답 라벨이 있음 (덮어쓰지 않음)")
        model_n, scene = 0, {}
        try:
            with io.open(os.path.join(d, "meta", name + ".json"), encoding="utf-8") as f:
                m = json.load(f)
            model_n = len(m.get("model_predictions") or [])
            scene = dict(normal_objects=m.get("normal_objects"), defects=m.get("defects"))
        except (IOError, ValueError):
            pass
        classes = list(self.store.model["classes"])
        return self.snaps.put(img, [], dict(dest=d, scene_record=scene), prefill=False, model_n=model_n,
                              mode="%s 정답 라벨 (%s)" % (self.store.split, name),
                              saver=lambda s, boxes, extra: LE.save_labels_existing(
                                  d, name, s["img"].shape, boxes, classes,
                                  dict((k, v) for k, v in extra.items() if k not in ("dest", "fail_type"))))

    def route(self, method, path, body):
        js = lambda o, code=200: (code, "application/json; charset=utf-8", json.dumps(o, ensure_ascii=False).encode("utf-8"))
        if method == "GET" and path == "/api/state":
            self.last_view = time.time()
            with web.cond:
                stats, log = dict(web.stats), list(web.lines)
            c, total, nb = self.store.counts()
            return js(dict(stats=stats, log=log, conditions=CONDITIONS, positions=POSITIONS, objects=self.objects(),
                           defects=DEFECTS, counts=c, total=total, bursts=nb, split=self.store.split,
                           dataset=self.store.dataset, session=self.store.session, dir=self.store.dir, pose=self.pose,
                           pose_age=round(time.time() - self.pose["t"]) if self.pose.get("t") else None))
        if method == "GET" and path == "/api/recent":
            return js(dict(items=self.recent()))
        if method == "POST" and path == "/api/label":
            try:
                sid = self.open_label(json.loads(body.decode("utf-8") or "{}").get("name"))
            except ValueError as e:
                return js(dict(error=str(e)), 400)
            return js(dict(ok=True, sid=sid))
        if path.startswith("/edit/"):
            return LE.handle(method, path, body, self.snaps, list(self.store.model["classes"]), self.store.dir,
                             lambda b: "unused", lambda s: dict(s["extra"]), None)
        if method == "POST" and path in ("/api/save", "/api/burst"):
            try:
                d = json.loads(body.decode("utf-8") or "{}")
                info = self.clean_info(d)
            except Exception as e:
                return js(dict(error=str(e)), 400)
            n = max(3, min(30, int(d.get("n") or 10)))
            with self.lock:
                if self.req is not None:
                    return js(dict(error="저장 중"), 409)
                self.done.clear()
                self.req = dict(kind=path[5:], info=info, force=bool(d.get("force")), n=n)
            if not self.done.wait(30.0):
                return js(dict(error="시간 초과"), 504)
            r = self.result
            return js(r, 400 if r.get("error") else 200)
        return None


def handle_request(app, req, cap, det, last):
    """메인 스레드 (카메라 · TensorRT) 에서 저장 처리"""
    st = app.store
    img, dets = last
    if img is None:
        return dict(error="카메라 프레임 없음")
    now = app.reader.read() if app.reader else None
    app.pose = pose_status(now, app.look)
    app.pose["t"] = time.time()
    info = dict(req["info"], pose=app.pose, look=app.look)
    warn = None
    if app.pose["ok"] is False:
        return dict(error="팔이 LOOK 자세가 아님 (%s). 테스트셋은 LOOK 자세에서만 찍습니다" % app.pose["text"])
    if app.pose["ok"] is None:
        warn = "서보 각도를 읽지 못해 LOOK 확인 불가 (meta 에 기록)"
    why = st.check_dup(img, req["force"])
    if why:
        return dict(error=why)
    if req["kind"] == "save":
        name = st.save_one(img, Vi.draw(img, dets), dets, info)
        print("[저장] %s  (%s, 모델 검출 %d 개)" % (name, info["condition"], len(dets)))
        if info["condition"] == "background" and dets:
            w2 = "배경으로 저장했지만 모델이 %d 개를 검출함 (%s) - 정말 물체가 없으면 그대로 두세요" % (
                len(dets), ", ".join(d.name for d in dets))
            warn = w2 if warn is None else warn + " / " + w2
        return dict(ok=True, name=name, warn=warn)
    for _ in range(4):                                      # 버퍼에 쌓인 오래된 프레임 버리기
        cap.grab()
    frames, t0 = [], time.time()
    while len(frames) < req["n"] and time.time() - t0 < 15.0:
        ok, f = cap.read()                                  # 버리지 않고 연속 프레임
        if not ok or f is None:
            continue
        frames.append((f, det.detect(f), time.time()))
    if len(frames) < req["n"]:
        return dict(error="프레임을 %d 장만 받음" % len(frames))
    name = st.save_burst(frames, info)
    print("[연속 저장] %s  %d 장, %.1f 초" % (name, len(frames), frames[-1][2] - frames[0][2]))
    return dict(ok=True, name=name, warn=warn)


web = None


def main():
    global web
    ap = argparse.ArgumentParser(description="LOOK 자세 테스트셋 / 검증셋 촬영 (팔 안 움직임)")
    ap.add_argument("--split", choices=("test", "val"), default="test")
    ap.add_argument("--dataset", default="look_v1", help="데이터셋 버전 폴더 (영문 · 숫자 · _ · -)")
    ap.add_argument("--root", default=DATA_ROOT)
    ap.add_argument("--port", type=int, default=8092)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--conf", type=float, default=0.5, help="화면 표시용 검출 임계값 (run_command 기본과 같음)")
    ap.add_argument("--engine", default=None)
    ap.add_argument("--yaml", default=None)
    ap.add_argument("--cam", type=int, default=0)
    ap.add_argument("--no-pose-check", action="store_true", help="서보 각도를 읽지 않음")
    ap.add_argument("--pose-interval", type=float, default=5.0,
                    help="화면을 보는 동안 자세 표시를 다시 읽는 간격 (초, 최소 2). 0 이면 저장할 때만 읽음")
    ap.add_argument("--have-normal-cube", action="store_true", help="정상 원목 큐브 실물이 있을 때")
    a = ap.parse_args()
    if not NAME_RE.match(a.dataset):
        sys.exit("--dataset 은 영문 · 숫자 · _ · - 만")

    look = read_look()
    reader = PoseReader(not a.no_pose_check)
    det = Vi.make_detector("yolo", a.conf, engine=a.engine, yaml_path=a.yaml)
    model = dict(engine=a.engine or Vi.YOLO_ENGINE, yaml=a.yaml or Vi.YOLO_YAML, conf=a.conf, classes=list(det.names))
    store = Store(a.root, a.split, a.dataset, model)
    app = App(a, store, look, reader)
    app.pose = pose_status(reader.read(), look)
    app.pose["t"] = time.time()
    if a.pose_interval > 0 and reader.dev is not None:
        threading.Thread(target=pose_poller, args=(app, max(2.0, a.pose_interval)), daemon=True).start()
    LE.assert_eval_dest(store.dir)                     # 평가용 폴더만 (학습 데이터 폴더와 분리)
    web = WebView(a.port, a.host, "LOOK 테스트셋 촬영", page=PAGE.replace("__EDITOR__", LE.EDITOR_HTML), route=app.route)
    sys.stdout = TeeStdout(web, sys.__stdout__)
    print("웹: http://<젯슨IP>:%d   저장: %s   세션 %s" % (a.port, store.dir, store.session))
    print("자세: %s%s" % (app.pose["text"], "" if reader.dev else "  (%s)" % reader.err))
    if not a.have_normal_cube:
        print("정상 원목 큐브: 실물 없음으로 기록 (이 테스트셋에는 정상 큐브가 빠짐)")
    cap = Vi.open_camera(a.cam)
    last = (None, [])
    n, t0, fps = 0, time.time(), 0.0
    try:
        while True:
            req = app.req
            if req is not None:
                try:
                    app.result = handle_request(app, req, cap, det, last)
                except Exception as e:
                    app.result = dict(error="%s: %s" % (type(e).__name__, e))
                    print("[오류] 저장 실패: %s" % app.result["error"])
                finally:
                    with app.lock:
                        app.req = None
                    app.done.set()
                continue
            img = Vi.fresh_frame(cap, 0)
            if img is None:
                continue
            dets = det.detect(img)
            last = (img, dets)
            n += 1
            if time.time() - t0 >= 2.0:
                fps, n, t0 = n / (time.time() - t0), 0, time.time()
            web.update(Vi.draw(img, dets), [("모델", os.path.basename(model["engine"])), ("표시 임계값", a.conf),
                                            ("검출", ", ".join("%s %.2f" % (d.name, d.conf) for d in dets) or "-"),
                                            ("화면 FPS (검출 포함)", "%.1f" % fps)])
    except KeyboardInterrupt:
        print("종료")
    finally:
        cap.release()
        det.close()
        sys.stdout = sys.__stdout__
        web.close()


if __name__ == "__main__":
    main()
