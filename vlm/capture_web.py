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

V = AC.V
SUBS = {"images": ".jpg", "white": ".jpg", "fg": ".png", "crops": ".png", "masks": ".png",
        "labels": ".txt", "labels_seg": ".txt", "meta": ".json", "preview": ".jpg"}
# 재학습 데이터 (오검출 바로잡기): 현재 화면 + YOLO 라벨. 박스 클래스는 사용자가 고른 '정답 클래스'로 바꿔 저장.
# '배경' 을 고르면 라벨 파일이 빈 채로 저장된다 (물체 없는 장면 = 오검출 억제용 음성 샘플)
RETRAIN_OUT = "retrain_data"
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
</style></head><body>
<header><b>__TITLE__</b><span id="conn"></span></header>
<main>
<div class="col" id="left">
  <div class="card"><img id="v" src="/stream" alt="카메라"></div>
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
    <div class="row"><label>정답 클래스</label><select id="rcls"><option value="">(사용 안 함)</option></select>
      <button id="snap">현재 화면 저장</button></div>
    <small>오검출되는 정상 물체를 놓고 정답 클래스를 고르면, 화면의 노란 박스가 그 클래스로 바뀌어 보입니다.
      모든 물체에 노란 박스가 있을 때 [현재 화면 저장] (한 장면에 한 클래스만). 물체를 돌리거나 옮겨 가며 여러 장.
      '배경' = 물체 없는 장면 (라벨 없음). 저장 폴더: retrain_data</small>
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
<div id="zoom"><img><div></div></div>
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
 $('#snap').disabled=r.busy||!r.rcls;$('#rcount').innerHTML='<small>retrain_data '+r.rcount+'장</small>';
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
 z.querySelector('div').textContent=e.target.dataset.n;z.style.display='flex'}});
$('#zoom').onclick=()=>{$('#zoom').style.display='none'};
$('#out').addEventListener('change',()=>{gver=-1});
$('#gout').addEventListener('change',()=>{gver=-1});
$('#rcls').addEventListener('change',async e=>{const r=await api('/api/settings',{rcls:e.target.value});if(r.error)alert(r.error)});
$('#snap').onclick=async()=>{const r=await api('/api/snap',{});if(r.error)return alert(r.error);
 $('#gout').value='retrain_data';gver=-1};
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

    def rcount(self):
        d = os.path.join(RETRAIN_OUT, "images")
        return len([f for f in os.listdir(d) if f.endswith(".jpg")]) if os.path.isdir(d) else 0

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
                           classes=self.classes, rcls=self.rcls, rcount=self.rcount()))
        if method == "POST" and p == "/api/settings" and "rcls" in body.decode("utf-8"):
            d = json.loads(body.decode("utf-8") or "{}")
            c = d.get("rcls") or ""
            if c and c != BACKGROUND and c not in self.classes:
                return js(dict(error="알 수 없는 클래스: %r" % c), 400)
            self.rcls = c
            print("[재학습] 정답 클래스: %s" % ({"": "사용 안 함", BACKGROUND: "배경 (라벨 없음)"}.get(c, c)))
            return js(dict(ok=True))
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
    if app.rcls:                                  # 재학습 모드: 저장될 라벨을 노란색으로 미리 보여 줌
        vis = img.copy()
        draw_relabel(vis, dets, app.rcls)
        return vis, [("상태", "재학습 데이터 모드"), ("정답 클래스", app.rcls if app.rcls != BACKGROUND else "배경"),
                     ("박스 수", "%d 개 (모든 물체에 박스가 있는지 확인)" % (0 if app.rcls == BACKGROUND else len(dets))),
                     ("모델 원래 판정", ", ".join("%s %.2f" % (d.name, d.conf) for d in dets) or "-")]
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


def save_snap(app, cls):
    """현재 화면을 retrain_data 에 저장. 박스는 모두 cls 로 (배경이면 라벨 없음). 반환: (이름, 박스 수)"""
    import datetime
    img, dets = app.last
    if img is None:
        raise RuntimeError("프레임 없음")
    for sub in ("images", "labels", "preview"):
        os.makedirs(os.path.join(RETRAIN_OUT, sub), exist_ok=True)
    H, W = img.shape[:2]
    tag = "background" if cls == BACKGROUND else AC._safe(cls)
    name = "%s_%s" % (tag, datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3])
    lines = []
    if cls != BACKGROUND:
        cid = app.classes.index(cls)
        for d in dets:
            x1, y1, x2, y2 = [min(max(float(v), 0.0), lim) for v, lim in zip(d.box, (W, H, W, H))]
            lines.append("%d %.6f %.6f %.6f %.6f" % (cid, (x1 + x2) / 2 / W, (y1 + y2) / 2 / H, (x2 - x1) / W, (y2 - y1) / H))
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
    ap.set_defaults(out="dataset_defective", label="defective", R=PRESETS["far"]["R"])
    a = ap.parse_args()
    a.user_views = a.views                 # --views 를 직접 주면 설정보다 우선

    Hm = np.load(a.homography) if os.path.exists(a.homography) else None
    if Hm is None:
        print("[주의] %s 없음 -> 권장 구역 표시 · 위치 판정 없이 동작" % a.homography)
    app = App(a, Hm)
    title = "DOFBOT 촬영"
    web = WebView(a.port, a.host, title, page=PAGE.replace("__LABEL__", a.label or "").replace("__OUT__", a.out),
                  route=app.route)
    sys.stdout = DropFilter(TeeStdout(web, sys.__stdout__), app.writers)   # 걸러진 줄이 터미널 · 웹 로그 양쪽에
    print("웹 UI: http://<젯슨IP>:%d" % a.port)

    det = Vi.make_detector("yolo" if a.det == "auto" else a.det, a.conf, a.model_dir, a.yolo_dir, a.onnx, a.names,
                           engine=a.engine, yaml_path=a.yaml)
    a.det = det.kind
    app.classes = list(det.names)
    print("검출기: %s (%d 클래스)" % (a.det, len(det.names)))
    cap = Vi.open_camera(a.cam, V.IMG_W, V.IMG_H)
    V.IMG_W, V.IMG_H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    mover = AC.Mover(a.dry, a.grip)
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

    print("준비 완료. 브라우저에서 물체 위치를 맞추고 [촬영]")
    try:
        while True:
            req = app.take()
            if req is None:
                vis, st = live_frame(app, cap, det, mover)
                if vis is not None:
                    web.update(vis, st)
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
