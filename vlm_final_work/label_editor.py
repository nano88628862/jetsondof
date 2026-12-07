# -*- coding: utf-8 -*-
"""웹 박스 검수 편집기 - 공용 모듈 (Python 3.6)

쓰는 곳 (저장 경로는 용도별로 강제 분리: assert_train_dest / assert_eval_dest)
  - capture_web.py  재학습 모드  : [현재 화면 고정] 또는 저장된 사진 [검수]  -> retrain_data (학습용, 새 사본으로 저장)
  - testset_web.py  테스트/검증셋: 저장한 원본 사진에 사람이 직접 정답 박스  -> ~/project/datasets/<버전>/<test|val>/labels
                                   (모델 박스를 미리 채우지 않음 = YOLO 판단을 정답으로 옮기지 않음)
흐름: 서버가 사진 + (선택) 미리 채울 박스를 Snapshots 에 넣음 -> 브라우저 편집기에서 박스마다 클래스 지정 · 삭제 · 추가 ·
      이동 · 크기 조절 · '확인' -> 모든 박스가 '확인' 상태일 때만 saver 호출
저장 규칙
  - 원본 이미지는 그리기 없이 저장, 같은 이름이 있으면 덮어쓰지 않고 새 이름 (O_EXCL)
  - 라벨은 클래스 '이름' -> 모델 클래스 순서(id) 로 변환 (모델 yaml 과 같은 순서)
  - 박스 0개 = 배경. '물체 없음 확인' 체크가 있어야 저장되고, 모델이 무언가 검출했던 장면이면 그 사실을 meta 에 남긴다
  - meta/<이름>.json 에 모델 원래 검출 · 편집 결과 · 박스별 출처(model/user) · 불량 세부 종류 · 검수 여부 기록
"""
import datetime
import io
import json
import os
import threading
import time

import cv2

DEFECT_CLASS = "defective item"
# 불량 세부 종류 -> 물리적 종류 (YOLO 7클래스와 따로 관리)
DEFECT_TYPES = {"missing_cap": "vita", "damaged_label": "vita", "dented_ball": "ball",
                "stained_cube": "cube", "dented_cup": "cup", "unknown": None}
VISIBILITY = ("visible", "partial", "hidden", "unknown")      # 결함이 영상에서 보이는 정도
FAIL_TYPES = ("", "misclass", "missed", "false_positive", "duplicate", "low_conf", "other")


class Snapshots(object):
    """고정한 프레임 보관 (최근 n 개). 검출은 호출하는 쪽(카메라 · TensorRT 를 가진 메인 스레드)이 해서 넣는다"""

    def __init__(self, n=8):
        self.n, self.items, self.lock, self.seq = n, {}, threading.Lock(), 0

    def put(self, img, dets, extra=None, saver=None, prefill=True, mode="", model_n=None):
        """saver(snap, boxes, req) -> (이름, 박스 수). None 이면 handle 의 기본(학습용 새 사본 save_reviewed).
        prefill=False 면 편집기에 박스를 미리 채우지 않음 (평가용 정답: 사람이 처음부터).
        model_n: 모델이 이 장면에서 검출한 개수 (배경 저장 경고용, 기본 len(dets))"""
        with self.lock:
            self.seq += 1
            sid = "%d_%d" % (int(time.time()), self.seq)
            self.items[sid] = dict(img=img.copy(), dets=dets, t=time.time(), extra=extra or {}, saver=saver,
                                   prefill=prefill, mode=mode, model_n=len(dets) if model_n is None else model_n)
            for k in sorted(self.items, key=lambda k: self.items[k]["t"])[:-self.n]:
                del self.items[k]
            return sid

    def get(self, sid):
        with self.lock:
            return self.items.get(sid)


def _excl_write(path, data):
    """이미 있으면 FileExistsError (덮어쓰기 방지)"""
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o664)
    with os.fdopen(fd, "wb") as f:
        f.write(data)


# ---------------------------------------------------------------- 저장 경로 분리 (학습용 / 평가용)
# 테스트 · 검증셋은 여기 아래 <버전>/<test|val>. (시험용으로만 환경변수 EVAL_DATA_ROOT 로 바꿀 수 있음)
EVAL_ROOT = os.path.realpath(os.path.expanduser(os.environ.get("EVAL_DATA_ROOT") or "~/project/datasets"))
EVAL_SPLITS = ("test", "val")


def _real(p):
    return os.path.realpath(os.path.abspath(os.path.expanduser(p)))


def assert_train_dest(root):
    """학습용 저장 경로 검사: 평가 데이터 폴더(~/project/datasets) 안이면 거부"""
    r = _real(root)
    if r == EVAL_ROOT or r.startswith(EVAL_ROOT + os.sep):
        raise ValueError("학습용 데이터를 평가 데이터 폴더에 저장할 수 없음: %s" % r)
    return r


def assert_eval_dest(split_dir):
    """평가용 저장 경로 검사: ~/project/datasets/<버전>/<test|val> 만 허용"""
    r = _real(split_dir)
    rel = os.path.relpath(r, EVAL_ROOT).split(os.sep)
    if rel[0] == ".." or len(rel) != 2 or rel[1] not in EVAL_SPLITS:
        raise ValueError("평가용 데이터는 %s/<버전>/<test|val> 에만 저장: %s" % (EVAL_ROOT, r))
    return r


def unique_name(root, prefix):
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    base = "%s_%s" % (prefix, stamp)
    name, k = base, 1
    while os.path.exists(os.path.join(root, "images", name + ".jpg")):
        name, k = "%s_%d" % (base, k), k + 1
    return name


def validate_boxes(boxes, classes, W, H, background_ok):
    """편집 결과 검사. 반환 (정리된 박스 목록, 오류 목록)"""
    errs, out = [], []
    if not isinstance(boxes, list):
        return [], ["boxes 가 목록이 아님"]
    for i, b in enumerate(boxes):
        try:
            x1, y1, x2, y2 = [float(b[k]) for k in ("x1", "y1", "x2", "y2")]
        except Exception:
            errs.append("박스 %d: 좌표 없음" % (i + 1))
            continue
        x1, x2 = sorted((min(max(x1, 0.0), W), min(max(x2, 0.0), W)))
        y1, y2 = sorted((min(max(y1, 0.0), H), min(max(y2, 0.0), H)))
        if x2 - x1 < 4 or y2 - y1 < 4:
            errs.append("박스 %d: 너무 작음 (%.0fx%.0f px)" % (i + 1, x2 - x1, y2 - y1))
            continue
        c = b.get("cls")
        if c not in classes:
            errs.append("박스 %d: 클래스 없음/잘못됨 (%r)" % (i + 1, c))
            continue
        if b.get("state") != "ok":
            errs.append("박스 %d (%s): 아직 '확인' 안 됨" % (i + 1, c))
            continue
        d = dict(x1=round(x1, 1), y1=round(y1, 1), x2=round(x2, 1), y2=round(y2, 1), cls=c,
                 src=b.get("src", "user"), orig_cls=b.get("orig_cls"), conf=b.get("conf"),
                 edited=bool(b.get("edited")))
        if c == DEFECT_CLASS:
            dt = b.get("defect_type") or "unknown"
            vis = b.get("visibility") or "unknown"
            if dt not in DEFECT_TYPES or vis not in VISIBILITY:
                errs.append("박스 %d: 불량 세부 종류/보임 값 잘못됨" % (i + 1))
                continue
            d.update(defect_type=dt, physical_class=DEFECT_TYPES[dt], visibility=vis, quality="defective")
        else:
            d.update(defect_type=None, physical_class=c, quality="normal")
        out.append(d)
    if not boxes and not background_ok:
        errs.append("박스가 0개입니다. 물체가 정말 없으면 '물체 없음(배경) 확인' 을 체크하세요")
    return out, errs


def save_reviewed(root, prefix, img, boxes, classes, model_dets, extra_meta):
    """학습용: 검수 끝난 결과를 새 사본으로 저장. 반환 이름.  boxes 는 validate_boxes 결과"""
    assert_train_dest(root)
    for sub in ("images", "labels", "preview", "meta"):
        d = os.path.join(root, sub)
        if not os.path.isdir(d):
            os.makedirs(d)
    H, W = img.shape[:2]
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not ok:
        raise RuntimeError("JPEG 인코딩 실패")
    for _ in range(5):
        name = unique_name(root, prefix)
        try:
            _excl_write(os.path.join(root, "images", name + ".jpg"), buf.tobytes())
            break
        except FileExistsError:
            continue
    else:
        raise RuntimeError("파일 이름을 만들 수 없음")
    lines = ["%d %.6f %.6f %.6f %.6f" % (classes.index(b["cls"]), (b["x1"] + b["x2"]) / 2 / W,
                                         (b["y1"] + b["y2"]) / 2 / H, (b["x2"] - b["x1"]) / W,
                                         (b["y2"] - b["y1"]) / H) for b in boxes]
    _excl_write(os.path.join(root, "labels", name + ".txt"), ("\n".join(lines) + ("\n" if lines else "")).encode())
    vis = img.copy()
    for b in boxes:
        p1, p2 = (int(b["x1"]), int(b["y1"])), (int(b["x2"]), int(b["y2"]))
        col = (0, 200, 255) if b["src"] == "user" or b["edited"] else (0, 220, 0)
        cv2.rectangle(vis, p1, p2, col, 2)
        t = b["cls"] + (":" + b["defect_type"] if b.get("defect_type") else "")
        cv2.putText(vis, t, (p1[0], max(14, p1[1] - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
    if not boxes:
        cv2.putText(vis, "BACKGROUND (checked by user)", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    cv2.imwrite(os.path.join(root, "preview", name + ".jpg"), vis, [cv2.IMWRITE_JPEG_QUALITY, 80])
    meta = dict(name=name, image=name + ".jpg", width=W, height=H, reviewed=True, review_tool="label_editor",
                saved_at=datetime.datetime.now().isoformat(), classes=list(classes), boxes=boxes,
                background=not boxes, model_dets=model_dets,
                model_dets_note="모델 예측 (정답 아님). conf>=0.25 로 다시 검출한 결과")
    meta.update(extra_meta or {})
    _excl_write(os.path.join(root, "meta", name + ".json"),
                json.dumps(meta, ensure_ascii=False, indent=1).encode("utf-8"))
    cf = os.path.join(root, "classes.txt")
    with io.open(cf, "w", encoding="utf-8") as f:           # 클래스 id 순서 (모델 yaml 과 같음)
        f.write("\n".join(classes) + "\n")
    return name, len(lines)


def yolo_lines(boxes, classes, W, H):
    return ["%d %.6f %.6f %.6f %.6f" % (classes.index(b["cls"]), (b["x1"] + b["x2"]) / 2 / W, (b["y1"] + b["y2"]) / 2 / H,
                                        (b["x2"] - b["x1"]) / W, (b["y2"] - b["y1"]) / H) for b in boxes]


def save_labels_existing(split_dir, name, img_shape, boxes, classes, extra_meta):
    """평가용: 이미 저장된 원본 사진 <split_dir>/images/<name>.jpg 에 사람이 만든 정답 라벨을 붙인다.
    사진은 건드리지 않음. labels/<name>.txt + labels_meta/<name>.json (이미 있으면 덮어쓰지 않고 오류)"""
    d = assert_eval_dest(split_dir)
    if not os.path.isfile(os.path.join(d, "images", name + ".jpg")):
        raise ValueError("원본 사진 없음: %s" % name)
    H, W = img_shape[:2]
    for sub in ("labels", "labels_meta"):
        p = os.path.join(d, sub)
        if not os.path.isdir(p):
            os.makedirs(p)
    lines = yolo_lines(boxes, classes, W, H)
    lp = os.path.join(d, "labels", name + ".txt")
    if os.path.exists(lp):
        raise FileExistsError("이미 정답 라벨이 있음 (덮어쓰지 않음): %s" % lp)
    _excl_write(lp, ("\n".join(lines) + ("\n" if lines else "")).encode())
    meta = dict(image=name + ".jpg", objects=boxes, background=not boxes, source="web_editor",
                label_status="human_labeled", prefilled_from_model=False, classes=list(classes),
                saved_at=datetime.datetime.now().isoformat())
    meta.update(extra_meta or {})
    _excl_write(os.path.join(d, "labels_meta", name + ".json"), json.dumps(meta, ensure_ascii=False, indent=1).encode("utf-8"))
    return name, len(lines)


def read_yolo_labels(label_path, names_src, classes, W, H):
    """저장된 YOLO 라벨 -> 편집기에 미리 채울 박스. names_src 는 그 폴더의 classes.txt 순서.
    이름이 모델 클래스에 없으면 (예: 예전 'defective') 비슷한 이름으로 바꾸고 orig_cls 에 원래 이름을 남긴다"""
    alias = {"defective": "defective item", "aa_battery": "battery", "box": "cube", "mini_paper_cup": "paper cup",
             "ping_pong_ball": "table tennis ball", "vita500_capped": "Vita 500"}
    out = []
    if not os.path.exists(label_path):
        return out
    for l in io.open(label_path, encoding="utf-8"):
        p = l.split()
        if len(p) != 5:
            continue
        try:
            cid = int(p[0])
            cx, cy, w, h = [float(v) for v in p[1:]]
        except ValueError:
            continue
        orig = names_src[cid] if 0 <= cid < len(names_src) else "id%d" % cid
        cls = orig if orig in classes else alias.get(orig, classes[0])
        out.append(dict(cls=cls, orig_cls=orig, conf=None, x1=round((cx - w / 2) * W, 1), y1=round((cy - h / 2) * H, 1),
                        x2=round((cx + w / 2) * W, 1), y2=round((cy + h / 2) * H, 1)))
    return out


def dets_to_json(dets):
    return [dict(cls=d.name, conf=round(float(d.conf), 3), x1=round(d.box[0], 1), y1=round(d.box[1], 1),
                 x2=round(d.box[2], 1), y2=round(d.box[3], 1)) for d in dets]


# ---------------------------------------------------------------- 브라우저 편집기 (capture_web PAGE 에 끼워 넣음)
EDITOR_HTML = r"""
<style>
#ed{position:fixed;inset:0;background:rgba(0,0,0,.92);display:none;z-index:50;overflow:auto}
#ed .wrap{display:flex;flex-wrap:wrap;gap:12px;padding:12px;max-width:1200px;margin:0 auto}
#ecv{max-width:100%;width:640px;touch-action:none;border:1px solid #444;cursor:crosshair;background:#000}
#eside{flex:1 1 360px;min-width:0;display:flex;flex-direction:column;gap:8px}
#elist .b{border:1px solid #333;border-radius:6px;padding:6px;margin-bottom:6px;font-size:13px}
#elist .b.sel{border-color:#2a7de1}#elist .b.pend{background:#2a2410}
#elist .b .h{display:flex;gap:6px;align-items:center;flex-wrap:wrap}
.sw{display:inline-block;width:12px;height:12px;border-radius:2px}
#emsg{color:#e44;white-space:pre-wrap}
</style>
<div id="ed"><div class="wrap">
 <div><canvas id="ecv" width="640" height="480"></canvas>
  <div><small>빈 곳 드래그 = 새 박스 · 박스 클릭 = 선택 · 안쪽 드래그 = 이동 · 모서리 드래그 = 크기 · Delete 키 = 삭제<br>
  초록 = 확인됨 · 노랑 점선 = 아직 확인 안 함 (모델 박스) · 주황 = 직접 추가/수정</small></div></div>
 <div id="eside">
  <div class="row"><b>박스 검수</b><span id="einfo"></span></div>
  <div class="row"><label>새 박스 클래스</label><select id="enew"></select></div>
  <div class="row"><button id="eallok">모델 박스 모두 맞음 (확인)</button><button id="edelpend">미확인 박스 모두 삭제</button></div>
  <div id="elist"></div>
  <div class="row"><label><input type="checkbox" id="ebg"> 이 사진에는 물체가 하나도 없습니다 (배경)</label></div>
  <div class="row"><label>실패 유형</label><select id="efail">
   <option value="">(없음)</option><option value="misclass">오분류</option><option value="missed">미검출</option>
   <option value="false_positive">배경 오검출</option><option value="duplicate">중복 검출</option>
   <option value="low_conf">낮은 conf</option><option value="other">기타</option></select></div>
  <div class="row"><label>메모</label><input type="text" id="enote" style="width:220px"></div>
  <div id="emsg"></div>
  <div class="row"><button id="esave" style="background:#2a7de1;border-color:#2a7de1">검수 완료 · 저장</button><button id="ecancel">취소</button></div>
 </div></div></div>
<script>
(function(){
const DEF='defective item';
const DT=[['unknown','(모름)'],['missing_cap','뚜껑 없는 비타500'],['damaged_label','라벨 손상 비타500'],['dented_ball','찌그러진 탁구공'],['stained_cube','얼룩 큐브'],['dented_cup','찌그러진 종이컵']];
const VIS=[['visible','결함 보임'],['partial','일부 보임'],['hidden','안 보임'],['unknown','모름']];
let S=null,B=[],sel=-1,drag=null,img=new Image(),onSaved=null;
const cv=document.getElementById('ecv'),cx=cv.getContext('2d');
const COL=['#e6194b','#3cb44b','#4363d8','#f58231','#911eb4','#42d4f4','#f032e6','#bfef45'];
function col(c){return COL[Math.max(0,S.classes.indexOf(c))%COL.length]}
function esc(s){return String(s).replace(/[&<>"]/g,m=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[m]))}
window.openEditor=async function(sid,saved){onSaved=saved;
 const r=await (await fetch('/edit/snap/'+sid)).json();if(r.error){alert(r.error);return}
 S=r;S.sid=sid;B=r.dets.map(d=>({x1:d.x1,y1:d.y1,x2:d.x2,y2:d.y2,cls:d.cls,orig_cls:d.cls,conf:d.conf,src:'model',state:'pending',edited:false,defect_type:'unknown',visibility:'unknown'}));
 sel=-1;cv.width=r.W;cv.height=r.H;
 document.getElementById('enew').innerHTML=r.classes.map(c=>'<option>'+esc(c)+'</option>').join('');
 if(r.default_cls)document.getElementById('enew').value=r.default_cls;
 document.getElementById('ebg').checked=false;document.getElementById('enote').value='';document.getElementById('efail').value='';
 document.getElementById('emsg').textContent='';
 document.getElementById('einfo').innerHTML='<small>'+(r.mode?esc(r.mode)+' · ':'')+(r.prefill?'미리 채운 박스 '+r.dets.length+'개':'박스 없이 직접 라벨링 (모델 결과 숨김)')+' · 저장: '+esc(r.dest)+'</small>';
 document.getElementById('eallok').style.display=document.getElementById('edelpend').style.display=r.prefill?'':'none';
 img.onload=draw;img.src='/edit/frame/'+sid+'.jpg';document.getElementById('ed').style.display='block';list()};
function close(){document.getElementById('ed').style.display='none';S=null}
function draw(){if(!S)return;cx.drawImage(img,0,0);B.forEach((b,i)=>{
 const c=b.state!=='ok'?'#ffd400':(b.src==='user'||b.edited)?'#ff9a1f':'#2ecc40';
 cx.setLineDash(b.state!=='ok'?[6,4]:[]);cx.lineWidth=i===sel?3:2;cx.strokeStyle=c;cx.strokeRect(b.x1,b.y1,b.x2-b.x1,b.y2-b.y1);cx.setLineDash([]);
 const t=(i+1)+' '+b.cls+(b.cls===DEF&&b.defect_type!=='unknown'?':'+b.defect_type:'');cx.font='13px sans-serif';
 const w=cx.measureText(t).width+6;cx.fillStyle=c;cx.fillRect(b.x1,Math.max(0,b.y1-17),w,17);cx.fillStyle='#000';cx.fillText(t,b.x1+3,Math.max(13,b.y1-4));
 if(i===sel){cx.fillStyle='#fff';[[b.x1,b.y1],[b.x2,b.y1],[b.x1,b.y2],[b.x2,b.y2]].forEach(p=>cx.fillRect(p[0]-4,p[1]-4,8,8))}})}
function list(){const L=document.getElementById('elist');
 L.innerHTML=B.map((b,i)=>'<div class="b'+(i===sel?' sel':'')+(b.state!=='ok'?' pend':'')+'" data-i="'+i+'"><div class="h">'+
 '<b>'+(i+1)+'</b><span class="sw" style="background:'+col(b.cls)+'"></span>'+
 '<select data-k="cls">'+S.classes.map(c=>'<option'+(c===b.cls?' selected':'')+'>'+esc(c)+'</option>').join('')+'</select>'+
 (b.src==='model'?'<small>'+(b.conf!=null?'모델 ':'기존 라벨 ')+esc(b.orig_cls)+' '+(b.conf!=null?b.conf.toFixed(2):'')+'</small>':'<small>직접 추가</small>')+
 (b.state!=='ok'?'<button data-a="ok">확인</button>':'<small style="color:#3c3">확인됨</small>')+
 '<button data-a="del">삭제</button></div>'+
 (b.cls===DEF?'<div class="h"><select data-k="defect_type">'+DT.map(d=>'<option value="'+d[0]+'"'+(d[0]===b.defect_type?' selected':'')+'>'+d[1]+'</option>').join('')+
 '</select><select data-k="visibility">'+VIS.map(d=>'<option value="'+d[0]+'"'+(d[0]===b.visibility?' selected':'')+'>'+d[1]+'</option>').join('')+'</select></div>':'')+'</div>').join('')||'<small>박스 없음</small>';
 draw()}
document.getElementById('elist').addEventListener('click',e=>{const d=e.target.closest('.b');if(!d)return;const i=+d.dataset.i;
 if(e.target.dataset.a==='del'){B.splice(i,1);sel=-1;list();return}
 if(e.target.dataset.a==='ok'){B[i].state='ok';list();return}
 if(e.target.tagName!=='SELECT'&&sel!==i){sel=i;list()}});
document.getElementById('elist').addEventListener('change',e=>{const d=e.target.closest('.b');if(!d)return;const b=B[+d.dataset.i],k=e.target.dataset.k;
 b[k]=e.target.value;if(k==='cls'){b.edited=b.src==='model'&&b.cls!==b.orig_cls;b.state='ok'}list()});
function pt(e){const r=cv.getBoundingClientRect();return [(e.clientX-r.left)*cv.width/r.width,(e.clientY-r.top)*cv.height/r.height]}
function hit(p){const t=8*cv.width/cv.getBoundingClientRect().width;
 if(sel>=0){const b=B[sel];const cs={nw:[b.x1,b.y1],ne:[b.x2,b.y1],sw:[b.x1,b.y2],se:[b.x2,b.y2]};
  for(const k in cs)if(Math.abs(p[0]-cs[k][0])<t&&Math.abs(p[1]-cs[k][1])<t)return {i:sel,mode:k}}
 for(let i=B.length-1;i>=0;i--){const b=B[i];if(p[0]>=b.x1&&p[0]<=b.x2&&p[1]>=b.y1&&p[1]<=b.y2)return {i:i,mode:'move'}}return null}
cv.addEventListener('pointerdown',e=>{if(!S)return;cv.setPointerCapture(e.pointerId);const p=pt(e),h=hit(p);
 if(h){sel=h.i;drag={i:h.i,mode:h.mode,p0:p,b0:Object.assign({},B[h.i]),moved:false}}
 else{B.push({x1:p[0],y1:p[1],x2:p[0],y2:p[1],cls:document.getElementById('enew').value,orig_cls:null,conf:null,src:'user',state:'ok',edited:false,defect_type:'unknown',visibility:'unknown'});
  sel=B.length-1;drag={i:sel,mode:'se',p0:p,b0:Object.assign({},B[sel]),moved:true,isnew:true}}list()});
cv.addEventListener('pointermove',e=>{if(!drag)return;const p=pt(e),b=B[drag.i],o=drag.b0,dx=p[0]-drag.p0[0],dy=p[1]-drag.p0[1];
 if(Math.abs(dx)+Math.abs(dy)>2)drag.moved=true;
 if(drag.mode==='move'){b.x1=o.x1+dx;b.x2=o.x2+dx;b.y1=o.y1+dy;b.y2=o.y2+dy}
 else{if(drag.mode.includes('w'))b.x1=o.x1+dx;if(drag.mode.includes('e'))b.x2=o.x2+dx;if(drag.mode.includes('n'))b.y1=o.y1+dy;if(drag.mode.includes('s'))b.y2=o.y2+dy}
 draw()});
cv.addEventListener('pointerup',e=>{if(!drag)return;const b=B[drag.i];
 const x1=Math.min(b.x1,b.x2),x2=Math.max(b.x1,b.x2),y1=Math.min(b.y1,b.y2),y2=Math.max(b.y1,b.y2);Object.assign(b,{x1:Math.max(0,x1),x2:Math.min(cv.width,x2),y1:Math.max(0,y1),y2:Math.min(cv.height,y2)});
 if(drag.isnew&&(b.x2-b.x1<4||b.y2-b.y1<4)){B.splice(drag.i,1);sel=-1}
 else if(drag.moved&&!drag.isnew){if(b.src==='model')b.edited=true;b.state='ok'}
 drag=null;list()});
document.addEventListener('keydown',e=>{if(!S||e.target.tagName==='INPUT'||e.target.tagName==='SELECT')return;
 if((e.key==='Delete'||e.key==='Backspace')&&sel>=0){B.splice(sel,1);sel=-1;list();e.preventDefault()}});
document.getElementById('eallok').onclick=()=>{B.forEach(b=>{if(b.src==='model')b.state='ok'});list()};
document.getElementById('edelpend').onclick=()=>{B=B.filter(b=>b.state==='ok');sel=-1;list()};
document.getElementById('ecancel').onclick=close;
document.getElementById('esave').onclick=async()=>{const bg=document.getElementById('ebg').checked,m=document.getElementById('emsg');
 if(bg&&B.length)return m.textContent='배경으로 체크했는데 박스가 '+B.length+'개 있습니다. 박스를 지우거나 체크를 해제하세요';
 if(!B.length&&bg&&S.model_n&&!confirm('모델은 이 장면에서 물체 '+S.model_n+'개를 검출했습니다.\n정말 물체가 하나도 없는 배경입니까? (미검출 물체가 있으면 박스를 추가해야 합니다)'))return;
 const r=await (await fetch('/edit/save',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({sid:S.sid,boxes:B,background:bg,fail_type:document.getElementById('efail').value,note:document.getElementById('enote').value})})).json();
 if(r.error){m.textContent=r.error;return}close();if(onSaved)onSaved(r)};
})();
</script>
"""


def handle(route_method, path, body, snaps, classes, dest_root, prefix_fn, extra_meta_fn, cand_conf, default_cls=None):
    """편집기 HTTP 처리. 처리했으면 (code, ctype, bytes), 아니면 None"""
    js = lambda o, code=200: (code, "application/json; charset=utf-8", json.dumps(o, ensure_ascii=False).encode("utf-8"))
    if route_method == "GET" and path.startswith("/edit/frame/") and path.endswith(".jpg"):
        s = snaps.get(path[len("/edit/frame/"):-4])
        if s is None:
            return (404, "text/plain", b"not found")
        ok, buf = cv2.imencode(".jpg", s["img"], [cv2.IMWRITE_JPEG_QUALITY, 92])
        return (200, "image/jpeg", buf.tobytes())
    if route_method == "GET" and path.startswith("/edit/snap/"):
        sid = path[len("/edit/snap/"):]
        s = snaps.get(sid)
        if s is None:
            return js(dict(error="고정한 화면이 없음 (오래돼서 지워짐). 다시 고정하세요"), 404)
        H, W = s["img"].shape[:2]
        return js(dict(dets=s["dets"] if s["prefill"] else [], model_n=s["model_n"], classes=list(classes), W=W, H=H,
                       cand_conf=cand_conf, prefill=s["prefill"], mode=s["mode"],
                       dest=s["extra"].get("dest") or os.path.abspath(dest_root), default_cls=default_cls))
    if route_method == "POST" and path == "/edit/save":
        d = json.loads(body.decode("utf-8") or "{}")
        s = snaps.get(d.get("sid", ""))
        if s is None:
            return js(dict(error="고정한 화면이 없음. 다시 고정하세요"), 404)
        H, W = s["img"].shape[:2]
        boxes, errs = validate_boxes(d.get("boxes"), list(classes), W, H, bool(d.get("background")))
        if d.get("background") and d.get("boxes"):
            errs.append("배경으로 체크했는데 박스가 있음")
        if errs:
            return js(dict(error="\n".join(errs)), 400)
        fail = d.get("fail_type") or ""
        extra = dict(extra_meta_fn(s) or {})
        extra.update(fail_type=fail if fail in FAIL_TYPES else "other", note=str(d.get("note") or "")[:300],
                     captured_at=datetime.datetime.fromtimestamp(s["t"]).isoformat(),
                     background_but_model_detected=bool(not boxes and s["model_n"]))
        try:
            if s["saver"] is not None:
                name, n = s["saver"](s, boxes, extra)
                where = s["extra"].get("dest", "")
            else:
                name, n = save_reviewed(dest_root, prefix_fn(boxes), s["img"], boxes, list(classes), s["dets"], extra)
                where = dest_root
        except (ValueError, OSError) as e:
            return js(dict(error="저장 거부: %s" % e), 400)
        print("[검수 저장] %s/%s  박스 %d 개%s" % (where, name, n, " (배경)" if not boxes else ""))
        return js(dict(ok=True, name=name, boxes=n))
    return None
