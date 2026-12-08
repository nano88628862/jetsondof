# -*- coding: utf-8 -*-
"""P5 VLM Inspector - 검출된 물체 한 개의 종류 · 정상/불량 · 불량 유형을 VLM 으로 판정 (13주차 inspector.inspect 구조)

  흐름: YOLO 검출 -> P4 ROI 후보 -> bbox 로 '원본' 영상 crop (여유 포함) -> 노트북 planner_server /inspect
        (기존 Ollama 연결 재사용, 계획과 다른 프롬프트 · JSON 스키마) -> 검사 · 모순 차단 -> 규칙(OpenCV) 판단과 비교
  - VLM 은 좌표 · 관절 · 파지 값을 만들지 않는다. object_id 는 프로그램이 검출 순서로 붙인다
  - 연결 실패 · 시간 초과 · JSON 오류 · 잘못된 값 · 모순 -> 모두 unknown
  - 판정 결과는 YOLO 클래스 · bbox 를 덮어쓰지 않는다. 파지 프로파일은 검증된 매핑(KIND_PROFILE)으로만 고른다
  - L5 grasp_ok() 에서 post_image() (통신 + 구조화 출력) 를 그대로 재사용할 수 있게 나눠 둠
"""
import base64
import json
import os
import time

import cv2
import numpy as np

PLANNER_URL = os.environ.get("PLANNER_URL", "http://127.0.0.1:8765")
TIMEOUT = float(os.environ.get("INSPECT_TIMEOUT", "10"))     # 한 물체 최대 대기. 2026-12-08: 60 -> 10 (p95 6 s, 초과 = unknown)
HERE = os.path.dirname(os.path.abspath(__file__))
LOG_FILE = os.path.join(HERE, "log", "inspect_runs.jsonl")

PHYSICAL = ("Vita 500", "battery", "cube", "eraser", "paper cup", "table tennis ball", "unknown")
QUALITY = ("normal", "defective", "unknown")
DEFECT_KINDS = ("none", "no_cap_vita", "label_damage_vita", "dent_ball", "dent_cup", "stain_cube", "unknown")
KIND_CLASS = {"no_cap_vita": "Vita 500", "label_damage_vita": "Vita 500", "dent_ball": "table tennis ball",
              "dent_cup": "paper cup", "stain_cube": "cube"}
# 예전 기록 이름 (testset_web.DEFECTS / retrain_raw meta) -> 표준 이름
LEGACY_KIND = {"missing_cap": "no_cap_vita", "damaged_label": "label_damage_vita", "dented_ball": "dent_ball",
               "dented_cup": "dent_cup", "stained_cube": "stain_cube", "unknown": "unknown"}
# 표준 불량 -> 기존 파지 프로파일 이름. homography_move.params_for 가 짝 정상품(DEFECT_PARENT) 값을 물려받는다
KIND_PROFILE = {"no_cap_vita": "defective item:vita", "label_damage_vita": "defective item:vita",
                "dent_ball": "defective item:ball", "dent_cup": "defective item:cup", "stain_cube": "defective item:cube"}
RULE_CLASS = {"vita": "Vita 500", "ball": "table tennis ball", "cup": "paper cup", "cube": "cube"}   # = DEFECT_PARENT
UNVERIFIED_PROFILES = ("defective item:cube",)        # 실물 파지 미검증 (팀원 확인 전) -> 표시만
DEFECT_YOLO = ("defective item", "defective")
CROP_MARGIN = 0.25         # bbox 긴 변의 25 % 여유 (뚜껑 · 라벨 · 외곽선이 잘리지 않게)
CROP_MIN = 96              # crop 최소 한 변 (px)
CROP_MAX = 384             # 보낼 때 긴 변 최대 (px) - 전송 · 추론 시간 제한
STATE_WORDS = (u"불량", u"정상", u"찌그러", u"뚜껑", u"라벨", u"얼룩", u"손상", u"상태", u"검사")


# ---------------------------------------------------------------- crop · 통신
def crop(img, box, margin=CROP_MARGIN):
    """원본 프레임에서 bbox + 여유. 반환 (crop 영상, crop 박스). bbox 가 프레임 밖이면 ValueError (해상도 불일치 의심)"""
    H, W = img.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in box]
    if not (0 <= x1 < x2 <= W + 1 and 0 <= y1 < y2 <= H + 1):
        raise ValueError("bbox %s 가 프레임 %dx%d 밖 (해상도 불일치?)" % (list(box), W, H))
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    half = max(max(x2 - x1, y2 - y1) * (0.5 + margin), CROP_MIN / 2.0)
    a, b = int(max(0, cx - half)), int(max(0, cy - half))
    c, d = int(min(W, cx + half)), int(min(H, cy + half))
    return img[b:d, a:c].copy(), (a, b, c, d)


def to_b64(im):
    s = float(CROP_MAX) / max(im.shape[:2])
    if s < 1.0:
        im = cv2.resize(im, (int(im.shape[1] * s), int(im.shape[0] * s)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise ValueError("JPEG 변환 실패")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def post_image(path, image_b64, tag=None, url=None, timeout=None, post=None):
    """planner_server 에 영상 1장 POST -> (응답 dict, 오류 문자열). 무한 대기 · 재요청 없음 (한 번만)"""
    import requests
    post = post or requests.post
    try:
        r = post((url or PLANNER_URL) + path, json={"image_jpeg_b64": image_b64, "tag": tag},
                 timeout=timeout or TIMEOUT)
    except requests.exceptions.Timeout:
        return None, "시간 초과 (%.0f 초)" % (timeout or TIMEOUT)
    except requests.exceptions.RequestException as e:
        return None, "서버 연결 실패: %s" % type(e).__name__
    try:
        j = r.json()
    except ValueError:
        return None, "서버 응답이 JSON 아님 (HTTP %d)" % r.status_code
    if r.status_code != 200:
        return None, "서버 오류 %d: %s" % (r.status_code, j.get("error"))
    return j, None


# ---------------------------------------------------------------- 결과 검사
def unknown(reason, **kw):
    d = dict(physical_class="unknown", quality="unknown", defect_kind="unknown", judgeable=False, reason=reason, ok=False)
    d.update(kw)
    return d


def check_result(r):
    """VLM 출력 -> (정리된 dict, 문제 문자열 또는 None). 형식 오류 · 모순이면 unknown"""
    if not isinstance(r, dict):
        return unknown("JSON 객체 아님"), "JSON 객체 아님"
    pc, q, k, jd, why = r.get("physical_class"), r.get("quality"), r.get("defect_kind"), r.get("judgeable"), r.get("reason")
    bad = []
    if pc not in PHYSICAL:
        bad.append("physical_class %r" % pc)
    if q not in QUALITY:
        bad.append("quality %r" % q)
    if k not in DEFECT_KINDS:
        bad.append("defect_kind %r" % k)
    if not isinstance(jd, bool):
        bad.append("judgeable %r" % jd)
    if not isinstance(why, str):
        bad.append("reason 없음")
    if bad:
        return unknown("잘못된 필드: " + ", ".join(bad)), "잘못된 필드"
    why = why[:160]
    clash = None
    if q == "normal" and k != "none":
        clash = "정상인데 불량 유형 %s" % k
    elif q == "defective" and k == "none":
        clash = "불량인데 유형 none"
    elif q == "unknown" and k != "unknown":
        clash = "판단 불가인데 유형 %s" % k
    elif k in KIND_CLASS and pc != KIND_CLASS[k]:
        clash = "%s 는 %s 의 결함인데 물체가 %s" % (k, KIND_CLASS[k], pc)
    elif not jd and q != "unknown":
        clash = "판단 불가(judgeable=false)인데 quality %s" % q
    elif pc == "unknown" and q != "unknown":
        clash = "물체 종류 불명인데 quality %s" % q
    if clash:
        return unknown("모순 차단: %s (원래 이유: %s)" % (clash, why)), "모순"
    return dict(physical_class=pc, quality=q, defect_kind=k, judgeable=jd, reason=why, ok=(q != "unknown")), None


def inspect(img, box, tag=None, url=None, timeout=None, post=None):
    """물체 1 개 VLM 검사 (13주차 inspect()). 항상 dict 를 돌려준다 (실패 = unknown). latency_s · model · error 포함"""
    t0 = time.time()
    try:
        im, cbox = crop(img, box)
        b64 = to_b64(im)
    except ValueError as e:
        return unknown(str(e), error=str(e), latency_s=0.0, model=None, crop_box=None)
    j, err = post_image("/inspect", b64, tag, url, timeout, post)
    dt = round(time.time() - t0, 2)
    if err:
        return unknown(err, error=err, latency_s=dt, model=None, crop_box=cbox)
    if j.get("result") is None:
        e = j.get("error") or "결과 없음"
        return unknown(e, error=e, latency_s=dt, model=j.get("model"), crop_box=cbox, raw=j.get("raw"))
    res, problem = check_result(j["result"])
    res.update(error=problem, latency_s=dt, vlm_latency_s=j.get("latency_s"), model=j.get("model"), crop_box=cbox,
               raw=j.get("raw"))
    return res


# ---------------------------------------------------------------- 규칙 판단과 비교 (통합)
def is_defect_class(name):
    return name.split(":")[0].lower().replace(" ", "") in ("defectiveitem", "defective")


def rule_view(yolo_class, rule_subtype):
    """YOLO + 기존 OpenCV 하위 유형 -> (물체 종류, quality). 정상 클래스의 'normal' 은 YOLO 가정 (검증 아님)"""
    if is_defect_class(yolo_class):
        return RULE_CLASS.get(rule_subtype, "unknown"), "defective"
    return yolo_class, "normal"


def fuse(yolo_class, rule_subtype, current_label, vlm=None):
    """세 판단을 각각 보존하고 통합 상태를 정한다.
    inspection_status: not_checked (VLM 안 부름) / agreed / conflict / unknown (VLM 실패 · 판단 불가)
    grasp_profile: 지금 실행 경로가 쓰는 이름 (current_label) 을 그대로. conflict 이면 None (미확정, 임의 프로파일 금지).
    VLM 결과로 파지 프로파일을 바꾸지 않는다 (비교 · 검사 모드)"""
    rp, rq = rule_view(yolo_class, rule_subtype)
    out = dict(yolo_class=yolo_class, rule_subtype=rule_subtype, rule_physical=rp, rule_quality=rq,
               physical_class=rp, quality=rq, defect_kind="none" if rq == "normal" else "unknown",
               grasp_profile=current_label, inspection_status="not_checked")
    if rq == "defective" and rp == "unknown":
        out["grasp_profile"] = None                    # 규칙이 종류를 못 정한 불량품 (예: v2 unknown) -> 임의 프로파일 금지
    if vlm is None:
        return out
    out["vlm"] = {k: vlm.get(k) for k in ("physical_class", "quality", "defect_kind", "judgeable", "reason", "error",
                                         "latency_s", "model")}
    if not vlm.get("ok") or vlm["physical_class"] == "unknown":
        out["inspection_status"] = "unknown"
        return out
    if vlm["physical_class"] == rp and vlm["quality"] == rq:
        out.update(inspection_status="agreed", defect_kind=vlm["defect_kind"])
        prof = KIND_PROFILE.get(vlm["defect_kind"])
        if prof and prof != current_label:            # 이론상 없음 (물체 종류가 같으면 같은 프로파일). 있으면 미확정
            out.update(inspection_status="conflict", grasp_profile=None,
                       conflict="VLM 유형의 프로파일 %s != 현재 %s" % (prof, current_label))
        return out
    why = []
    if vlm["physical_class"] != rp:
        why.append("물체 종류 규칙 %s / VLM %s" % (rp, vlm["physical_class"]))
    if vlm["quality"] != rq:
        why.append("상태 규칙 %s / VLM %s" % (rq, vlm["quality"]))
    out.update(inspection_status="conflict", physical_class="unknown", quality="unknown", defect_kind="unknown",
               grasp_profile=None, conflict="; ".join(why))
    return out


PROFILE_PARENT = {"defective item:vita": "Vita 500", "defective item:ball": "table tennis ball",
                  "defective item:cup": "paper cup", "defective item:cube": "cube"}


def profile_params(profile, a, HM=None):
    """파지 프로파일 이름 -> 파라미터 (불량품은 짝 정상품 값을 물려받고 그 위에 불량 전용 값).
    vita / ball / cup: 기존 homography_move.params_for 그대로 (DEFECT_PARENT 상속, 값 · 경로 변경 없음).
    cube: homography_move.DEFECT_PARENT 에 아직 없으므로 같은 순서 (기본 -> 정상 cube -> 'defective item:cube' 파일 값
          -> 명령줄) 로 여기서 이어 붙인다. 실물 파지는 미검증 (UNVERIFIED_PROFILES)"""
    if HM is None:
        import homography_move as HM
    sub = profile.split(":", 1)[1] if ":" in profile else None
    if sub is None or sub in HM.DEFECT_PARENT:
        return HM.params_for(profile, a)
    parent = PROFILE_PARENT.get(profile)
    if parent is None:
        raise ValueError("모르는 프로파일: %s" % profile)
    p = HM.params_for(parent, a)
    p.update(a.store.get(HM._key(profile), {}))
    for k in HM.PARAM_KEYS:                                      # 명령줄 값 최우선 (params_for 와 같은 규칙)
        v = getattr(a, "cli_" + k, None)
        if v is not None:
            p[k] = v
    return p


def need_vlm(yolo_class, mode, command=None):
    """호출 정책. mode: off / auto / all.  auto = 불량 클래스 · 상태를 묻는 명령일 때만"""
    if mode == "all":
        return True
    if mode != "auto":
        return False
    if is_defect_class(yolo_class):
        return True
    return bool(command) and any(w in command for w in STATE_WORDS)


# ---------------------------------------------------------------- 같은 물체 재사용 (근거 있을 때만)
class Cache(object):
    """같은 YOLO 클래스 · 규칙 유형 · bbox 중심 8 px 이내 · 크기 10 % 이내 · crop 영상 차이 작음 -> 이전 결과 재사용.
    하나라도 다르면 새로 검사 (위치 · 종류 · 상태가 바뀐 물체에 옛 결과를 쓰지 않음). unknown 결과는 저장 안 함"""

    def __init__(self, max_age=120.0):
        self.items, self.max_age = [], max_age

    @staticmethod
    def thumb(img, box):
        im, _ = crop(img, box, 0.0)
        return cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (32, 32)).astype(np.float32)

    def get(self, img, box, yolo_class, rule_subtype):
        x1, y1, x2, y2 = box
        th = self.thumb(img, box)
        now = time.time()
        self.items = [it for it in self.items if now - it["t"] <= self.max_age]
        for it in self.items:
            a1, b1, a2, b2 = it["box"]
            if it["key"] != (yolo_class, rule_subtype):
                continue
            if np.hypot((x1 + x2 - a1 - a2) / 2.0, (y1 + y2 - b1 - b2) / 2.0) > 8.0:
                continue
            if abs((x2 - x1) - (a2 - a1)) > 0.1 * (a2 - a1) or abs((y2 - y1) - (b2 - b1)) > 0.1 * (b2 - b1):
                continue
            if float(np.mean(np.abs(th - it["thumb"]))) > 6.0:
                continue
            return dict(it["res"], cached=True)
        return None

    def put(self, img, box, yolo_class, rule_subtype, res):
        if res.get("ok"):
            self.items.append(dict(t=time.time(), box=tuple(box), key=(yolo_class, rule_subtype),
                                   thumb=self.thumb(img, box), res=res))


def log(rec):
    try:
        if not os.path.isdir(os.path.dirname(LOG_FILE)):
            os.makedirs(os.path.dirname(LOG_FILE))
        import io
        with io.open(LOG_FILE, "a", encoding="utf-8") as f:     # SSH 로케일과 관계없이 UTF-8
            f.write(json.dumps(rec, ensure_ascii=False) + u"\n")
    except (IOError, OSError):
        pass
