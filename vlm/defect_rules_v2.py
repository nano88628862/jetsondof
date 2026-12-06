# -*- coding: utf-8 -*-
"""불량품 하위 종류 규칙 v2 (vita / ball / cube / unknown) - homography_move.py 를 바꾸지 않는 별도 모듈 (비교 · 검사용)

homography_move 의 현재 특징 함수 (defect_features, defect_shape) 와 DEFECT_RULES 값을 그대로 읽고,
2026-12-03 기존 데이터 분석으로 정한 '확실하지 않으면 unknown' 안전장치 3 개만 더한다.

데이터 (중복 제거): L1 라벨 bbox 80 개 (11-17, 5 종 x 16, 연속 촬영 10 묶음) + LOOK retrain_raw YOLO bbox 27 개
  - 팀원 현재 규칙: L1 오분류 6 (컵 -> cube), LOOK 오분류 6 (큐브 -> vita 2, 큐브 -> ball 4)
  - v2              : L1 오분류 1, LOOK 오분류 2 (갈색 얼룩 큐브 -> vita, 색으로 구분 불가), 나머지 불확실은 unknown
추가 기준 (근거: 실측 최소 · 최대값과 여유)
  ball_vivid_max 0.02       ball 은 vivid 0.007 이하, cup 0.05 이상, cube 0.013 이상
  ball_white_min 0.35       ball white 0.40 이상 (대부분 0.66 이상), LOOK 큐브 오분류 4 개는 0.01~0.33 (0.48 하나는 vivid 0.14 로 걸림)
  cube_round_white_max 0.35 원형도 < 0.90 으로 cube 라 할 때 white 가 이 미만일 것. cup white 0.39 이상, cup 원형도 0.86~0.92 가
                            cube 0.83~0.93 과 겹쳐 원형도만으로는 컵을 큐브로 잘못 봄
  cup: 어떤 색 · 모양 특징으로도 stain_cube 와 분리되지 않음 (vivid · white · green · 원형도 모두 겹침) -> 규칙은 cup 을 내지 않고
       unknown (VLM 또는 사람 확인). 바닥 폭 55 mm 기준도 LOOK 에서 비타500 47~94, 큐브 36~68 mm 라 cup 판정에 쓸 수 없음
unknown 은 파지 프로파일을 고르지 않는다 (inspector.fuse -> grasp_profile None)
"""
import cv2
import numpy as np

V2_RULES = {"ball_vivid_max": 0.02, "ball_white_min": 0.35, "cube_round_white_max": 0.35}
SUBTYPES = ("vita", "ball", "cube", "unknown")


def color_fracs(img, box):
    """bbox 가운데 50 % 의 흰색 비율 (S < 45, V >= 150) 과 bbox 전체의 vivid 비율 (homography_move.defect_shape 와 같은 식)"""
    H0, W0 = img.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in box[:4]]
    roi = img[int(max(0, y1)):int(min(H0, y2)), int(max(0, x1)):int(min(W0, x2))]
    cx, cy, hw, hh = (x1 + x2) / 2, (y1 + y2) / 2, (x2 - x1) / 4, (y2 - y1) / 4
    c = img[int(max(0, cy - hh)):int(cy + hh) + 1, int(max(0, cx - hw)):int(cx + hw) + 1]
    if roi.size == 0 or c.size == 0:
        return 0.0, 0.0
    h, s, v = [x for x in np.moveaxis(cv2.cvtColor(roi, cv2.COLOR_BGR2HSV), -1, 0)]
    vivid = float(((s >= 90) & (v >= 60) & ~((h >= 5) & (h <= 30))).mean())
    hc = cv2.cvtColor(c, cv2.COLOR_BGR2HSV)
    white = float(((hc[..., 1] < 45) & (hc[..., 2] >= 150)).mean())
    return white, vivid


def classify(f, R=None, rules=None):
    """특징 dict (width, brown, dark, vivid, white, round) -> vita / ball / cube / unknown.
    R: homography_move.DEFECT_RULES (brown_frac, dark_frac, cube_vivid_min, cube_round_max, ball_w_max)"""
    rules = dict(V2_RULES, **(rules or {}))
    if f["brown"] >= R["brown_frac"] or f["dark"] >= R["dark_frac"]:
        return "vita"
    if f["vivid"] >= R["cube_vivid_min"]:
        return "cube"
    if f["vivid"] < rules["ball_vivid_max"] and f["white"] >= rules["ball_white_min"]:
        if f.get("width") is not None and f["width"] > R["ball_w_max"]:
            return "unknown"                                   # 공치고 너무 넓음
        return "ball"
    rnd = f.get("round")
    if rnd is not None and rnd < R["cube_round_max"] and f["white"] < rules["cube_round_white_max"]:
        return "cube"
    return "unknown"


def subtype(img, box, H, HM=None):
    """검출 bbox -> (하위 종류, 특징 dict). 원형도 (GrabCut, 160 px) 는 그 규칙까지 갈 때만 계산"""
    if HM is None:
        import homography_move as HM
    R = HM.DEFECT_RULES
    width, brown, dark = HM.defect_features(img, box, H)[:3]
    white, vivid = color_fracs(img, box)
    f = dict(width=width, brown=brown, dark=dark, vivid=vivid, white=white, round=None)
    if not (brown >= R["brown_frac"] or dark >= R["dark_frac"] or vivid >= R["cube_vivid_min"]
            or (vivid < V2_RULES["ball_vivid_max"] and white >= V2_RULES["ball_white_min"])):
        f["round"] = HM.defect_shape(img, box)[1]
    return classify(f, R), f
