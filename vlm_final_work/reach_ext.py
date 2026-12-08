# -*- coding: utf-8 -*-
"""작업 영역 확장 대체 경로 (2026-12-08). 기존 경로 (WORKSPACE x 0~300, y +-260) 가 사전 점검에서 거부됐을 때만 쓴다.

왜: WORKSPACE 는 계획 (homography_move.tip_servo) 에서만 쓰는 손가락 끝 상자. 안전 계층 (dofbot_arm._send) 은 서보 범위만 본다.
    물체 x 290~320 mm 띠 (손가락 끝 x 300 mm 넘음) 는 집는 자세 IK 해가 있는데 이 상자 때문에 거부된다 (tools/reach_map.py).
어떻게: 확장 상자로 같은 계획 (plan_motion, TCP 보정 없음) -> 같은 사전 점검 (seq_pick / seq_place 모든 자세 IK, check_prims 구간별
    작업대 높이 · 베이스 기둥 · 서보 범위 여유) + 실제로 보내는 정수 서보 명령으로 check_prims 한 번 더. 모두 통과할 때만.
    실제 구동도 같은 확장 상자 (점검한 명령과 다르면 보내기 전에 중단하는 기존 장치 그대로).
설정: reach_ext.json "enabled" (기본 false) · "workspace". 환경 변수 VLM_REACH_EXT=0 / 1 (우선). 파일은 부를 때마다 읽음 (재시작 없이 끔)
"""
import io
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
CFG_FILE = os.path.join(HERE, "reach_ext.json")


def load_cfg(path=None):
    try:
        with io.open(path or CFG_FILE, encoding="utf-8") as f:
            return json.load(f)
    except (IOError, OSError, ValueError):
        return {}


def workspace():
    """확장 대체 경로를 쓸 때의 손가락 끝 상자 dict(x=(lo, hi), y=..., z=...), 꺼져 있으면 None"""
    env = os.environ.get("VLM_REACH_EXT")
    cfg = load_cfg()
    on = (env == "1") if env in ("0", "1") else bool(cfg.get("enabled"))
    if not on:
        return None
    ws = cfg.get("workspace") or {}
    try:
        return dict((k, (float(ws[k][0]), float(ws[k][1]))) for k in ("x", "y", "z"))
    except (KeyError, TypeError, ValueError, IndexError):
        return None
