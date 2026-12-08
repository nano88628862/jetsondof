# -*- coding: utf-8 -*-
"""TCP 위치 오차 보정 (운영 실행기 연동, 기본 꺼짐) - 2026-12-08

보정량 계산은 Codex 실험 도구 (tools/tcp_accuracy.correction) 와 같은 방식, 같은 측정 파일 (tools/tcp_hover_samples.json):
  마커 실측 오차를 삼각형 안에서 무게중심 보간 -> 보정 = -gain x 오차 (gain 0.5), 최대 +-5 mm. Y 는 보정하지 않음.
  측정 삼각형 밖은 0 (외삽 금지). 축마다 따로 (X 범위 밖이면 X 만 0).

적용 조건 (모두): tcp_correction.json "enabled": true  +  "verified_points" 에 같은 라벨 · 물체 중심이 radius_mm 안인 항목
  (측정은 Z=50 mm 호버뿐. 실제 파지 높이 (큐브 8 mm, 비타500 64 mm) 에서 실물로 확인한 위치 근처만. 라벨만으로 전체 영역에 켜지 않음)
  실행기: 보정한 경로가 사전 점검에서 거부되면 보정 없는 기존 경로를 같은 점검으로 다시 확인해 통과할 때만 실행
환경 변수 VLM_TCP_CORR: "0" = 강제 끔 (즉시 롤백) / "test" = 실물 검증용 (라벨 검증 여부 · 켜짐 무시, 축은 VLM_TCP_AXES 또는 axes)
설정 파일은 부를 때마다 읽는다 -> enabled 를 false 로 바꾸면 서버 재시작 없이 다음 파지부터 꺼짐
"""
import io
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
CFG_FILE = os.path.join(HERE, "tcp_correction.json")


def load_cfg(path=None):
    try:
        with io.open(path or CFG_FILE, encoding="utf-8") as f:
            return json.load(f)
    except (IOError, OSError, ValueError):
        return {}


def load_samples(cfg):
    p = os.path.join(HERE, cfg.get("samples_file") or "tools/tcp_hover_samples.json")
    with io.open(p, encoding="utf-8") as f:
        return json.load(f)


def _weights(x, y, v):
    (ax, ay), (bx, by), (cx, cy) = v
    den = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
    u = ((by - cy) * (x - cx) + (cx - bx) * (y - cy)) / den
    w = ((cy - ay) * (x - cx) + (ax - cx) * (y - cy)) / den
    return u, w, 1 - u - w


def axis_correction(data, x, y, axis):
    """tools/tcp_accuracy.correction 과 같은 계산. 측정 삼각형 밖이면 None (외삽 안 함)"""
    samples = dict((s["marker"], s) for s in data["samples"])
    index = {"x": 0, "z": 2}[axis]
    tris = data["triangles"] if axis == "x" else data["z_triangles"]
    for ids in tris:
        tri = [samples[m] for m in ids]
        w = _weights(x, y, [s["xyz"][:2] for s in tri])
        if min(w) >= -1e-9:
            d = -data["gain"] * sum(a * s["error"][index] for a, s in zip(w, tri))
            lim = data["max_correction_mm"]
            return min(lim, max(-lim, d))
    return None


def correction(label, tx, ty, tz, cfg=None, obj_xy=None):
    """파지 목표 TCP (tx, ty, tz) 보정. obj_xy: 물체 중심 (검증 위치와 비교). 반환 (dx, dy, dz, 설명). 적용 안 하면 (0, 0, 0, 이유)
    운영 적용 = enabled + verified_points 중 같은 라벨 · 물체 중심이 radius_mm 안인 항목 (파지 높이에서 실물로 확인한 위치 근처만).
    라벨만으로 전체 영역에 켜지 않는다"""
    env = os.environ.get("VLM_TCP_CORR")
    if env == "0":
        return 0.0, 0.0, 0.0, u"꺼짐 (VLM_TCP_CORR=0)"
    cfg = load_cfg() if cfg is None else cfg
    base = (label or u"").split(":")[0]
    if env == "test":
        axes = os.environ.get("VLM_TCP_AXES") or cfg.get("axes") or "xz"
    else:
        if not cfg.get("enabled"):
            return 0.0, 0.0, 0.0, u"꺼짐 (설정)"
        if obj_xy is None:
            return 0.0, 0.0, 0.0, u"물체 위치 없음"
        hit = None
        for v in cfg.get("verified_points") or []:
            if v.get("label") in (label, base) and math.hypot(obj_xy[0] - v["obj_xy"][0], obj_xy[1] - v["obj_xy"][1]) <= float(v.get("radius_mm", 0)):
                hit = v
                break
        if hit is None:
            return 0.0, 0.0, 0.0, u"파지 높이 실물 검증 위치 밖 (%s)" % label
        axes = hit.get("axes") or "x"
    try:
        data = load_samples(cfg)
    except (IOError, OSError, ValueError) as e:
        return 0.0, 0.0, 0.0, u"측정 파일 없음 (%s)" % e
    out, note = {"x": 0.0, "z": 0.0}, []
    for ax in ("x", "z"):
        if ax not in axes:
            continue
        d = axis_correction(data, tx, ty, ax)
        if d is None:
            note.append(u"%s 측정 범위 밖 (0)" % ax.upper())
        else:
            out[ax] = round(float(d), 2)
            note.append(u"%s %+.1f mm" % (ax.upper(), d))
    return out["x"], 0.0, out["z"], (u"TCP 보정%s: " % (u" (시험)" if env == "test" else u"")) + u", ".join(note)
