# -*- coding: utf-8 -*-
"""TCP 위치 보정 운영 연동 시험 (모터 · 카메라 없음)
  cd ~/project/vlm_final_work && python3 tests/test_tcp_correction.py"""
import io
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "tests"))
sys.path.insert(0, os.path.join(HERE, "tools"))
os.chdir(HERE)
os.environ.pop("VLM_TCP_CORR", None)
os.environ.pop("VLM_TCP_AXES", None)
from _fixtures import FakeArm, ctx_of, row  # noqa: E402
import homography_move as HM  # noqa: E402
import robot_executor as RE  # noqa: E402
import tcp_correction as TC  # noqa: E402
import tcp_accuracy as TA  # noqa: E402

FAILS = []
RE.DIAG_LOG = None
RE.RECOVER_MOVED = False


def check(name, cond, info=""):
    print(("PASS " if cond else "FAIL ") + name + ("" if cond else "  " + str(info)[:400]))
    if not cond:
        FAILS.append(name)


arm = FakeArm()
LABELS = ("cube", "Vita 500", "paper cup", "battery", "eraser", "table tennis ball", "defective item:vita")
PTS = [(x, y) for x in (150, 180, 210, 240, 270) for y in (-90, -45, 0, 45, 90)]


def plans():
    out = []
    for L in LABELS:
        for x, y in PTS:
            r = row(L, x, y)
            k, err = RE.plan_motion(arm, r, [r], tuple(HM.BOX_LEFT))
            out.append(None if k is None else (round(k["tx"], 4), round(k["ty"], 4), round(k["tz"], 4), round(k["zt"], 4), k["pref"], k.get("tcp_corr")))
    return out


def use_cfg(cfg):
    f = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)
    json.dump(dict(cfg, samples_file=os.path.join(HERE, "tools/tcp_hover_samples.json")), f)
    f.close()
    TC.CFG_FILE = f.name


ORIG = TC.CFG_FILE
base = plans()
check("1 기본 설정 (enabled false): 보정 없음", all(p is None or p[5] is None for p in base))
os.environ["VLM_TCP_CORR"] = "0"
check("2 기본 설정 = 강제 끔과 같은 계획 (%d 경우)" % len(base), plans() == base)
os.environ.pop("VLM_TCP_CORR")
cfg0 = json.load(io.open(ORIG, encoding="utf-8"))
check("3 저장소 설정 파일은 꺼짐 · 검증 위치 없음", cfg0.get("enabled") is False and not cfg0.get("verified_points"), cfg0)

# 계산이 Codex 도구와 같음 (같은 측정 파일)
data = TC.load_samples(cfg0)
same, n_in = True, 0
for x in range(140, 280, 7):
    for y in range(-100, 101, 9):
        for ax in ("x", "z"):
            a = TC.axis_correction(data, x, y, ax)
            try:
                b = TA.correction(x, y, 50, "on", ax)
            except ValueError:
                b = None
            n_in += a is not None
            same &= (a is None and b is None) or (a is not None and b is not None and abs(a - b) < 1e-9)
check("4 보정량 = Codex tools/tcp_accuracy.correction (격자 %d 점 중 범위 안 %d)" % (20 * 23 * 2, n_in), same and n_in > 0)
check("4b 83 번 호버 X·Z 보정 +5 / +4.5 (상한 5 mm)", (round(TC.axis_correction(data, 250, 82.5, "x"), 2), round(TC.axis_correction(data, 250, 82.5, "z"), 2)) == (5.0, 4.5))
check("5 측정 삼각형 밖은 보정 없음 (외삽 금지)", TC.axis_correction(data, 290, 0, "x") is None and TC.axis_correction(data, 120, 0, "z") is None)

# 켜짐 + 파지 높이 검증 위치 근처만 (라벨만으로 전체 영역에 켜지 않음)
VP = [dict(label="Vita 500", axes="xz", obj_xy=[210, 45], radius_mm=25), dict(label="cube", axes="x", obj_xy=[210, 45], radius_mm=25)]
use_cfg(dict(enabled=True, verified_points=VP))
on = plans()
idx = dict(((L, p), i) for i, (L, p) in enumerate((L, p) for L in LABELS for p in PTS))
near = lambda p: ((p[0] - 210) ** 2 + (p[1] - 45) ** 2) ** 0.5 <= 25
changed = [(L, p) for (L, p), i in idx.items() if on[i] != base[i]]
check("6 보정은 검증 라벨 · 검증 위치 25 mm 안에서만 (그 밖 · 다른 라벨은 기존 그대로)",
      changed and all(L in ("cube", "Vita 500") and near(p) for L, p in changed), changed)
check("7 같은 비타500 이라도 검증 위치 밖은 그대로", all(on[idx[("Vita 500", p)]] == base[idx[("Vita 500", p)]] for p in PTS if not near(p)))
cube = [on[idx[("cube", p)]] for p in PTS]
vita = [on[idx[("Vita 500", p)]] for p in PTS]
check("8 큐브는 검증한 X 축만 (Z 보정 없음)", all(c is None or c[5] is None or c[5]["dz"] == 0.0 for c in cube) and any(c and c[5] for c in cube))
check("9 Y 는 보정하지 않음 · 크기 5 mm 이하", all(v[5]["dy"] == 0.0 and abs(v[5]["dx"]) <= 5 and abs(v[5]["dz"]) <= 5 for v in on if v and v[5]))
k_on = [v for v in vita if v and v[5]][0]
check("10 보정한 목표로 높이 · 자세 다시 계산 (tx = 기준 + dx)", abs(k_on[0] - (k_on[5]["nominal"][0] + k_on[5]["dx"])) < 0.2, k_on)
use_cfg(dict(enabled=True, verified_labels={"Vita 500": "xz", "cube": "xz"}))
check("10b 예전 형식 (라벨만) 설정은 적용 안 됨 (전체 영역 활성화 금지)", plans() == base)
use_cfg(dict(enabled=True, verified_points=VP))
os.environ["VLM_TCP_CORR"] = "0"
check("11 켜져 있어도 VLM_TCP_CORR=0 이면 즉시 기존과 같음", plans() == base)
os.environ.pop("VLM_TCP_CORR")
use_cfg(dict(enabled=False, verified_points=VP))
check("12 enabled false 로 바꾸면 (재시작 없이) 다음 계획부터 기존과 같음", plans() == base)


# 실행기: 보정 시 정수 서보 명령으로 다시 점검 + 기록, 꺼짐이면 기존 모터 명령 그대로
def run(motion, xy=(200, 40)):
    a2 = FakeArm(grip=100.0)
    ex = RE.Executor(ctx_of(a2), motion)
    ex.observe = lambda: [row("Vita 500", xy[0], xy[1])]
    ex.verify_gone = lambda *a: True
    st = ex.run_steps([dict(object_id=0, box="left")], [dict(id=0, name="Vita 500", x=float(xy[0]), y=float(xy[1]), rep_s1=90.0)])
    return st, a2.sent


use_cfg(dict(enabled=False, verified_points=[]))
st_off, sent_off = run(True)
TC.CFG_FILE = ORIG
st_b, sent_b = run(True)
check("13 꺼짐: 실제 구동 경로 모터 명령이 기존과 같음", sent_off == sent_b and st_off["result"] == "ok")
use_cfg(dict(enabled=True, verified_points=[dict(label="Vita 500", axes="xz", obj_xy=[200, 40], radius_mm=25)]))
st_on, sent_on = run(True)
t = st_on["tasks"][-1]
check("14 켜짐 (검증 라벨): 보정 기록 · 정수 명령 재점검 통과 · 성공", st_on["result"] == "ok" and u"TCP 보정" in (t.get("tcp") or u"")
      and sent_on != sent_off, (st_on["result"], t.get("tcp")))
check("14b 보정해도 그리퍼 열고 · 닫는 값 (파지 프로파일) 그대로",
      [v for kd, v in sent_on if kd == "grip"] == [v for kd, v in sent_off if kd == "grip"])
def run_cube(cfg):
    if cfg is None:
        TC.CFG_FILE = ORIG
    else:
        use_cfg(cfg)
    a3 = FakeArm(grip=100.0)
    ex = RE.Executor(ctx_of(a3), True)
    ex.observe = lambda: [row("cube", 180, -40)]
    ex.verify_gone = lambda *a: True
    st = ex.run_steps([dict(object_id=0, box="left")], [dict(id=0, name="cube", x=180.0, y=-40.0, rep_s1=90.0)])
    return st, a3.sent


st0, sent0 = run_cube(None)
st, sent = run_cube(dict(enabled=True, verified_points=[dict(label="cube", axes="xz", obj_xy=[180, -40], radius_mm=20)]))
t = st["tasks"][-1]
check("15 큐브 Z 보정으로 파지 높이가 하한 아래 -> 보정 경로 거부 -> 보정 없는 기존 경로 점검 통과 -> 기존과 같은 명령으로 실행",
      st["result"] == "ok" and sent == sent0 and u"생략" in (t.get("tcp") or u""), (st["results"], t.get("tcp")))
TC.CFG_FILE = ORIG

print("\n%s (실패 %d)" % ("통과" if not FAILS else "실패", len(FAILS)))
sys.exit(1 if FAILS else 0)
