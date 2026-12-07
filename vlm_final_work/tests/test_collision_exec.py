# -*- coding: utf-8 -*-
"""Executor L2 비구동 흐름 (카메라 관측만 가상 좌표로 대체, motion=False - 모터 명령 없음)

  python3 tests/test_collision_exec.py defer      # 막힌 물체를 뒤로 미뤄, 다른 물체를 옮긴 뒤 재관측 · 재계획
  python3 tests/test_collision_exec.py deadlock   # 서로 막는 배치 -> 모두 건너뜀 (무리한 실행 없음)
"""
import os
import sys
import types

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
os.chdir(HERE)
import homography_move as HM  # noqa: E402
import robot_executor as RE  # noqa: E402
RE.PATH_MODE = "guard"   # 이 시험은 연구용 충돌 회피 경로 (collision_guard) 를 검사한다 (대회 기본은 legacy)

CASE = sys.argv[1] if len(sys.argv) > 1 else "defer"
arm = types.SimpleNamespace(LOOK=[90.0, 120.0, 0.0, 0.0, 90.0], WORKSPACE=dict(x=(0, 300), y=(-260, 260), z=(5, 300)),
                            MARGIN=3.0, GRIP_OPEN=30, GRIP_CLOSE=135)
a = types.SimpleNamespace(**{"cli_" + k: None for k in HM.PARAM_KEYS})
a.store, _ = HM.load_params("grasp_params.json")
ctx = dict(arm=arm, a=a, cap=types.SimpleNamespace(get=lambda k: 640 if k == 3 else 480),
           boxes={"left": tuple(HM.BOX_LEFT), "right": tuple(HM.BOX_RIGHT)})
if CASE == "defer":     # 큐브를 집을 땐 공(반지름 20)이 막고, 공을 집을 땐 큐브(반지름 15)가 막지 않음
    table = {0: ("cube", 200.0, 0.0), 1: ("table tennis ball", 200.0, 50.0)}
else:                   # 교착: 같은 크기 큐브 세 개가 38 mm 간격으로 서로 막음
    table = {0: ("cube", 200.0, 0.0), 1: ("cube", 200.0, 38.0), 2: ("cube", 200.0, -38.0)}
moved = set()


def row(i):
    l, x, y = table[i]
    return (None, l, HM.params_for(l, a), x, y, {})


ex = RE.Executor(ctx, False)
log = []
ex.report = lambda msg=None, **kw: log.append((msg, kw.get("state")))
ex.ensure_look = lambda: None
ex.read_pose = lambda: None
ex.check_stop = lambda: None


def relocate(o, by_id):                  # 가상 재관측: 옮긴 물체는 사라진 것으로
    live = [i for i in table if i not in moved]
    i = [j for j in live if abs(table[j][1] - o["x"]) < 1 and abs(table[j][2] - o["y"]) < 1][0]
    return row(i), [row(j) for j in live], 90.0


ex.relocate = relocate
orig_object = ex._object


def tracked(o, box, by_id, done):
    r = orig_object(o, box, by_id, done)
    if r == u"ok":
        moved.add(o["id"])
    print("  처리 %s (%.0f,%.0f) -> %s" % (o["name"], o["x"], o["y"], r[:80]))
    return r


ex._object = tracked
conf = (0.95, 0.8, 0.7)
scene = [dict(id=i, name=table[i][0], x=table[i][1], y=table[i][2], h=30.0, conf=conf[i], rep_s1=90.0,
              graspable=True, block=[]) for i in sorted(table)]
st = ex.run_l2(scene=scene)
print("결과:", st.get("result"), [r[:30] for r in st.get("results")])
print("경로 보고:", [m for m, s in log if s == u"경로"])
if CASE == "defer":
    assert st["results"] == [u"ok", u"ok"], st["results"]
    print("PASS: 막힌 큐브를 뒤로 미뤄, 공을 옮긴 뒤 재관측 · 재계획으로 처리")
else:
    assert all(r.startswith(u"경로 막힘") for r in st["results"]), st["results"]
    print("PASS: 교착 배치 -> 모터 명령 없이 모두 건너뜀 (무리한 실행 없음)")
