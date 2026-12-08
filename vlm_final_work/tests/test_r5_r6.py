# -*- coding: utf-8 -*-
"""R5 최종 결과 문장 · R6 되묻기 답변 연결 (2026-12-08). Mock 만 (모터 · 카메라 · 외부 API 없음)
  cd ~/project/vlm_final_work && python3 tests/test_r5_r6.py"""
import json
import os
import sys
import threading
import time
import types

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "tests"))
os.chdir(HERE)
from _fixtures import FakeArm, ctx_of, row  # noqa: E402
import command_web as CW  # noqa: E402
import robot_executor as RE  # noqa: E402
import validator as V  # noqa: E402

FAILS = []
RE.DIAG_LOG = None


def check(name, cond, info=""):
    print(("PASS " if cond else "FAIL ") + name + ("" if cond else "  " + str(info)[:400]))
    if not cond:
        FAILS.append(name)


# ================================================================ R5
T = lambda **k: dict(dict(i=1, target="cube", box="left", detail=""), **k)
st = dict(mode="go", result="partial", reason="x", tasks=[
    T(target="paper cup", label="paper cup", box="right", state=u"완료"),
    T(target="cube", state=u"실패", detail=u"cube 파지 3회 실패"),
    T(target="defective item:vita", box="left", state=u"보류", detail=u"파지 전 판단 보류: 재검출 실패"),
    T(target="table tennis ball", box="left", state=u"미확인"),
    T(target="defective item:cup", box="-", state=u"대상 아님")])
txt = CW.result_sentence(st)
check("R5-1 성공은 실제 완료만: 종이컵 → 오른쪽 박스", u"성공 1: 종이컵 → 오른쪽 박스" in txt, txt)
check("R5-2 실패 · 보류 · 미확인 구분 (미확인은 성공으로 세지 않음)",
      u"실패 1: 큐브" in txt and u"보류 1 (파지 안 함): 불량 비타500" in txt and u"미확인 1" in txt and u"성공으로 세지 않음" in txt, txt)
check("R5-3 '대상 아님' 은 문장에 없음", u"불량 종이컵" not in txt, txt)
txt = CW.result_sentence(dict(mode="dry", result="ok", tasks=[T(state=u"dry 통과")]))
check("R5-4 Dry-run 은 성공이라고 쓰지 않음", u"성공" not in txt and u"실제로 옮기지 않음" in txt, txt)
txt = CW.result_sentence(dict(mode="dry", result="ok", tasks=[T(state=u"완료")]))
check("R5-5 Dry-run 상태에 '완료' 가 있어도 성공 아님", u"성공" not in txt, txt)
txt = CW.result_sentence(dict(mode="go", result="ok", tasks=[T(target="battery", box="none", state=u"들고 정지")]))
check("R5-6 들고 정지", u"성공 1: 건전지 집어 들고 정지" in txt, txt)
txt = CW.result_sentence(dict(mode="go", result="timeout", reason=u"남은 시간 30 s < 45 s", tasks=[
    T(state=u"완료"), T(target="eraser", state=u"집기")]))
check("R5-7 시간 초과: 끊긴 물체는 중단 + 사유", u"중단 1: 지우개 (집기)" in txt and u"남은 시간 30 s" in txt, txt)
txt = CW.result_sentence(dict(mode="go", result="empty", reason=u"처리한 물체 없음", tasks=[]))
check("R5-8 물체 없음", u"처리한 물체 없음" in txt, txt)


# 실제 실행기 (Mock 팔, 실제 구동 경로) 결과로 문장 만들기
def make(arm, rows, gone=True):
    ex = RE.Executor(ctx_of(arm), True)
    ex.observe = lambda: rows
    ex.verify_gone = lambda *a: gone
    return ex


st = make(FakeArm(grip=100.0), [row("cube", 200, 0)]).run_steps([dict(object_id=0, box="left")], [dict(id=0, name="cube", x=200.0, y=0.0, rep_s1=90.0)])
txt = CW.result_sentence(st)
check("R5-9 Mock 실행 성공 -> 큐브 → 왼쪽 박스", st["result"] == "ok" and u"성공 1: 큐브 → 왼쪽 박스" in txt, (st["result"], txt))
st = make(FakeArm(grip=134.0), [row("cube", 200, 0)]).run_steps([dict(object_id=0, box="left")], [dict(id=0, name="cube", x=200.0, y=0.0, rep_s1=90.0)])
txt = CW.result_sentence(st)
check("R5-10 Mock 빈손 3회 -> 실패 (성공 아님)", u"성공" not in txt and u"실패 1: 큐브" in txt, txt)
st = make(FakeArm(grip=100.0), [row("cube", 200, 0)], gone=None).run_steps([dict(object_id=0, box="left")], [dict(id=0, name="cube", x=200.0, y=0.0, rep_s1=90.0)])
txt = CW.result_sentence(st)
check("R5-11 Mock 놓은 뒤 확인 못 함 -> 미확인 (성공 아님)", u"성공 " not in txt and u"미확인 1" in txt, txt)

# ================================================================ R6
CW.ST.camera = {"ok": True, "msg": "mock"}


def send(**body):
    code, out = CW.handle_command(json.dumps(body).encode("utf-8"))
    job = None
    if code == 202:
        job = CW.JOBS.get_nowait()
    return code, out, job


def finish(job, plan=None, error=None):
    def pipe(res):
        if error:
            raise RuntimeError(error)
        res["plan"] = plan
    dummy = types.SimpleNamespace(_pipeline=pipe)
    CW.Worker.run_job(dummy, job)


route = CW.make_route(types.SimpleNamespace(cond=threading.Condition(), lines=[]), None)
CLAR = {"status": "clarify", "steps": [], "message": u"종이컵을 어느 박스에 넣을까요?"}
code, out, job = send(command=u"종이컵 옮겨")
finish(job, CLAR)
pc = CW.ST.snapshot()["pending_clarify"]
check("R6-1 되묻기로 끝나면 질문 기억 (화면에 표시)", pc and pc["job_id"] == job["job_id"] and pc["question"] == CLAR["message"], pc)
code, out, job2 = send(command=u"왼쪽 박스", reply_to=job["job_id"])
check("R6-2 답변 -> 원래 명령 + 답변으로 새 작업", code == 202 and job2["command"] == u"종이컵 옮겨 왼쪽 박스" and job2["reply"]["answer"] == u"왼쪽 박스",
      (code, out, job2 and job2["command"]))
check("R6-3 답변 접수 즉시 질문 기억 지움 (다시 쓰지 않음)", CW.ST.snapshot()["pending_clarify"] is None)
scene = [dict(id=0, name="paper cup"), dict(id=1, name="cube")]
P = lambda i, b: dict(status="ok", message="", steps=[dict(action="place", object_id=i, box=b)])
check("R6-4 결합 명령도 같은 검증기: 종이컵 → 왼쪽 통과", V.validate(P(0, "left"), scene, ("left", "right"), job2["command"]) == [])
check("R6-5 결합 명령 검증: 오른쪽 · 다른 물체 거부",
      bool(V.validate(P(0, "right"), scene, ("left", "right"), job2["command"])) and bool(V.validate(P(1, "left"), scene, ("left", "right"), job2["command"])))
finish(job2, P(0, "left"))
code, out, _ = send(command=u"오른쪽 박스", reply_to=job["job_id"])
check("R6-6 이미 답한 질문에 다시 답 -> 거부 (409)", code == 409, (code, out))
# 새 명령이 오면 이전 질문 버림
code, out, j3 = send(command=u"공 옮겨")
finish(j3, CLAR)
code, out, j4 = send(command=u"큐브를 왼쪽에 넣어")
finish(j4, P(1, "left"))
code, out, j5 = send(command=u"오른쪽", reply_to=j3["job_id"])
check("R6-7 새 명령 뒤에는 이전 질문에 답할 수 없음", code == 409 and CW.ST.snapshot()["pending_clarify"] is None, (code, out))
# 취소
code, out, j6 = send(command=u"공 옮겨")
finish(j6, CLAR)
r = route("POST", "/api/clarify/cancel", b"")
code, out, _ = send(command=u"왼쪽", reply_to=j6["job_id"])
check("R6-8 질문 취소 뒤 답변 거부", r[0] == 200 and code == 409, (r[0], code))
# 만료
code, out, j7 = send(command=u"공 옮겨")
finish(j7, CLAR)
CW.ST.pending_clarify["t"] -= CW.CLARIFY_TTL_S + 1
code, out, _ = send(command=u"왼쪽", reply_to=j7["job_id"])
check("R6-9 시간이 지난 질문 (5 분) 답변 거부", code == 409, (code, out))
# 다른 작업 번호
code, out, j8 = send(command=u"공 옮겨")
finish(j8, CLAR)
code, out, _ = send(command=u"왼쪽", reply_to=j8["job_id"] - 1)
check("R6-10 다른 질문 번호로 답변 거부", code == 409)
code, out, j9 = send(task="l2")
finish(j9, None)
check("R6-11 다른 종류 작업 (L2) 접수 -> 질문 기억 지움", CW.ST.snapshot()["pending_clarify"] is None)
# 오류 · 거부 · 실행 계획으로 끝나면 질문 기억 없음
for why, kw in ((u"오류", dict(plan=CLAR, error="boom")), (u"refuse", dict(plan={"status": "refuse", "steps": [], "message": u"위험"})),
                (u"ok", dict(plan=P(0, "left")))):
    code, out, j = send(command=u"공 옮겨")
    finish(j, **kw)
    check(u"R6-12 %s 로 끝나면 되묻기 기억 없음" % why, CW.ST.snapshot()["pending_clarify"] is None)
check("R6-13 화면: 답변 체크 시에만 reply_to 전송 · 취소 버튼", "body.reply_to=pend.job_id" in CW.PAGE and "/api/clarify/cancel" in CW.PAGE)
check("R5-12 화면: 결과 문장 표시 자리", "r.result_text" in CW.PAGE)

print("\n%s (실패 %d)" % ("통과" if not FAILS else "실패", len(FAILS)))
sys.exit(1 if FAILS else 0)
