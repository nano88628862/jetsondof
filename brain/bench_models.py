"""Gemini 모델 비교 (같은 이미지 · 장면 · 명령, 모델당 N 회).  planner_server 의 gemini_plan 을 그대로 쓰고 모델 이름만 바꾼다.

노트북 PowerShell (GEMINI_API_KEY 가 설정된 창):
    cd C:\\Users\\leechangmin\\Documents\\jetson-control\\brain
    py bench_models.py                      # 기본: 3.5-flash-lite -> 3.6-flash -> 3.8-flash, 각 3 회 (유료 9 회)
    py bench_models.py --models gemini-3.5-flash-lite --n 3

- 먼저 models.get 으로 이 API 프로젝트에서 쓸 수 있는 모델인지 확인 (생성 호출 아님)
- 장면 · 이미지: log/calls.jsonl 에서 이미지가 있는 마지막 요청 (실제 Jetson 카메라 + YOLO 장면)
- 결과: log/bench_<시각>.json (키는 저장하지 않음). 계획 검증은 Jetson validator 로 따로 돌린다
"""
import argparse
import base64
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ["PLANNER_BACKEND"] = "gemini"
os.environ.setdefault("GEMINI_TIMEOUT", "45")        # 실제 응답 시간을 재기 위해 계획 예산(45 s)까지 기다림
sys.path.insert(0, HERE)
import planner_server as P  # noqa: E402

COMMAND = "지우개를 오른쪽 박스에 넣어"


def latest_scene():
    rows = [json.loads(l) for l in open(os.path.join(HERE, "log", "calls.jsonl"), encoding="utf-8")]
    for r in reversed(rows):
        if r.get("image") and os.path.exists(r["image"]) and r.get("objects"):
            with open(r["image"], "rb") as f:
                return r["objects"], r.get("boxes") or ["left", "right"], base64.b64encode(f.read()).decode(), r["image"]
    sys.exit("log/calls.jsonl 에 이미지가 있는 요청이 없음")


def expected_ok(plan, objects):
    """명령 '지우개를 오른쪽 박스에' 의 정답: 지우개 1 개를 right 로 place"""
    erasers = [o["id"] for o in objects if o["name"] == "eraser"]
    st = plan.get("steps") or []
    return (plan.get("status") == "ok" and len(st) == 1 and st[0].get("action") == "place"
            and st[0].get("object_id") in erasers and st[0].get("box") == "right")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["gemini-3.5-flash-lite", "gemini-3.6-flash", "gemini-3.8-flash"])
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--command", default=COMMAND)
    a = ap.parse_args()
    objects, boxes, img, img_path = latest_scene()
    print("이미지:", img_path)
    print("장면:", json.dumps(objects, ensure_ascii=False))
    print("명령:", a.command, "| 시도당 제한 %.0fs | thinking %s\n" % (P.GEMINI_TIMEOUT, P.GEMINI_THINKING or "기본"))
    text = "Scene: %s\nBoxes: %s\nCommand: %s" % (json.dumps(objects, ensure_ascii=False, sort_keys=True),
                                                 json.dumps(boxes), a.command)
    out = {"t": time.strftime("%Y-%m-%d %H:%M:%S"), "image": img_path, "objects": objects, "boxes": boxes,
           "command": a.command, "timeout_s": P.GEMINI_TIMEOUT, "thinking": P.GEMINI_THINKING, "models": {}}
    for m in a.models:
        rec = out["models"][m] = {"available": None, "runs": []}
        try:                                                   # 사용 가능 여부 (메타데이터 조회, 생성 아님)
            info = P.gclient.models.get(model=m)
            rec["available"] = True
            rec["display_name"] = getattr(info, "display_name", None)
            print("[%s] 사용 가능 (%s)" % (m, rec["display_name"]))
        except Exception as e:
            rec["available"] = False
            rec["error"] = "%s %s" % (getattr(e, "code", type(e).__name__), str(getattr(e, "message", e))[:120])
            print("[%s] 사용 불가: %s" % (m, rec["error"]))
            continue
        P.GEMINI_MODEL = m
        for i in range(a.n):
            t0 = time.time()
            r = {"i": i + 1}
            try:
                txt, resp, usage = P.gemini_plan(text, img, P.plan_schema(boxes))
                r.update(dt=round(time.time() - t0, 2), model_version=resp.model, usage=usage)
                try:
                    plan = json.loads(txt)
                    r.update(ok=True, plan=plan, json_ok=True, correct=expected_ok(plan, objects))
                except ValueError as e:
                    r.update(ok=False, json_ok=False, error="JSON 해석 실패: %s" % e, raw=txt[:300])
            except Exception as e:
                r.update(ok=False, dt=round(time.time() - t0, 2),
                         error="%s %s" % (getattr(e, "code", type(e).__name__), str(getattr(e, "message", e))[:160]))
            rec["runs"].append(r)
            print("  %d) %5.1fs  %s" % (r["i"], r["dt"], json.dumps(r.get("plan"), ensure_ascii=False) if r.get("ok")
                                        else "실패: " + r.get("error", "")) + ("" if not r.get("ok") else
                                                                            ("  [정답]" if r["correct"] else "  [오답]")))
        ok = [x for x in rec["runs"] if x.get("ok")]
        rec["summary"] = {"success": "%d/%d" % (len(ok), len(rec["runs"])),
                          "correct": "%d/%d" % (sum(1 for x in ok if x.get("correct")), len(rec["runs"])),
                          "avg_s": round(sum(x["dt"] for x in ok) / len(ok), 2) if ok else None,
                          "max_s": max(x["dt"] for x in ok) if ok else None}
        print("  => 성공 %(success)s, 정답 %(correct)s, 평균 %(avg_s)ss, 최대 %(max_s)ss\n" % rec["summary"])
    path = os.path.join(HERE, "log", "bench_%s.json" % time.strftime("%Y%m%d_%H%M%S"))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("저장:", path)


if __name__ == "__main__":
    main()
