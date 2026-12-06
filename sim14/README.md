# 14주차 실습코드 · VLA 시뮬레이터 (미니 VLA + VLA 에이전트)

강의 자료 「임베디드멀티모달인공지능 14주차 1차시」의 04 ~ 06절을 이 팀의 DOFBOT 에 맞춰 만든 것.
로봇 없이 노트북에서 돌아가는 두 개의 VLA:

| 묶음 | 파일 | 내용 | 실행 |
|---|---|---|---|
| A | `sim_env` · `lang` · `collect_demo` · `mini_vla` · `train_bc` · `eval_policy` | 시뮬레이터에서 미니 VLA 수집 · 학습 · 평가 | 노트북 |
| B | `policy_server` · `policy_client` | 정책 서버와 안전 필터 (Jetson 은 영상 · 서보만) | 노트북 + Jetson |
| C | `robot_api` · `planner_rule` · `vla_agent` · `eval_commands` · `commands_test.json` | 경진대회용 에이전트와 모의 채점 | 노트북 → Jetson |

## 준비

```
pip install mujoco numpy pillow torch        # 이 노트북: C:\robotarm_sim\.venv 에 설치됨 (torch 는 CPU 판)
```

## 시뮬레이터 (`sim_env.py`)

12주차 `dofbot_simple.xml` 에 물체(탁구공 · 지우개 · 큐브 · 건전지 · 비타500 · 종이컵)와 박스 3 개를 놓은 **운동학** 모델.
힘 · 충돌은 계산하지 않는다 (실물은 반드시 더 어렵다).

- 제어 주기 0.2 초, 서보 60 °/s (한 주기 12 °), 그리퍼 한 주기 40 °
- 그리퍼를 닫을 때 손가락 끝에서 14 mm 안의 물체가 잡히고, 열면 그 자리 아래로 놓인다
- 박스: 왼쪽 (30, 215) 파랑 · 오른쪽 (30, -215) 주황 · 가운데 (330, 0) 초록 (mm). 관측 자세 LOOK = 실물과 같은 `[90, 120, 0, 0, 90]`
- **치수는 실물 값**: 링크 길이는 `dofbot_kin.py` (Jetson 과 같은 파일: H 105, L2 = L3 83.85, L4 190 mm) 로 모델을 고친다 (`apply_robot`).
  손목 카메라는 Jetson `view_planner.py` 실측 위치 (그리퍼 방향 66.85, 손등 방향 45 mm), 세로 화각 25.5 도 (실측 H.npy 에 맞춤).
  실물을 다시 재면 `dofbot_kin.py` 와 `sim_env.py` 의 `CAM_ALONG · CAM_NORMAL · CAM_VFOV` 만 고친다
- 미니 VLA 의 물체는 LOOK 에서 손목 카메라에 보이는 곳 (x 162 ~ 250, y ±40 mm) 에만 놓는다 (`visible=True`). 에이전트는 넓은 영역

```
python sim_env.py            # scene.png (전경 + 손목 카메라 96x96)
```

## A · 미니 VLA (End-to-End)

```
python collect_demo.py --episodes 1000 --out demo_1000.npz     # 스크립트 전문가 시연 (작업자 6 개 병렬, 약 2.5 분)
python train_bc.py --data demo_1000.npz --out mini_vla.pt --epochs 20    # CPU 약 30 분 (GPU 가 있으면 자동으로 씀)
python eval_policy.py --model mini_vla.pt --episodes 100       # 처음 보는 배치 100 개로 성공률
python eval_policy.py --model mini_vla.pt --episodes 100 --text unseen   # 학습에 없던 말투
python eval_policy.py --model mini_vla.pt --episodes 100 --no-lang       # 언어 입력 차단
python eval_policy.py --model mini_vla.pt --episodes 2 --save rollout.png
```

- 입력: 손목 카메라 96×96 + 명령 문장(글자 24 개) + 서보 6 개 → 출력: 서보 목표 6 개 × 8 주기 (앞의 4 개만 실행하고 다시 본다)
- 모델: CNN 3 층 + FiLM (문장으로 채널 조절) → 공간 소프트맥스 (특징 지도 24×24 → 좌표) → MLP 행동 머리, 보조 머리 (지목한 물체 위치)
- 손실: L1 (행동 복제) + 0.5 × L1 (물체 위치, 보조 손실). 증강은 밝기만, 상태에 잡음
- 노트북에 GPU 가 없어 첫 합성곱을 16 채널로 줄이고 channels_last 로 돌린다 (강의 모델과 크기 비슷, 약 45 만 파라미터)

## B · 정책 서버 / 클라이언트

```
python policy_server.py --model mini_vla.pt --port 8000
python policy_client.py --sim --text "탁구공을 왼쪽 박스에 넣어줘"     # 시뮬레이터가 몸 역할 (통신 구조 확인)
```
안전 필터: NaN · 서보 범위 · 속도 제한 (12 °/주기, 그리퍼 40 °) · 작업 영역 (FK 끝점이 바닥 5 mm 아래면 정지) · 서버 2 초 무응답이면 정지.
실물 몸(`RealBody`)은 **아직 실물에서 확인하지 않았다**. 첫 시험은 팔을 띄운 자세에서 `--speed 0.5` 로.

## C · VLA 에이전트 (모듈형, 경진대회 점수는 여기서)

관측 → 계획 → 검증 → 실행 → 확인 → 보고. 확인 실패면 다시 관측하고 다시 잡는다 (최대 2 회).

```
python vla_agent.py "탁구공을 오른쪽 박스에 넣어줘"
python vla_agent.py "건전지 2개와 지우개 1개를 가운데 박스에 키트로 모으고, 원목 큐브는 왼쪽으로 옮겨" ^
    --scene battery,battery,eraser,wood_cube --fail 0.3 --save run.png
python vla_agent.py "불량품은 왼쪽, 정상품은 오른쪽으로 분류해" --scene pingpong,eraser,wood_cube --defect pingpong,eraser
python eval_commands.py --fail 0.3 --noise 4 --trials 50 --compare      # 모의 경진대회 (확인 없음 vs 확인 + 재시도)
```

- 로봇은 다섯 함수 `observe · pick · holding · place · home` (+ `release`) 로 감싼다. `SimRobot` 과 `RealRobot` 이 같은 이름을 가져
  에이전트 코드는 그대로 실물로 간다 (`RealRobot` 은 12주차 `homography_move` · `vision` 을 쓰는 틀이며 **실물 미확인**)
- 계획기 `planner_rule.py` 는 13주차 VLM 계획기의 대역: 별칭 · 개수 · 순서 · 조건 · 제외 · 나머지 · 불량 분류 · 되묻기 · 거부.
  사전에 없는 말에서는 무너진다. 13주차 계획기로 바꾸려면 `VLAAgent(robot, planner=make_plan)`
- 시간은 로봇 시계 (제어 주기 × 0.2 초 + 관측 1 초) 로 잰다. 명령당 3 분 제한
- 로그: `agent_log.jsonl` (단계마다 한 줄)

## 결과 (이 노트북에서 실제로 돌린 값)

결과는 `RESULTS.md` 참고 (미니 VLA 94 %, 에이전트 확인 + 재시도 L3 97 % · L4 96 % · L5 100 %).

주의: 이 노트북은 RAM 7.8 GB 라 시연 2,000 회(영상 1.8 GB)는 학습 중 스왑이 나서 매우 느리다. 1,000 회를 권장.

## 제미나이 계획기 (키는 다른 작업자 노트북에만)

계획기를 작은 HTTP 서버로 띄워 키를 가진 노트북에서만 제미나이를 부른다. 키는 그 노트북 환경변수에만 둔다
(채팅 · 파일 · GitHub 에 남기지 않는다). 서버가 없거나 응답이 늦거나 제미나이가 실패하면 **규칙 계획기**로 넘어간다.

키를 가진 노트북에 필요한 파일은 셋뿐 (표준 라이브러리만 사용, pip 설치 필요 없음, Python 3.7 이상):
`planner_server.py` · `planner_gemini.py` · `planner_rule.py`

```
# 키를 가진 노트북 (PowerShell)
$env:GEMINI_API_KEY = "<키>"                 # 이 창에서만 유효. 계속 쓰려면 시스템 환경변수로
python planner_server.py --port 8100        # 출력의 "다른 기기에서는 --planner-url http://<IP>:8100" 확인
# (선택) 모델 바꾸기: $env:GEMINI_MODEL = "gemini-2.5-flash"

# 이 노트북 (같은 와이파이)
python eval_commands.py --planner-url http://<IP>:8100 --trials 3      # 출처(gemini/rule) · 계획 시간 · 점수
python vla_agent.py "음료수 병만 빼고 다 왼쪽에 넣어" --scene vita500,battery,eraser --planner-url http://<IP>:8100
```

- 서버 창에 명령마다 `gemini  1234 ms  명령 -> ok [...]` 가 찍힌다. `rule` 이 찍히면 그 아래 줄에 이유 (키 · 한도 · 네트워크)
- 연결이 안 되면 키를 가진 노트북의 방화벽에서 8100 포트 (Python) 를 허용한다
- 인증이 없는 서버다. 같은 LAN 에서만 쓰고 공용망에 열지 않는다
- 계획에 걸린 실제 시간도 로봇 시계에 더해져 3 분 제한 채점에 들어간다
