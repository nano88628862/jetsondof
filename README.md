# jetsondof - DOFBOT + Jetson Nano 작업 모음

임베디드 멀티모달 AI 텀프로젝트. Jetson Nano(4 GB, JetPack 4.6, TensorRT 8.2) + DOFBOT 5축 로봇팔 + 손목 USB 카메라.
이 저장소는 Jetson 의 `~/project/sync_github.sh` 가 두 작업 폴더에서 **코드 · 설정 · 현재 모델만** 모아 올린 것이다.
사진 · 데이터셋 · CVAT ZIP · TensorRT 엔진(`.engine`, 보드마다 다시 빌드) · 로그 · 백업은 올리지 않는다.

## 폴더

| 폴더 | 내용 | 주요 파일 |
|---|---|---|
| `USB-Camera/custom/` | 촬영 · 라벨링 준비 · TensorRT 검출 웹 | `capture_web.py` (클래스별 촬영), `make_cvat_split.py` (8:1:1 분할), `trt_yolo.py` (TensorRT 추론), `detect_web.py` (실시간 검출 웹, :8081), `LABELING_GUIDE.md`, `models/` (ONNX, 클래스 yaml, 엔진 빌드 기록) |
| `vlm/` | DOFBOT 제어 · 캘리브레이션 · 집기/놓기 · 자연어(VLM) 명령 실행 | `dofbot_arm.py` (안전 계층), `dofbot_kin.py` (FK/IK), `calib_homography.py` + `H.npy` (픽셀 -> 베이스 mm), `homography_move.py` (검출 -> 집기 · 분류), `vision.py` (검출기 공통), `run_command.py` (자연어 명령 실행기), `validator.py` (계획 검증), `hold_confirm.py` (들어서 멈춤 + y/n 확인 · 재시도), `capture_web.py` (팔 5시점 촬영, :8090) |
| `vlm_final_work/` | 대회 개선본 (운영본 `vlm/` 과 별도, 배포 전 작업본) | `validator.py` (순서 · 수량 · 위험 · 파지 불가 검증), `robot_executor.py` (L5 실패 구분 · 180 s 예산 · `PATH_MODE` legacy = 운영 검증 경로 / guard = 충돌 회피 연구용), `exec_config.json`, `model_config.json` (v9/v10/v11 선택, `VLM_MODEL=v11`), `deploy_final.sh` / `rollback_final.sh`, `HANDOVER.md` · `TEST_REPORT.md` · `CHANGELOG.md`, `models_v10/` · `models_v11/` (ONNX · 클래스 yaml), `tools/fps_bench.py` (v9/v11 비교) |
| `vlm_twin/` | Digital Twin & Mission Control (연구용) | `twin_export.py` (실행 로그 -> 관제 페이지 HTML, FK · 경로 재계산), `mission_control.template.html` (SVG), `README_TWIN.md` |
| `brain/` | 노트북에서 도는 VLM 계획 서버 (Ollama `gemma3:4b`, 선택: Claude API) | `planner_server.py`, `system_prompt.txt` |

## 클래스 (현재 모델 `yolo11n_set_v7b`)
`Vita 500`, `battery`, `cube`, `defective item`, `eraser`, `paper cup`, `table tennis ball`
(불량품은 `defective item:ball / :cup / :vita` 처럼 하위 종류가 붙는다)

## 실행 흐름 (자연어 명령)
```
노트북: ollama (gemma3:4b) + brain/planner_server.py (127.0.0.1:8765)
노트북 -> Jetson 역방향 터널: ssh -N -R 8765:127.0.0.1:8765 nano8@<JETSON_IP>
Jetson: cd ~/project/vlm && python3 run_command.py "건전지를 들어서 멈춰" --go --no-image
        관측(LOOK) -> YOLO 검출 + H.npy -> 계획(JSON) -> validator 검증 -> 집기 -> [y/n] 확인
        y: 분류 규칙(homography_move.sort_box: 불량 -> 왼쪽 상자, 그 외 -> 오른쪽 상자)  n: 원위치 후 다른 후보
```
`--go` 없이 실행하면 계획만, `--sim` 은 모터 없이 같은 흐름. 모의 시험: `python3 test_hold_confirm.py`.

## 다시 만들기 (Jetson)
- TensorRT 엔진: `cd USB-Camera/custom/models && bash build_engine.sh yolo11n_set_v7b.onnx`
- 이 저장소 갱신: `bash ~/project/sync_github.sh -m "설명"`

## 14주차 · VLA 에이전트와 시뮬레이터 (2026-12-06 추가)

| 위치 | 내용 | 주요 파일 |
|---|---|---|
| `vlm/` (Jetson 실물) | 경진대회용 에이전트: 관측 -> 계획 -> 검증 -> **사전 점검** -> 집기 -> **잡기 확인 · 재시도** -> 놓기 -> 확인 | `vla_agent.py` (에이전트), `real_robot.py` (실물 다섯 함수 + `robot_executor` 사전 점검), `planner_rule.py` (규칙 계획기), `planner_client.py` / `planner_gemini.py` (제미나이 계획 서버, 실패하면 규칙 계획기) |
| `sim14/` (노트북) | MuJoCo 운동학 시뮬레이터 (실물 치수: `dofbot_kin` 링크 길이, 손목 카메라 실측 위치 · 화각), 미니 VLA (End-to-End 모방학습), 모의 경진대회 | `sim_env.py`, `collect_demo.py`, `mini_vla.py`, `train_bc.py`, `eval_policy.py`, `play.py`, `robot_api.py`, `eval_commands.py`, `planner_server.py`, `README.md`, `RESULTS.md` |

```
# Jetson (~/project/vlm, 카메라를 쓰는 다른 프로그램은 먼저 끌 것)
python3 vla_agent.py "지우개를 오른쪽 박스에 넣어" --real --dry       # 관측 · 계획 · 사전 점검만
python3 vla_agent.py "지우개를 오른쪽 박스에 넣어" --real             # 실제 구동
python3 vla_agent.py "..." --real --scan --planner-url http://<키 노트북 IP>:8100
python3 vla_agent.py x --real --measure-hold                         # 물체별 그리퍼 문턱값 (hold_thresholds.json)

# 노트북 (sim14/, pip install mujoco numpy pillow torch)
python eval_commands.py --fail 0.3 --noise 4 --trials 50 --compare   # 모의 경진대회
python play.py                                                       # 미니 VLA 를 3D 창으로
```
결과 (sim14/RESULTS.md): 미니 VLA 성공률 94 % (시뮬레이터), 에이전트 확인 + 재시도 L3 97 % · L4 96 % · L5 100 % (파지 실패 30 %).
실물: 지우개 -> 오른쪽, 탁구공 -> 왼쪽 (--scan) 성공. 제미나이 API 키는 저장소에 두지 않는다 (키를 가진 노트북의 환경변수 `GEMINI_API_KEY`).
