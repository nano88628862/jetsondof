# DOFBOT L1 - Jetson Nano 작업 모음 (dofbot-l1 브랜치)

임베디드 멀티모달 AI 텀프로젝트. Jetson Nano(4 GB, JetPack 4.6, TensorRT 8.2) + DOFBOT 5축 로봇팔 + 손목 USB 카메라.
이 브랜치는 Jetson 의 `~/project/sync_github.sh` 가 두 작업 폴더에서 **코드 · 설정 · 현재 모델만** 모아 올린 것이다.
사진 · 데이터셋 · CVAT ZIP · TensorRT 엔진(`.engine`, 보드마다 다시 빌드) · 로그 · 백업은 올리지 않는다.

## 폴더

| 폴더 | 내용 | 주요 파일 |
|---|---|---|
| `USB-Camera/custom/` | 촬영 · 라벨링 준비 · TensorRT 검출 웹 | `capture_web.py` (클래스별 촬영), `make_cvat_split.py` (8:1:1 분할), `trt_yolo.py` (TensorRT 추론), `detect_web.py` (실시간 검출 웹, :8081), `LABELING_GUIDE.md`, `models/` (ONNX, 클래스 yaml, 엔진 빌드 기록) |
| `vlm/` | DOFBOT 제어 · 캘리브레이션 · 집기/놓기 · 자연어(VLM) 명령 실행 | `dofbot_arm.py` (안전 계층), `dofbot_kin.py` (FK/IK), `calib_homography.py` + `H.npy` (픽셀 -> 베이스 mm), `homography_move.py` (검출 -> 집기 · 분류), `vision.py` (검출기 공통), `run_command.py` (자연어 명령 실행기), `validator.py` (계획 검증), `hold_confirm.py` (들어서 멈춤 + y/n 확인 · 재시도), `capture_web.py` (팔 5시점 촬영, :8090) |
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
- 이 브랜치 갱신: `bash ~/project/sync_github.sh -m "설명"`
