# HANDOVER — 대회 직전 인수인계 (2026-12-07)

작업본: `~/project/vlm_final_work` (로컬 git, push 없음) · 보너스: `~/project/vlm_twin` · 운영본 `~/project/vlm` **변경 없음** (해시 확인).
상세: TEST_REPORT · COLLISION_ANALYSIS · AUDIT_REPORT · CHANGELOG · DEPLOY_GUIDE · DEMO_CHECKLIST · PRESENTATION_NOTES.

## 0. 한눈에 보는 상태
| 구분 | 항목 |
|---|---|
| **구현 완료** | 감사 P0 13 건 수정, 검증기 (순서 · 수량 · 위험 · 파지 불가), L5 실패 구분 (센서 · 모터 · 미확인), 180 s 예산, 충돌 회피 (적응형 보간 · 대상 식별 · 복귀 경로 검사 · 명령 순서 대조 · 박스 벽 구조), 불확실 중복, 설정 분리, 모델 선택 (v9/v10), UI 상태, 배포 · 롤백 스크립트, Digital Twin 관제 페이지 |
| **비구동 검증 완료** | 회귀 16/16, NL 112 명령 (과잉 거부 0, 놓침 47→6), L5 Mock 13, 가상 장면 200 + 민감도 100, 실제 로그 43 회 재현 (클래스) · 178 회 재계산 (충돌), 배포 샌드박스 4 경로, Twin 시험 17 + 브라우저 렌더링 (오류 0) |
| **실제 검증 필요** | 개선본 전체 (모터 구동 안 함), 물체당 실제 시간 (OBJECT_BUDGET_S 45 가정), 그리퍼 폭 · 박스 벽 치수, 회전 재확인, v10 엔진 |
| **미해결** | v10 엔진 변환 · v9 비교 (촬영 중 GPU 대기), 회전 사각지대 (자동 안전 증명 불가 → 운영 규칙), 박스 미지정 명령 6 건 (계획기가 박스를 임의 선택), 비타500 재검출 실패 (실제 실패 1 위, 원인 미확정) |

## 1. 실제 로그가 말해 주는 것 (가장 중요)
> 2026-12-07 결정: 충돌 회피 (collision_guard) 를 대회 구성에서 제외 -> PATH_MODE legacy (커밋 ba78230). 0 mm 설정 방식 (collision_config.competition.json) 은 쓰지 않음 (연구용 기록으로만 보존).

운영본 실제 구동 기록 (vlm_runs.jsonl, 11-26 ~ 12-06) 의 구동 단계 46 개:
- **실패 원인 1 위는 인식 · 재검출** — 파지 직전 '40 mm 안에서 다시 못 찾음' 12 건 (그중 비타500 8), 회전 관측 좌표 파지 차단 6 회, 파지 3 회 실패 3, 화면 가장자리 2. **충돌로 실패한 기록은 없다.**
- **개선본 충돌 검사 (기본 33 mm) 는 실제로 완료된 20 단계 중 10 개를 막았을 것** (Twin 재계산). 여유를 15 mm 로 줄여도 5 개.
  원인: 물체 크기 모델이 보수적 (비타500 반경 26 · 높이 128), 이웃 물체끼리 모델상 '겹침' → 들어 올리는 순간 차단, LOOK 에서 첫 이동 구간.
- 설정만 `ARM_R 0 · COORD_ERR 0 · HELD_GAP 끔` 으로 하면 실제 완료 20 단계 모두 통과, 팔 중심선이 물체 모델 안으로 들어가는 경로만 막는다
  → `collision_config.competition.json` (기본 아님) 으로 준비.

## 2. 세 버전 기능 비교
| 기능 | 운영본 (vlm) | 통합본 (vlm_integrated_work) | 최종 개선본 (vlm_final_work) |
|---|---|---|---|
| 실제 구동 검증 | **있음** (178 회 로그) | 없음 | 없음 |
| 충돌 회피 | 없음 (기존 경로 · 높이 규칙) | 장애물 원기둥 · 후보 경로 (고정 20 단계 보간) | + 적응형 보간, 대상 식별, 복구 경로 검사, 명령 순서 대조, 박스 벽 구조, 설정 파일 |
| 클래스 판정 | 다수결 | 가중 투표 · 잘림 2 단계 · 보류 | + 근거 없는 조각 흡수 금지 (불확실 중복, 수량 제외 · 장애물 유지) |
| 검증기 | id · 박스 · 종류 · 제외 | 같음 | + 순서 · 수량 · 위험 · 파지 불가 (놓침 47→6, 과잉 거부 0) |
| 결과 보고 | 상자 안 확인 없이 ok 가능 | 같음 | 미확인 분리, 빈 결과 ok 금지, sensor_error · aborted 구분 |
| 시간 | 제한 없음 | 없음 | 180 s, 물체 시작 전 남은 시간 확인 |
| 웹 | 운영 중 | camera_ctrl NameError (버그) | 수정 + YOLO 모델 · 경과 시간 · 결과 · 복귀 검사 · 물체 상태 |
| 모델 선택 | v9 고정 (vision.py) | 같음 | model_config.json / VLM_MODEL=v10 |
| 작업 능력 영향 | 기준 | — | 충돌 검사 기본값: 실제 성공 50 % 차단 위험 / 보류 · 불확실 중복: 물체 일부 미실행 / 45 s 예산: 마지막 물체 생략 가능 |

## 3. 대회 추천 구성
**A안 (기본 · 권장): 운영본 그대로 + 모델만 선택.** 실제 구동으로 검증된 유일한 구성. v10 은 엔진 변환 · 비교에서 v9 보다 나쁘지 않을 때만.
**B안 (오전 리허설 통과 시에만): 최종 개선본 (PATH_MODE legacy = 운영 검증 기존 경로, 충돌 회피 미사용).** 얻는 것: 검증기 강화 (잘못된 계획 실행 방지), 정직한 결과 표시, 180 s 관리.
잃을 수 있는 것: 미검증 코드 경로, 보류 물체 (회전 재확인 없으면 건너뜀), 시간 예산 가정. 리허설 (아래 5 의 L2 · L3 · L4 각 1 회) 에서
예상치 못한 차단 · 중단이 한 번이라도 나오면 **즉시 롤백하고 A안**.
어느 쪽이든: 물체 간격 ≥ 4 cm 로 배치 (가상 · 실제 모두 촘촘하면 실패), 베이스 앞 13 cm 비우기, 명령에 박스를 명시.

## 4. 적용 방법 — 모델만 / 전체 코드 (각각 롤백)
### 4-1. 모델만 교체 (운영 코드 유지) — v10 엔진 검증 후에만
```bash
# 전제: ~/project/vlm_final_work/models_v10/yolo11n_set_v10_fp16.engine 변환 · 비교 완료 (DEPLOY_GUIDE 5)
M=~/project/USB-Camera/custom/models
for f in yolo11n_set_v10_fp16.engine data_set_v10.yaml; do [ -e $M/$f ] && echo "이미 있음: $f" || cp -p ~/project/vlm_final_work/models_v10/$f $M/; done
# (a) 일반 검출 (detect_web): 코드 변경 없음, 인자로 선택
cd ~/project/USB-Camera/custom && python3 detect_web.py --engine models/yolo11n_set_v10_fp16.engine --yaml models/data_set_v10.yaml
# (b) VLA 운영본 (vision.py 두 줄, 백업 후)
cd ~/project/vlm && cp -p vision.py vision.py.bak_v9
sed -i 's#"models/yolo11n_set_v9_fp16.engine"#"models/yolo11n_set_v10_fp16.engine"#; s#"models/data_set_v9.yaml"#"models/data_set_v10.yaml"#' vision.py
python3 -c "import vision as V; print(V.YOLO_ENGINE, V.YOLO_YAML)"     # v10 두 줄 확인
```
롤백: `cd ~/project/vlm && cp -p vision.py.bak_v9 vision.py` (detect_web 은 인자 없이 실행하면 v9). v9 파일은 그대로 있으므로 언제든 복귀.
※ 4-1 (b) 를 한 상태에서는 deploy_final.sh 가 '운영본 해시 다름' 으로 멈춘다 → 먼저 롤백 후 4-2.

### 4-2. 전체 개선 코드 적용 (B안)
```bash
pgrep -af "command_web|run_command|real_robot|vla_agent"     # 실행 중이면 웹에서 정지 후 Ctrl+C
cd ~/project/vlm_final_work && bash deploy_final.sh          # 해시 확인 · 백업 · 스테이징 · 시험 · 실패 시 자동 원복
cd ~/project/vlm && python3 -c "import robot_executor as RE; print(RE.PATH_MODE)"   # legacy 확인 (exec_config.json)
cd ~/project/vlm && python3 command_web.py                   # Dry-run 먼저
# 모델: VLM_MODEL=v10 python3 command_web.py  (기본 v9)
```
롤백: `pkill -f "python3 command_web.py"; cd ~/project/vlm_final_work && bash rollback_final.sh` (백업 복원 + 새 파일 삭제 + 해시 확인).
연구용 충돌 회피로 실행: `VLM_PATH_MODE=guard python3 command_web.py` (실제 구동 미검증, 대회 사용 안 함).

## 5. 실제 장비 테스트 (L1 → L5, 순서대로) — 접속: `ssh -N -L 8095:127.0.0.1:8095 nano8@<젯슨IP>` → http://127.0.0.1:8095
| 단계 | 명령 | 기대 결과 | 실패 시 |
|---|---|---|---|
| 0 준비 | `pgrep -af "capture_web\|detect_web\|testset_web"` → 촬영 서버 종료 (Ctrl+C) · `cd ~/project/vlm && python3 tools/pose_move.py look --go` | 카메라 비점유, 팔 LOOK | 카메라 점유 → 해당 프로그램 종료 |
| L1 검출 | `cd ~/project/USB-Camera/custom && python3 detect_web.py` (v10: `--engine models/yolo11n_set_v10_fp16.engine --yaml models/data_set_v10.yaml`) → http://<젯슨IP>:8081 | 7 클래스 박스 · FPS 표시, 가장자리 탁구공이 종이컵으로 안 바뀜 | 엔진 오류 → 인자 없이 (v9). 오검출 → `--conf 0.75` 유지 |
| L2 고정 분류 | `cd ~/project/vlm && python3 command_web.py --allow-go` → 웹 'L2 고정 분류' → Dry-run 먼저 → 실행 | 비타500 · 종이컵 → 오른쪽, 나머지 정상 → 왼쪽, 불량 제외. 4~6 개 180 s 안 | '찾지 못함' → 물체 간격 · 조명 확인 후 재시도. 파지 실패 → grasp 파라미터는 팀원 담당 |
| L3 단일 | 웹 자연어: `탁구공을 왼쪽 박스에 넣어` · `비타500을 들고 있어` · `불량품을 오른쪽 박스에 넣어` | 검증 '통과' → 실행 → 결과 ok (상자 안은 '미확인' 표시가 정상, 개선본) | 검증 거부 → 명령 다시 말하기 (박스 명시). 재검출 실패 → 물체를 화면 중앙 쪽으로 |
| L4 복합 | `건전지는 왼쪽, 종이컵은 오른쪽에 넣어` · `큐브 2개를 왼쪽에 넣고 지우개는 빼` · `먼저 탁구공을 오른쪽에 넣고 그 다음 비타500을 왼쪽에 넣어` | 계획 순서 · 수량 · 제외가 명령과 같음 (개선본은 틀리면 자동 거부) | partial → 웹 표에서 실패 물체만 다시 명령 |
| L5 상태 | `불량품이 있는지 확인하고 오른쪽 박스에 넣어` · `찌그러진 컵을 오른쪽에 넣어` | 검사기 결과 (quality · defect_kind) 표시 후 실행 | inspect_error → 계획기 · 네트워크 확인 (L3 방식으로 대체) |
| 정지 | 실행 중 웹 '정지' | 다음 명령 전에 멈춤, LOOK 외 명령 없음 | 멈추지 않으면 전원 차단 |
| 측정 (B안만) | 스톱워치로 물체 1 개 시간 → `exec_config.json` OBJECT_BUDGET_S | 실측값 기록 | — |

## 6. v10 (미진행 — 촬영이 끝나면 순서대로)
`free -m; pgrep -af python3` (capture_web · command_web 종료 확인) → DEPLOY_GUIDE 5 (2)~(4): trtexec FP16 변환 (5~15 분, 전원 모드 변경 없음) →
`tools/model_check.py engine` → `compare` (저장 사진 60 장, v9 vs v10: 검출 수 · 클래스별 신뢰도 · 누락 · 오검출 · 속도). 측정 전에는 v10 이 낫다고 판단하지 않는다.

## 7. 보너스: Digital Twin & Mission Control (`~/project/vlm_twin`, README_TWIN.md)
`bash run_twin.sh` → `build/mission_control.html` 을 노트북 브라우저로 연다 (Jetson 서버 불필요). 발표: `#run=example-1&play=1` (대체 경로 자동 재생), `#tab=summary`.
실제 로그 · 재계산 · 예시 · 미확인을 배지로 구분. 운영 코드 · 안전 계층 · 기존 웹 변경 없음.
