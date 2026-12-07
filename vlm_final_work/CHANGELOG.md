# CHANGELOG — vlm_final_work (운영본 대비)

운영본 원본 해시: `_orig/MANIFEST_FINAL.md5`. 로컬 git (원격 push 없음): `git log --oneline`.
운영본 대비 변경 줄 수 (diff, 줄바꿈 무시): multi_view 218 · robot_executor 364 · command_web 55 · vision 37 · validator 72 · run_command 3.
**변경하지 않은 파일**: homography_move.py, grasp_params.json, H.npy, dofbot_arm.py, dofbot_kin.py, view_planner.py, observe_poses.py, capture_web.py, real_robot.py, vla_agent.py, vla_bridge.py, USB-Camera/custom/* (팀원 담당 · 캘리브레이션 · 운영 모델)

## 이전 작업본에서 이어받은 것 (vlm_integrated_work = 충돌 회피 + 클래스 확정)
- collision_guard.py: 장애물 지도, 경로 후보, 구간 충돌 검사, 로그
- multi_view.py: 가중 클래스 확정 (CLASS_CONF 등), 잘림 2단계, 다른 클래스 · 잘린 검출 병합 제한, 중복 조각 정리, hold
- robot_executor.py: 충돌 회피 연결, 경로 막힘 · 보류 물체 L2 미루기, 회전 재확인 (rotate_safe)
- command_web / run_command / vision: 카메라 노출 옵션, 계획기 근거 필드 제외

## 이번 작업 (final) — 커밋 순
| 커밋 | 파일 | 내용 | 이유 |
|---|---|---|---|
| 1ab1e30 | robot_executor, collision_guard, command_web | 빈 결과 ok 금지, 미확인 분리, 실제 명령=계획 순서 대조 (ArmProxy expect), 복구 복귀 경로 검사 (safe_return), go_look 경유점 실패 시 정지, 놓은 뒤 상승 실패 반영, 장애물 대상 식별, 적응형 보간, 180 s 시간 예산, 예외 기록 | 감사 P0 1~10 |
| 199be2f | collision_guard, box_config.json | 박스 벽 검사 구조 (null = 실측 필요, 생략) | 감사: 벽 · 적재물 |
| 738eb36 | validator, robot_executor, tests | 검증기 순서 · 수량 · 위험 · 파지 불가, SensorError · 모터 실패 안전 중단, L5 Mock, NL 112 명령 | 감사 11 · 12 · 17~20 |
| f83e543 | multi_view | 같은 사진 근거 있을 때만 조각 흡수, 없으면 불확실 중복 | 실제 별개 물체 삭제 위험 |
| 03c8bd2 | vision, model_config.json, tools/model_check.py | 모델 선택 분리 (기본 v9), 모델 검사 · 비교 도구 | v10 준비 |
| 6b09f67 | command_web, tests/test_ui_state.py | UI: YOLO 모델 · 경과 / 180 s · 실행 결과 · 복귀 검사 · 물체 상태 열. **통합본 camera_ctrl NameError 수정** | 감사 13, UI |
| 67b4657 | robot_executor, collision_guard, *_config.json | 조정값 설정 분리 (물리 한계는 고정) | 사용자: 미실측 값을 확정값처럼 쓰지 말 것 |
| 6be5b59 | deploy_final.sh, rollback_final.sh | 사전 검사 · 전체 백업 · 스테이징 · 자동 원복 · 해시 확인 | 배포 요구 |
| ba78230 | robot_executor, exec_config.json, command_web, tests | PATH_MODE: legacy (대회 기본) = 운영본과 같은 기존 경로 · 사전 점검, collision_guard 미사용 / guard = 연구용. 실제 로그 153 단계 서보 순서 동일 | 실제 구동 L4 전 경로 차단 · 재계산 성공 50 % 차단 |

## 동작이 달라지는 점 (운영 반영 시 알아둘 것)
- 결과 확인 불가 → 이전 'ok' 에서 '미확인' (성공 개수 감소처럼 보일 수 있음)
- (legacy 기본) 경로 막힘은 생기지 않음. 보류 · 불확실 중복으로 실행하지 않는 물체가 생김 (모터 명령 없음). 과잉 여부는 TEST_REPORT 의 가상 장면 비교 참고
- 명령 180 s 예산: 남은 시간 < OBJECT_BUDGET_S (가정 45 s) 이면 다음 물체를 시작하지 않음
- 복구 · 복귀 경로도 물리 한계 (서보 범위 · 작업대 · 베이스) 검사 (guard 모드는 장애물 충돌까지) → 위험하면 LOOK 으로 가지 않고 현재 자세에서 정지 (사람이 확인)
- VLA 카메라 exposure_auto_priority 기본 0 (detect_web 과 같게)
- 검증기가 순서 · 수량 · 위험 · 파지 불가 계획을 거부 → 계획기 재요청 · 되묻기
