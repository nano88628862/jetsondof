# WORK_PROGRESS (vlm_final_work) — 세션이 끊겨도 이어서 작업하기 위한 기록

작업본: ~/project/vlm_final_work (vlm_integrated_work 복사, 로컬 git, 원격 push 없음)
운영본 ~/project/vlm 은 수정하지 않음 (MANIFEST: _orig/MANIFEST.md5)

## 진행 순서 / 상태
- [x] 0. 작업본 생성 + git 기준선 (커밋 1e74dcb)
- [x] 0. 기준 테스트: tools/run_all_tests.sh -> 12 통과 / 0 실패 (log/baseline_tests.txt)
- [x] 0. import 시 하드웨어 초기화 여부: 핵심 13개 모듈 모두 없음 (dofbot_arm 만 import 시 I2C 초기화 - 테스트에서 미사용)
- [x] 1. 코드 감사 · P0 수정 (커밋 1ab1e30): 빈 결과 ok, 미확인=성공 버그, 계획/실제 명령 대조, 복구 복귀 무검증, go_look 경유점, 장애물 20mm 제거, 고정 20단계 보간, 시간 제한 없음, 예외 기록
- [x] 2. 충돌 회피: 박스 벽 구조 (box_config.json null=실측 필요) 완료. 설정 분리 · 성능 비교는 8번과 함께
- [x] 3. 사각지대 오프라인 탐색
- [x] 4. 객체 판별 · 연관
- [x] 5. L3/L4: 검증기 보강 + 112 명령 (과잉 거부 0, 놓침 47->6, 남은 6 = 박스 미지정 명령)
- [x] 6. L5: SensorError · 모터 명령 실패 안전 중단 · 미확인 분리, Mock 13 상황
- [x] 7. 시간 예산
- [x] 8. 200 가상 장면
- [x] 9. v10 모델 도구
- [x] 10. UI 상태 구조
- [x] 11. 배포 · 롤백 샌드박스
- [x] 12. 문서

## 추가 작업 (사용자 지시, 위 작업과 회귀 테스트가 모두 끝난 뒤 순차 진행)
- [~] 13. v10 모델 (전송 · 해시 · 클래스 순서 완료, 변환 · 비교는 촬영 종료 후): Windows 다운로드 nano_export_v10(1).zip -> 젯슨 전송 · 해시, 자원 확인 후 FP16 엔진 변환 (yolo11n_set_v10_fp16.engine),
          역직렬화 · 입출력 · 클래스 순서 · 저장 이미지 추론, v9 vs v10 비교, detect_web / VLA 모델 선택, 명령어 문서. v9 · 운영 코드 덮어쓰기 금지
- 원칙 (사용자 지시): 안전성과 작업 성공률 균형. 과잉 차단 · 시간 증가도 결함. 미실측 값은 설정으로 비교

## 2026-12-07 오후
- 최종 회귀 16/16, 운영본 해시 변경 없음
- 실제 로그 재계산: 기본 충돌 설정이 실제 완료 20 단계 중 10 개 차단 -> collision_config.competition.json (기본 아님)
- 보너스 ~/project/vlm_twin (Digital Twin, 시험 17 통과, 커밋 522f457)
- HANDOVER.md: 버전 비교 · 추천 구성 · 적용/롤백 · L1~L5 실제 시험
