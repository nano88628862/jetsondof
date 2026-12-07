# DEMO_CHECKLIST — 대회 전 실제 구동 체크리스트

이 작업본의 변경은 **비구동 시험만 통과**했다. 아래는 사용자가 실제 장비로 확인해야 하는 순서다.
각 항목은 통과 / 실패 / 값 을 적어 두고, 실패하면 rollback_final.sh 로 되돌린다.

## A. 시작 전 (매번)
- [ ] 젯슨 네트워크 (home / phone / school) 와 IP 확인, SSH 접속
- [ ] 카메라를 쓰는 다른 프로그램 종료 (capture_web · detect_web · testset_web) — `pgrep -af "capture_web|detect_web|testset_web"`
- [ ] 팔 LOOK: `cd ~/project/vlm && python3 tools/pose_move.py look` (계획만) → 필요하면 `--go`
- [ ] 작업대: 보정판 위치 (마커 68~87 이 LOOK 화면에), 박스 좌 · 우 위치
- [ ] 베이스 앞 (반경 약 130 mm) 에 키 큰 물체 없음 — 회전 재관측 시 그리퍼 끝 (55 mm) 이 지나감
- [ ] 모델: `python3 -c "import vision as Vi; print(Vi.YOLO_MODEL, Vi.YOLO_ENGINE)"`

## B. 배포 직후 1 회 (실측 · 보정)
- [ ] Dry-run 으로 L2 / L3 한 번씩: 경로 선택 로그 `tail -n 3 log/collision_plan.jsonl` (후보 · 거부 이유 · 계획 시간)
- [ ] 물체 하나 실제 집기 · 놓기 시간 측정 (스톱워치) → `exec_config.json` 의 OBJECT_BUDGET_S (현재 가정 45 s) 조정
- [ ] 박스 벽 치수 (중심 · 바깥 반폭 · 높이 mm) 실측 → `box_config.json` 기록 (지금은 null = 벽 검사 생략)
- [ ] 그리퍼 손가락 벌림 폭 · 링크 두께 실측 → `collision_config.json` ARM_R (현재 25 = 기존 view_planner.CLEARANCE) 검토
      `python3 tools/sim_scenes.py --n 200` 으로 값별 완료율 · 위험 승인율 비교 후 결정
- [ ] 복구 경로: 빈손 재시도 (그리퍼만 닫히게 빈 자리 집기) 1 회 → 웹 상태 '복귀 검사' 표시, 팔이 검사한 경로로 LOOK
- [ ] 시간 제한: 물체 4~5 개 L2 → 남은 시간 < 물체 예산일 때 다음 물체를 시작하지 않고 timeout 으로 끝나는지
- [ ] 클래스 보류: 화면 가장자리 탁구공 → '보류 (파지 전 재확인)' → 실제 구동 + '회전 경로 확인' 켜고 재확인 회전이 되는지
- [ ] 카메라 노출: `--exposure-priority 0` (기본) 에서 detect_web 과 같은 밝기인지

## C. L1~L5 시연 리허설 (180 s 안)
- [ ] L1 검출: detect_web (v9 / v10 각각 `--engine` `--yaml`)
- [ ] L2 고정 분류 (비타500 · 종이컵 → 오른쪽, 나머지 정상 → 왼쪽, 불량 대상 아님): 4~6 개, 총 시간 기록
- [ ] L3 단일 명령 3 종 (이동 · 들고 정지 · 불량품 분류)
- [ ] L4 복합 명령 (순서 · 수량 · 제외): 검증기가 순서 · 수량 오류 계획을 거부하는지 웹 '검증' 칸 확인
- [ ] L5 상태 질문 (inspector) · 결과 확인 표시 (원래 자리 비었음 / 상자 안 미확인)
- [ ] 정지 버튼: 이동 중 정지 → 다음 명령 전에 멈추고 LOOK 외 명령 없음

## D. 문제 시
- 웹 '실행 결과' 가 sensor_error → 카메라 연결 · 다른 프로그램 점유 확인
- aborted '모터 명령 실패' → 서보 범위 · 전원 · I2C (서보 읽기 실패 재시도)
- '경로 막힘' 이 잦음 → 배치 간격 확인, collision_config 값 비교 (sim_scenes) — 안전 한계는 바꾸지 말 것
- 즉시 원복: `cd ~/project/vlm_final_work && bash rollback_final.sh`
