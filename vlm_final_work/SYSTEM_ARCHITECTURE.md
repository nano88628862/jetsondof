# SYSTEM_ARCHITECTURE — 응팔 VLA 스마트 제조 셀 (vlm_final_work 기준)

## 1. 장비 · 프로세스
```
[노트북 브라우저] --SSH 포워딩--> [Jetson Nano]
                                   ├─ command_web.py  (VLA 웹 서버, 포트 8095, 작업 스레드 1개 = 카메라 · 팔 단독 사용)
                                   ├─ capture_web.py  (사진 수집 웹, 포트 8090)  ※ 카메라는 한 프로그램만 열 수 있음
                                   ├─ USB-Camera/custom/detect_web.py (일반 검출 확인용)
                                   └─ TensorRT YOLO11n 엔진 (USB-Camera/custom/models, trt_yolo.TrtYolo)
[계획기 서버] planner_gemini / planner_rule  <-- HTTP (PLANNER_TIMEOUT 60 s) --
```

## 2. 명령 하나의 데이터 흐름 (command_web.Worker._pipeline → robot_executor.Executor)
```
자연어 명령
 └► 팔 자세 확인 (RC.pose_error, LOOK 3도 이내)
 └► 관측: robot_executor.vote_observe  (LOOK 2~3장, multi_view.vote_groups: 가중 클래스 투표 · 좌표 중앙값)
      └ 필요 시 자동 다중 관측 (L4형 명령 · 대상 미검출 · 잘림 · 클래스 충돌): multi_view.Scanner.scan
        (LOOK → BASE_LEFT 110 → BASE_RIGHT 70, 회전 전 sweep_check) → multi_view.fuse (자세 간 연관 · 클래스 확정)
 └► 장면 → 계획기 (LLM / 규칙) → JSON 계획 {status, steps[{action place|hold, object_id, box}]}
 └► validator.validate (형식 · id · 박스 · 종류 · 제외 · hold 위치 + [final] 순서 · 수량 · 위험 · 파지 불가)
 └► Executor.run_steps / run_l2  (명령 시작 기준 180 s 시간 예산, 물체마다 need_time)
      물체마다 grasp():
        relocate: LOOK 재검출 (locate) → 클래스 보류 · 심한 잘림이면 다른 자세 재확인 (rotate_safe → rot_locate)
        plan_motion: HM.plan_pick (IK) · HM.plan_travel (이동 높이)
        collision_guard.choose: 후보 경로 (기존 / 높이 상향 / LOOK 상승 / 좌우 우회) 를 단계별로
            ① 기록 전용 팔 (ArmProxy motion=False) 로 서보 순서 생성
            ② check_prims (서보 범위 · 작업대 높이 · 베이스 기둥, 적응형 보간)
            ③ check_collision (팔 · 그리퍼 · 카메라 · 쥔 물체 vs 장애물 원기둥 · 박스 벽)
        실제 실행: ArmProxy(motion=True, expect=계획 순서) → 계획과 다른 명령은 보내기 전에 중단
        check_hold (그리퍼 서보) → seq_place → ensure_look → verify_gone (원래 자리 재관측)
 └► 결과: ok / 미확인 / 실패 / 보류 / 경로 막힘 / timeout / sensor_error / aborted / error, 웹 상태 · log
```

## 3. 모듈 역할 (주요)
| 모듈 | 역할 | 이번 작업 변경 |
|---|---|---|
| command_web.py | 웹 · 작업 스레드 · 계획기 호출 · 자동 다중 관측 판단 | 시간 예산 전달, UI 상태 필드, 카메라 노출 옵션, 계획기에 근거 필드 미전송 |
| robot_executor.py | 공통 실행기 (L2~L5) | P0 안정성, 충돌 회피 연결, 보류 재확인, 시간 예산, L5 실패 구분 |
| collision_guard.py (신규) | 장애물 지도 · 경로 후보 · 충돌 판정 | 대상 식별, 적응형 보간, 박스 벽, 설정 파일 |
| multi_view.py | 회전 다중 관측 · 투표 · 연관 | 가중 클래스 확정, 잘림 2단계, 병합 규칙, 불확실 중복 |
| validator.py | 계획 의미 검증 | 순서 · 수량 · 위험 · 파지 불가 |
| vision.py | 카메라 · 검출기 | 모델 선택 (model_config.json), 노출 설정 함수 |
| run_command.py | 터미널 실행 · 관측 함수 | 노출 옵션 |
| homography_move.py · grasp_params.json · H.npy | 좌표 · IK · 파지 값 (팀원 담당) | **변경 없음** |
| view_planner.py · dofbot_kin.py · dofbot_arm.py | 기구학 · 안전 계층 (_send) | **변경 없음** |

## 4. 설정 파일 (조정 가능한 판정 기준 vs 물리 한계)
| 파일 | 내용 | 성격 |
|---|---|---|
| collision_config.json | ARM_R 25, COORD_ERR_MM 8, HELD_GAP_MM 10, SEG_STEP_DEG 2.5 | 조정값 (실측 전 가정) |
| exec_config.json | JOB_TIME_LIMIT 180, OBJECT_BUDGET_S 45, MAX_RETRY 2 | 조정값 (물체 예산은 가정) |
| class_vote.json | CLASS_CONF 0.75 등 클래스 확정 가중치 | 조정값 |
| box_config.json | 박스 벽 치수 (null = 실측 필요, 검사 생략) | 실측 필요 |
| model_config.json | VLA 모델 v9 / v10 선택 (기본 v9) | 운영 선택 |
| view_planner Z_MIN · BASE_R, 서보 범위, dofbot_arm._send | 작업대 · 베이스 · 관절 한계 | **물리 한계 (코드 고정)** |
