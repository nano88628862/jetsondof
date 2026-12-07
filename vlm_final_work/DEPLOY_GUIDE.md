# DEPLOY_GUIDE — 배포 · 실행 · 검증 · 롤백 (Jetson 에서 순서대로)

> 실제 하드웨어 확인 (DEMO_CHECKLIST B) 전에는 운영 배포를 권하지 않는다. 아래 0~1 은 지금도 안전하게 실행 가능.

## 0. 작업본 비구동 검증 (모터 · 카메라 없음)
```bash
cd ~/project/vlm_final_work
bash tools/run_all_tests.sh                       # 전체 회귀 (약 2 분)
python3 tests/test_nl_commands.py                 # L3/L4 112 명령
python3 tools/sim_scenes.py --n 200               # 충돌 설정 비교 (약 20 분, CPU 1 코어)
python3 tools/class_replay.py && python3 tools/hold_analysis.py   # 기존 로그 43 회 재현
python3 tools/blindspot_search.py                 # 회전 사각지대 대안 (계산만)
```

## 1. 설정 비교 (조정값만, 물리 한계는 코드 고정)
```bash
cd ~/project/vlm_final_work
cat collision_config.json exec_config.json class_vote.json box_config.json model_config.json
# 예: 여유 반경 비교는 tools/sim_scenes.py 의 CONFIGS 와 TEST_REPORT 표 참고 후 collision_config.json 수정
```

## 2. 운영 배포 (사용자 승인 후)
```bash
pkill -f "python3 command_web.py"                 # (실행 중이면 사용자가 직접 종료)
cd ~/project/vlm_final_work && bash deploy_final.sh
# 중단 조건: 운영본 6 파일 해시 불일치 · 새 파일 이미 있음 · command_web/run_command/real_robot/vla_agent 실행 중
# 실패 시 자동 원복 + 해시 확인. 성공 시 백업 경로 출력 (~/project/vlm/_backup_final_*)
```

## 3. 실행 (기존 방식 유지)
```bash
cd ~/project/vlm
python3 command_web.py                            # Dry-run 만
python3 command_web.py --allow-go                 # 실제 구동 허용 (기존과 같음)
#   선택: --exposure-priority keep|0|1 (기본 0 = detect_web 과 같은 노출), --class-conf 0.75
VLM_MODEL=v10 python3 command_web.py --allow-go   # v10 모델로 (엔진 준비 후, 아래 5)
노트북: ssh -N -L 8095:127.0.0.1:8095 nano8@<젯슨IP>  -> http://127.0.0.1:8095
```

## 4. 롤백
```bash
pkill -f "python3 command_web.py"
cd ~/project/vlm_final_work && bash rollback_final.sh     # 백업 복원 + 새 파일 삭제 + 해시 확인
```

## 5. v10 모델 (변환 · 검증 · 선택 · 롤백)
결과는 아래 'v10 결과' 와 TEST_REPORT 참고. v9 파일과 운영 코드는 덮어쓰지 않는다.
```bash
# (1) Windows -> Jetson 전송 (Windows PowerShell)
scp "$env:USERPROFILE\Downloads\nano_export_v10.zip" nano8@<젯슨IP>:~/project/vlm_final_work/models_v10/
# (2) 압축 풀기 · 해시 (Jetson)
cd ~/project/vlm_final_work/models_v10 && unzip -o nano_export_v10.zip && sha256sum *
# (3) 자원 확인 후 FP16 엔진 변환 (기존 v9 와 같은 옵션, 전원 모드 변경 없음, 5~15 분)
free -m; df -h ~; pgrep -af python3
/usr/src/tensorrt/bin/trtexec --onnx=yolo11n_set_v10.onnx --saveEngine=yolo11n_set_v10_fp16.engine --fp16 --workspace=1024 \
    > build_v10.log 2>&1; tail -5 build_v10.log
# (4) 검증
cd ~/project/vlm_final_work
python3 tools/model_check.py info --onnx models_v10/yolo11n_set_v10.onnx --yaml models_v10/data_set_v10.yaml --engine models_v10/yolo11n_set_v10_fp16.engine
python3 tools/model_check.py engine --engine models_v10/yolo11n_set_v10_fp16.engine --yaml models_v10/data_set_v10.yaml
M=~/project/USB-Camera/custom/models
python3 tools/model_check.py compare --a $M/yolo11n_set_v9_fp16.engine:$M/data_set_v9.yaml \
    --b models_v10/yolo11n_set_v10_fp16.engine:models_v10/data_set_v10.yaml --images ~/project/vlm/retrain_raw/images --n 60
# (5) 운영 모델 폴더에 '추가' (덮어쓰기 아님 - 같은 이름이 있으면 멈춤)
for f in yolo11n_set_v10_fp16.engine yolo11n_set_v10.onnx data_set_v10.yaml; do [ -e $M/$f ] && echo "이미 있음: $f" || cp -p models_v10/$f $M/; done
# (6) 선택
#   VLA: VLM_MODEL=v10 python3 command_web.py   또는 model_config.json "active": "v10"
#   일반 검출: cd ~/project/USB-Camera/custom && python3 detect_web.py --engine models/yolo11n_set_v10_fp16.engine --yaml models/data_set_v10.yaml
# (7) 롤백: VLM_MODEL 없이 실행 (기본 v9) / model_config.json "active": "v9" / detect_web 는 인자 없이 (기본 v9)
```
