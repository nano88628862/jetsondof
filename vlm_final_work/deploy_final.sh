#!/bin/bash
# vlm_final_work -> 운영본 배포 (실제 하드웨어 검증 전에는 실행하지 말 것)
#   bash deploy_final.sh                   # 운영본 ~/project/vlm
#   V=/tmp/sandbox bash deploy_final.sh    # 시험용 폴더
# 중단 (아무것도 바꾸지 않음): 운영본 6 개 파일이 작업 시작 원본 (MANIFEST_FINAL) 과 다름 / 새로 놓을 파일이 이미 있음 /
#   관련 프로세스 (command_web · run_command · real_robot · vla_agent) 실행 중 / 작업본 파일 누락
# 진행: 운영 코드 · 설정 전체 백업 -> 스테이징에 새 파일 모두 준비 -> 교체 -> 문법 검사 · 비구동 테스트 -> 실패하면 자동 원복 + 해시 확인
set -euo pipefail
W="$(cd "$(dirname "$0")" && pwd)"
V="${V:-$HOME/project/vlm}"
FILES="multi_view robot_executor command_web vision run_command validator"
NEW_ROOT="rot_homography.json collision_guard.py class_vote.json box_config.json exec_config.json collision_config.json model_config.json"
NEW_TOOLS="model_check.py defect_eval.py defect_vlm_eval.py legacy_equiv.py sim_scenes.py blindspot_search.py class_replay.py hold_analysis.py run_all_tests.sh"
NEW_TESTS="_fixtures.py test_collision.py test_collision_exec.py test_class_vote.py test_integrated.py test_p0_repro.py test_l5_failures.py test_nl_commands.py _validator_orig.py test_ui_state.py test_path_mode.py test_pose_read.py test_camera_fail.py test_day_fixes.py test_edge_scan.py test_grasp_coord.py test_rot_h.py test_defect_subtype.py"
cd "$V"

echo "== 1. 사전 검사 ($V)"
md5sum --quiet -c "$W/_orig/MANIFEST_FINAL.md5" || { echo "[중단] 운영본이 작업 시작 원본과 다름 - 배포 안 함 (작업본을 다시 맞출 것)"; exit 1; }
for f in $NEW_ROOT; do [ -e "$V/$f" ] && { echo "[중단] $V/$f 이미 있음"; exit 1; }; done
for f in $NEW_TOOLS; do [ -e "$V/tools/$f" ] && { echo "[중단] $V/tools/$f 이미 있음"; exit 1; }; done
for f in $NEW_TESTS; do [ -e "$V/tests/$f" ] && { echo "[중단] $V/tests/$f 이미 있음"; exit 1; }; done
for p in command_web.py run_command.py real_robot.py vla_agent.py robot_executor.py; do
    if pgrep -f "python3 .*$p" > /dev/null; then echo "[중단] $p 실행 중 - 먼저 종료"; exit 1; fi
done
for p in capture_web.py testset_web.py detect_web.py; do
    pgrep -f "python3 .*$p" > /dev/null && echo "[경고] $p 실행 중 (이미 올라간 모듈은 영향 없음. 다시 켜면 새 vision.py 사용)" || true
done
for f in $FILES; do [ -f "$W/$f.py" ] || { echo "[중단] 작업본 $f.py 없음"; exit 1; }; done

echo "== 2. 운영 코드 · 설정 전체 백업 (사진 데이터 제외)"
B="$V/_backup_final_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$B/tools" "$B/tests"
cp -p "$V"/*.py "$V"/*.json "$B/" 2>/dev/null || true
cp -p "$V"/tools/*.py "$B/tools/" 2>/dev/null || true
cp -p "$V"/tests/*.py "$B/tests/" 2>/dev/null || true
(cd "$V" && md5sum $(for f in $FILES; do echo $f.py; done)) > "$B/before.md5"
: > "$B/created.txt"
echo "$B" > "$V/.last_final_backup"
echo "   $B"

echo "== 3. 스테이징 (모든 새 파일을 먼저 준비 -> 부분 배포 방지)"
S="$(mktemp -d)"
for f in $FILES; do cp -p "$W/$f.py" "$S/"; done
for f in $NEW_ROOT; do cp -p "$W/$f" "$S/"; done
mkdir -p "$S/tools" "$S/tests"
for f in $NEW_TOOLS; do cp -p "$W/tools/$f" "$S/tools/"; done
for f in $NEW_TESTS; do cp -p "$W/tests/$f" "$S/tests/"; done

rollback() {
    echo "[실패] 자동 원복: $B"
    for f in $FILES; do cp -p "$B/$f.py" "$V/$f.py"; done
    while read -r p; do [ -n "$p" ] && rm -f "$V/$p"; done < "$B/created.txt"
    (cd "$V" && md5sum --quiet -c "$B/before.md5") && echo "   원복 해시 확인: 원본과 같음" || echo "   [주의] 원복 해시 불일치 - 수동 확인"
    rm -rf "$S"
    exit 1
}
trap rollback ERR

echo "== 4. 교체"
for f in $NEW_ROOT; do cp -p "$S/$f" "$V/$f"; echo "$f" >> "$B/created.txt"; done
mkdir -p "$V/tools" "$V/tests"
for f in $NEW_TOOLS; do cp -p "$S/tools/$f" "$V/tools/$f"; echo "tools/$f" >> "$B/created.txt"; done
for f in $NEW_TESTS; do cp -p "$S/tests/$f" "$V/tests/$f"; echo "tests/$f" >> "$B/created.txt"; done
for f in $FILES; do cp -p "$S/$f.py" "$V/$f.py"; done

echo "== 5. 검사 (모터 · 카메라 없음)"
python3 -m py_compile collision_guard.py multi_view.py robot_executor.py command_web.py vision.py run_command.py validator.py \
    real_robot.py vla_agent.py vla_bridge.py
for t in test_p0_repro test_l5_failures test_class_vote test_integrated test_nl_commands test_ui_state test_path_mode test_pose_read test_camera_fail test_day_fixes test_edge_scan test_grasp_coord test_rot_h test_defect_subtype; do
    python3 "tests/$t.py" > "/tmp/deploy_$t.log" 2>&1 || { echo "   $t 실패 (/tmp/deploy_$t.log)"; false; }
    echo "   $t 통과"
done
trap - ERR
rm -rf "$S"
echo "== 완료. 롤백: bash $W/rollback_final.sh   (백업 $B)"
