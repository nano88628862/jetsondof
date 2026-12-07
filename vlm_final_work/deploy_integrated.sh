#!/bin/bash
# 통합 작업본 (충돌 회피 + 클래스 확정) -> 운영본 배포
#   bash deploy_integrated.sh                 # 운영본 ~/project/vlm
#   V=/tmp/sandbox bash deploy_integrated.sh  # 다른 폴더 (시험용)
# 중단 조건 (하나라도 걸리면 아무것도 바꾸지 않고 종료):
#   운영본 5개 파일이 작업 시작 원본 (md5) 과 다름 / 새로 놓을 파일이 이미 있음 / command_web 실행 중
# 복사 뒤 문법 검사 · 비구동 테스트가 실패하면 자동 원복 (백업에서 되돌리고 새 파일 삭제)
set -euo pipefail
W="$(cd "$(dirname "$0")" && pwd)"
V="${V:-$HOME/project/vlm}"
FILES="multi_view robot_executor command_web vision run_command"
NEW_ROOT="collision_guard.py class_vote.json"
NEW_TESTS="test_collision.py test_collision_exec.py test_class_vote.py test_integrated.py"
cd "$V"

echo "== 1. 원본 확인 ($V)"
if ! md5sum --quiet -c "$W/_orig/MANIFEST.md5"; then
    echo "[중단] 운영본이 작업 시작 원본과 다름 (팀원 수정 등) - 배포하지 않음. 작업본을 다시 맞출 것"; exit 1
fi
for f in $NEW_ROOT; do [ -e "$V/$f" ] && { echo "[중단] $V/$f 가 이미 있음"; exit 1; }; done
for f in $NEW_TESTS; do [ -e "$V/tests/$f" ] && { echo "[중단] $V/tests/$f 가 이미 있음"; exit 1; }; done
if pgrep -f "python3 command_web.py" > /dev/null; then echo "[중단] command_web 실행 중 - 먼저 종료"; exit 1; fi

echo "== 2. 백업"
B="$V/_backup_integrated_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$B"
for f in $FILES; do cp -p "$V/$f.py" "$B/"; done
: > "$B/created.txt"
echo "$B" > "$V/.last_integrated_backup"
echo "   $B"

rollback() {
    echo "[실패] 자동 원복: $B"
    for f in $FILES; do cp -p "$B/$f.py" "$V/$f.py"; done
    while read -r p; do [ -n "$p" ] && rm -f "$V/$p"; done < "$B/created.txt"
    exit 1
}
trap rollback ERR

echo "== 3. 복사"
for f in $FILES; do cp -p "$W/$f.py" "$V/$f.py"; done
for f in $NEW_ROOT; do cp -p "$W/$f" "$V/$f"; echo "$f" >> "$B/created.txt"; done
mkdir -p "$V/tests"
for f in $NEW_TESTS; do cp -p "$W/tests/$f" "$V/tests/$f"; echo "tests/$f" >> "$B/created.txt"; done

echo "== 4. 검사 (모터 · 카메라 없음)"
python3 -m py_compile collision_guard.py multi_view.py robot_executor.py command_web.py vision.py run_command.py \
    real_robot.py vla_agent.py vla_bridge.py
python3 tests/test_class_vote.py > /tmp/deploy_t1.log 2>&1
python3 tests/test_integrated.py > /tmp/deploy_t2.log 2>&1
python3 tests/test_collision_exec.py defer > /tmp/deploy_t3.log 2>&1
python3 tests/test_collision_exec.py deadlock > /tmp/deploy_t4.log 2>&1
trap - ERR
echo "== 완료. 롤백: bash $W/rollback_integrated.sh  (백업 $B)"
