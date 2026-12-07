#!/bin/bash
# 마지막 deploy_final.sh 되돌리기: 백업한 6 개 파일 복원 + 새로 놓은 파일 삭제 + 해시 확인
#   bash rollback_final.sh           # 운영본 ~/project/vlm   (V=/tmp/sandbox 로 시험 폴더)
set -euo pipefail
W="$(cd "$(dirname "$0")" && pwd)"
V="${V:-$HOME/project/vlm}"
FILES="multi_view robot_executor command_web vision run_command validator"
[ -f "$V/.last_final_backup" ] || { echo "[중단] 배포 기록 없음 ($V/.last_final_backup)"; exit 1; }
B="$(cat "$V/.last_final_backup")"
[ -d "$B" ] || { echo "[중단] 백업 폴더 없음: $B"; exit 1; }
for p in command_web.py run_command.py real_robot.py vla_agent.py; do
    if pgrep -f "python3 .*$p" > /dev/null; then echo "[중단] $p 실행 중 - 먼저 종료"; exit 1; fi
done
for f in $FILES; do cp -p "$B/$f.py" "$V/$f.py"; done
while read -r p; do [ -n "$p" ] && rm -f "$V/$p"; done < "$B/created.txt"
(cd "$V" && md5sum --quiet -c "$B/before.md5") || { echo "[주의] 복원 후 해시가 배포 전과 다름 - 수동 확인"; exit 1; }
(cd "$V" && md5sum --quiet -c "$W/_orig/MANIFEST_FINAL.md5") && echo "   작업 시작 원본 해시와도 같음" || echo "   (작업 시작 뒤 원본이 바뀐 상태였음)"
python3 -m py_compile "$V/multi_view.py" "$V/robot_executor.py" "$V/command_web.py" "$V/vision.py" "$V/run_command.py" "$V/validator.py"
echo "롤백 완료: $B"
