#!/bin/bash
# 마지막 deploy_integrated.sh 배포 되돌리기 (백업 파일 복원 + 새로 놓은 파일 삭제)
#   bash rollback_integrated.sh          # 운영본 ~/project/vlm
set -euo pipefail
V="${V:-$HOME/project/vlm}"
[ -f "$V/.last_integrated_backup" ] || { echo "[중단] 배포 기록 없음 ($V/.last_integrated_backup)"; exit 1; }
B="$(cat "$V/.last_integrated_backup")"
[ -d "$B" ] || { echo "[중단] 백업 폴더 없음: $B"; exit 1; }
if pgrep -f "python3 command_web.py" > /dev/null; then echo "[중단] command_web 실행 중 - 먼저 종료"; exit 1; fi
for f in "$B"/*.py; do cp -p "$f" "$V/$(basename "$f")"; done
while read -r p; do [ -n "$p" ] && rm -f "$V/$p"; done < "$B/created.txt"
python3 -m py_compile "$V/multi_view.py" "$V/robot_executor.py" "$V/command_web.py" "$V/vision.py" "$V/run_command.py"
echo "롤백 완료: $B 의 원본으로 복원, 새 파일 삭제"
