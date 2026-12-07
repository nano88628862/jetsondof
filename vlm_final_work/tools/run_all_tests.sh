#!/bin/bash
# 비구동 전체 회귀 테스트 (모터 · 카메라 없음). test_confirm_input 은 사람 입력 필요 -> 제외
cd "$(dirname "$0")/.."
pass=0; fail=0
for t in tests/test_*.py; do
  n=$(basename $t .py)
  [ "$n" = test_confirm_input ] && continue
  args=""
  if [ "$n" = test_collision_exec ]; then
    for c in defer deadlock; do
      s=$(date +%s); if timeout 900 python3 $t $c > log/test_${n}_$c.log 2>&1; then r=PASS; pass=$((pass+1)); else r=FAIL; fail=$((fail+1)); fi
      echo "$r $n $c ($(( $(date +%s)-s ))s)"
    done; continue
  fi
  s=$(date +%s); if timeout 1200 python3 $t > log/test_$n.log 2>&1; then r=PASS; pass=$((pass+1)); else r=FAIL; fail=$((fail+1)); fi
  echo "$r $n ($(( $(date +%s)-s ))s)"
done
echo "합계: 통과 $pass, 실패 $fail"
[ $fail -eq 0 ]
