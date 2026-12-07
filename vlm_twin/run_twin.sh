#!/bin/bash
# 관제 페이지 만들기: 기존 로그 -> build/mission_control.html (모터 · 카메라 · 서버 없음, CPU 1 코어 1~5 분)
#   bash run_twin.sh                 # 최근 60 회 + 경로 재계산
#   bash run_twin.sh --runs 178      # 전체 기록 (약 5 분)
#   bash run_twin.sh --no-paths      # 경로 재계산 없이 (수 초)
cd "$(dirname "$0")" && exec nice -n 10 python3 twin_export.py "$@"
