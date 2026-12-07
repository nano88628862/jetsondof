#!/bin/bash
# serve_twin.sh 로 띄운 정적 파일 서버만 종료 (다른 서버 · 운영 프로그램은 건드리지 않음)
cd "$(dirname "$0")"
if [ -f twin_http.pid ] && kill -0 "$(cat twin_http.pid)" 2>/dev/null; then
  kill "$(cat twin_http.pid)" && rm -f twin_http.pid && echo "종료"
else
  rm -f twin_http.pid; echo "실행 중 아님"
fi
