#!/bin/bash
# (선택) Jetson 에서 정적 파일만 내보내기 - 127.0.0.1:8097, 노트북은 SSH 포워딩으로 접속. 렌더링은 노트북 브라우저가 한다
#   종료: bash stop_twin.sh
cd "$(dirname "$0")/build" || exit 1
[ -f mission_control.html ] || { echo "먼저 bash run_twin.sh"; exit 1; }
if [ -f ../twin_http.pid ] && kill -0 "$(cat ../twin_http.pid)" 2>/dev/null; then echo "이미 실행 중 (PID $(cat ../twin_http.pid))"; exit 0; fi
nohup nice -n 10 python3 -m http.server 8097 --bind 127.0.0.1 > ../twin_http.log 2>&1 < /dev/null &
echo $! > ../twin_http.pid
echo "실행: PID $! -> 노트북: ssh -N -L 8097:127.0.0.1:8097 nano8@<젯슨IP>  그리고 http://127.0.0.1:8097/mission_control.html"
