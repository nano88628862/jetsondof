# -*- coding: utf-8 -*-
"""로봇팔 초기화: 수직 자세 (서보 1~5 = 90 도) + 그리퍼 닫힘

사용법 (Jetson)
    python3 init_vertical.py              # 그리퍼 dofbot_arm.GRIP_CLOSE (135 도)
    python3 init_vertical.py 160          # 그리퍼 닫힘 각도 직접 지정
실행이 끝나도 토크는 켜진 채로 자세를 유지한다.
"""
import sys

import dofbot_arm as arm

VERTICAL = [90, 90, 90, 90, 90]          # 모든 관절 0 도 -> 팔이 수직으로 선다
T_MS = 2500                              # 천천히 이동 (시작 자세를 모르므로)

if __name__ == "__main__":
    grip = float(sys.argv[1]) if len(sys.argv) > 1 else arm.GRIP_CLOSE
    print("수직 초기화: 서보 %s, 그리퍼 %d (닫힘)" % (VERTICAL, grip))
    arm._send(VERTICAL + [grip], T_MS)   # 6 축 동시 명령 (범위 검사 포함)
    print("완료")
