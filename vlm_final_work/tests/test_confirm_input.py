# -*- coding: utf-8 -*-
"""pose_move 승인 입력만 시험 (모터 · I2C 모듈 불러오지 않음).  pty 아래에서 실제 키 입력처럼 실행:
   script -q -c "python3 tests/test_confirm_input.py" /dev/null <<< $'yes'
결과: 'APPROVED' 또는 'CANCELLED' 와 종료 코드 (0 / 1)"""
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "tools"))
sys.path.insert(0, HERE)
import pose_move  # noqa: E402

assert "dofbot_arm" not in sys.modules and "dofbot_i2c" not in sys.modules
ok = pose_move.confirm_clear()
assert "dofbot_arm" not in sys.modules
print("APPROVED" if ok else "CANCELLED")
sys.exit(0 if ok else 1)
