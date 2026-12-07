# 응팔 Digital Twin & Mission Control (보너스, 별도 작업본)

위치: `~/project/vlm_twin` (로컬 git). 운영본 `~/project/vlm` · 개선본 `~/project/vlm_final_work` · 기존 웹은 **바꾸지 않는다**.
Jetson 은 기존 로그를 읽어 계산만 하고 (HTML 한 파일), 그림 · 애니메이션은 노트북 브라우저가 SVG 로 그린다. 추가 패키지 없음.
모터 · 카메라 접근 없음 (import 단계에서 Arm_Lib · cv2.VideoCapture 를 막음 → 접근하면 즉시 예외).

## 화면
| 영역 | 내용 | 데이터 출처 |
|---|---|---|
| 평면도 | 작업대 (IK 작업 영역), 좌 · 우 박스 놓는 점 (박스 크기 미확인), 카메라 관측 영역, 검출 물체 (좌표 · 클래스 · 신뢰도 · 관측 자세) | 로그 |
| 평면도 | 기존 경로 (주황 점선) · 선택 경로 (초록) · 거부 후보 (빨강 점선) · 위험 영역 (물체 반경 + 여유) · 충돌 지점 ✕ | 재계산 |
| 측면도 | FK 팔 (어깨 · 팔꿈치 · 손목 · 그리퍼 끝 · 카메라), 팔 방향 단면의 물체 높이, LOOK 자세 (점선) | 재계산 (계획 서보값 FK, 실측 서보 읽기 아님) |
| 오른쪽 | 자연어 명령, JSON 계획, 당시 검증 결과 + 개선 검증기 재검사, 물체별 작업 상태, 경과 시간 (관측 · 계획만 기록, 실행 시간 미확인), 경로 후보 표 | 로그 / 재계산 |
| Mission Blackbox | 관측 (자세별 실측 시간) → 계획 → 검증 → 경로 계획 → 실행 (재시도 · 실패 원인) → 결과. ▶ 재생 시 실행 단계에서 팔이 경로를 따라 움직임 | 로그 / 재계산 |
| 탭 | 실제 구동 · 실패 · 재계산 차단 · 예시 (가상 장면 2 개) · 충돌 시험 (단위 시험 기록) · 검증 요약 (실제 구동 vs 재계산, 가상 200 장면) | 표시 |

출처 표시: **로그** (실제 기록) / **재계산** (개선본 코드로 같은 장면 좌표를 다시 계산, 당시 실제 궤적 아님) / **예시** (가상) /
**시험** (단위 시험) / **미확인** (기록 없음). 실패 원인은 실행 로그 문구를 규칙으로 분류한 것 (자동 분류 표시).

## 실행 · 종료 (Jetson, 순서대로)
```bash
cd ~/project/vlm_twin
python3 tests/test_twin.py                 # 비구동 시험 (약 30 s)
bash run_twin.sh                           # 최근 60 회 -> build/mission_control.html (1~2 분, CPU 1 코어, nice)
bash run_twin.sh --runs 178                # 전체 기록 (약 5 분) / --no-paths : 경로 재계산 없이 수 초
```
노트북에서 보기 — 방법 A (권장, Jetson 서버 없음):
```powershell
scp nano8@<젯슨IP>:project/vlm_twin/build/mission_control.html $env:USERPROFILE\Desktop\
start $env:USERPROFILE\Desktop\mission_control.html
```
방법 B (Jetson 정적 파일 서버, 127.0.0.1 전용):
```bash
bash serve_twin.sh                         # Jetson: 127.0.0.1:8097
ssh -N -L 8097:127.0.0.1:8097 nano8@<젯슨IP>   # 노트북 -> http://127.0.0.1:8097/mission_control.html
bash stop_twin.sh                          # 종료 (이 서버만)
```
바로 가기 주소 (발표용): `mission_control.html#run=example-1&play=1` (예시 자동 재생), `#tab=summary` (검증 요약),
`#run=<id>&step=0&cand=기존 경로&frame=10`.

## 한계 (사실대로)
- 실행 로그에는 물체별 시각 · 실제 서보 각도 · 실제 궤적이 없다 → 사건은 순서만, 팔 자세는 계획 서보의 FK.
- 경로 · 충돌 판정은 개선본 (vlm_final_work) 코드로 재계산한 것. 운영본은 당시 장애물 검사 없이 '기존 경로' 만 실행했다.
- 박스 벽 · 작업대 실제 크기는 실측값이 없어 '미확인' 으로 그린다.
- 오래된 로그 형식 (물체별 실행 상태 없음) 은 실행 단계를 '미확인' 으로 표시한다.
