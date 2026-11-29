# Jetson Nano L1 작업대 물체 검출 (YOLOv8n + TensorRT)

Jetson Nano(4GB, JetPack 4.6 / L4T R32.7.6)에 연결한 USB 카메라로 작업대 위 물체 7종을 검출한다.
데이터 촬영 → CVAT 라벨링 → 학습(Colab, Ultralytics YOLOv8n) → TensorRT FP16 엔진 → 브라우저 실시간 검출.

## 클래스 (YOLO ID 순서, `custom/obj.names` = `custom/models/data.yaml`)

| ID | 이름 | 대상 |
|---|---|---|
| 0 | aa_battery | AA 건전지 |
| 1 | box | 정상 원목 큐브 |
| 2 | eraser | 지우개 |
| 3 | vita500_capped | 뚜껑·라벨 온전한 비타500 병 |
| 4 | ping_pong_ball | 정상 탁구공 |
| 5 | mini_paper_cup | 정상 미니 종이컵 |
| 6 | defective | 불량품 (찌그러진 공·컵, 뚜껑/라벨 없는 비타500, 얼룩 큐브) |

라벨링 기준은 `custom/LABELING_GUIDE.md` 참고.

## 파일

| 파일 | 역할 |
|---|---|
| `custom/capture_dataset.py` | SSH 터미널에서 클래스별 원본 사진 촬영 (`snap`, `shoot`, `count`, `pack`) |
| `custom/capture_web.py` | 브라우저 미리보기 + 클래스 선택 + '한 장 저장' (127.0.0.1:8080) |
| `custom/make_cvat_split.py` | 촬영 사진을 클래스별 8:1:1 분할(연속 촬영은 같은 묶음, 불량 유형 층화) → `L1_{train,val,test}.zip` |
| `custom/check_yolo_export.py` | CVAT YOLO 내보내기의 클래스 순서/ID 검사 |
| `custom/trt_yolo.py` | TensorRT 엔진 로드, letterbox 전처리, 클래스별 NMS 후처리 (`python3 trt_yolo.py models/best.engine 사진.jpg` 로 자가 점검) |
| `custom/detect_web.py` | USB 카메라 실시간 검출 영상을 브라우저로 (127.0.0.1:8081), FPS 표시, 카메라 저속 상태 자동 복구 |
| `custom/v4l2_ctl.py` | v4l-utils 없이 카메라 V4L2 컨트롤 조회/설정 |
| `custom/models/best.onnx` | 학습된 YOLOv8n (입력 1×3×640×640, 출력 1×11×8400, NMS 없음, opset 12) |

저장소에 넣지 않은 것: 촬영 사진(`raw_images*/`), CVAT 업로드 ZIP(`cvat_upload/`), TensorRT 엔진(`*.engine`, 보드마다 다시 빌드), 로그.

## 실행 (Jetson)

```bash
# 1회: TensorRT 설치 (JetPack 4.6 apt 저장소)
sudo apt-get install --no-install-recommends libnvinfer-bin python3-libnvinfer cuda-cudart-10-2

# 1회: 엔진 빌드 (약 11분)
cd custom
/usr/src/tensorrt/bin/trtexec --onnx=models/best.onnx --saveEngine=models/best.engine --fp16 --workspace=1024

# 검출 서버
setsid nohup python3 -u detect_web.py > detect_web.log 2>&1 < /dev/null &
```

노트북(PowerShell)에서 SSH 터널 후 브라우저로 접속:

```powershell
ssh -N -o ServerAliveInterval=15 -L 8081:127.0.0.1:8081 nano8@<JETSON_IP>
# http://localhost:8081
```

카메라는 한 프로세스만 열 수 있다. 촬영(`capture_web.py`, 8080)과 검출(`detect_web.py`, 8081)은 동시에 켜지 않는다.

## 측정값 (Jetson Nano MAXN, 640×480 USB 카메라)

| 항목 | 값 |
|---|---|
| 엔진 단독 (trtexec, FP16) | 20.0 qps, GPU 49.3 ms |
| 실제 파이프라인 (캡처→전처리→추론→후처리→그리기) | 약 14.3 FPS (카메라 16.7 fps) |
| 단계별 | 전처리 7 ms, 추론 52 ms, 후처리 2 ms |
| 테스트셋 (56장, Colab) | mAP@0.5 0.976 |

이 USB 카메라는 자동 노출이 길어지면 7.7 fps 저속 상태에 머무는 경우가 있어,
`detect_web.py` 가 카메라 FPS 가 4초 넘게 12 미만이면 카메라를 다시 연다.

## 알려진 한계 / 다음 작업

- 학습 사진이 가까운 거리·한 배경 위주라, 카메라를 멀리 두면 건전지 등 작은 물체 인식이 약하다.
- 대상이 아닌 물체(사람, 달력 등)를 오검출한다 → 배경 사진(박스 0개)과 다양한 거리 사진을 추가해 재학습 예정
  (`python3 capture_web.py --raw-dir raw_images_add1` 로 기존 사진과 분리해 촬영, `background` 버튼 포함).
