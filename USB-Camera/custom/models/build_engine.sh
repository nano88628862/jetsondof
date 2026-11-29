#!/bin/bash
# [2단계 - Jetson Nano에서 실행] ONNX -> TensorRT 엔진(.engine) 변환
#
# 환경: JetPack 4.6.x (TensorRT 8.2, CUDA 10.2) - JetPack에 trtexec가 포함되어 있음
# 사용: bash build_engine.sh                 # best_100.onnx -> best_100_fp16.engine
#       bash build_engine.sh best_50.onnx    # 다른 모델
#
# 주의: .engine 파일은 이 Jetson Nano + 이 TensorRT 버전에서만 동작합니다.
#       다른 기기에서 쓰려면 그 기기에서 다시 빌드하세요.
set -e

ONNX="${1:-yolo11n.onnx}"
ENGINE="${ONNX%.onnx}_fp16.engine"
TRTEXEC=/usr/src/tensorrt/bin/trtexec

if [ ! -f "$ONNX" ]; then
    echo "ONNX 파일이 없습니다: $ONNX"; exit 1
fi
if [ ! -x "$TRTEXEC" ]; then
    echo "trtexec가 없습니다: $TRTEXEC (JetPack 설치 확인: sudo apt install nvidia-tensorrt)"; exit 1
fi

echo "== TensorRT 버전"
dpkg -l | grep -E "^ii +(libnvinfer8|tensorrt) " || true

# 최대 성능 모드 (10W) + 클럭 고정 - 빌드/추론 속도 향상
echo "== 전원 모드 MAXN 설정 (sudo 비밀번호가 필요할 수 있음)"
sudo nvpmodel -m 0 || true
sudo jetson_clocks || true

# 메모리가 4GB뿐이라 빌드 중 메모리 부족이 나면 swap을 늘리세요 (README 참고)
echo "== 엔진 빌드 시작: $ONNX -> $ENGINE  (Nano에서 약 5~15분 소요)"
$TRTEXEC \
    --onnx="$ONNX" \
    --saveEngine="$ENGINE" \
    --fp16 \
    --workspace=1024 \
    --verbose=false \
    2>&1 | tee build_engine.log | grep -E "Throughput|Latency|mean|PASSED|FAILED|ERROR|Error" || true

if [ -f "$ENGINE" ]; then
    echo "== 완료: $ENGINE ($(du -h "$ENGINE" | cut -f1))"
    echo "   테스트: python3 infer_trt.py --engine $ENGINE --source test.jpg"
else
    echo "== 실패: build_engine.log 를 확인하세요"; exit 1
fi
