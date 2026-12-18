#!/usr/bin/env bash
# 제출 이미지를 처음부터 만드는 전체 절차 (NVIDIA GPU + Docker + nvidia-container-toolkit 필요)
#   1) 기준 이미지(pose3d_reference, 출제 측 reference_v1/Dockerfile) 안에서 두 모델을 ONNX 로 내보냄
#   2) 검출 모델: reg 를 최고 점수 위치에서만 계산하는 버전 → 백본 | 넥·헤드 로 분할
#   3) 입력을 uint8 NHWC 로 바꿈 (float 변환·전치는 엔진 안에서)
#   4) TensorRT 엔진 빌드 — Ampere 이후 GPU 공용(AMPERE_PLUS), 엄격 fp32 (TF32 끔)
#      + 과부하 때만 쓰는 fp16 검출 백본(det_bb_fast)
#   5) 런타임 이미지(PyTorch 없음)에 엔진을 넣어 빌드
set -euo pipefail
cd "$(dirname "$0")/.."
REF=${REF:-/path/to/reference_v1}          # 출제 측 기준 코드 폴더 (make_answers.py 가 있는 곳)
W=build; mkdir -p $W/onnx $W/engines $W/ctx/engines
docker build -t pose3d_tools -f inference/export/Dockerfile.tools inference/export
docker build -t pose3d_gpu -f inference/Dockerfile.gpu inference

T="docker run --rm -v $PWD:/ws -w /ws -v $REF:/m/reference_v1/reference_v1:ro -v $PWD/inference:/inf:ro pose3d_tools"
$T python /inf/export/export_onnx.py --out /ws/$W/onnx                # det.onnx · pose.onnx
$T python /inf/export/export_onnx.py --out /ws/$W/onnx --top-only     # det_top.onnx (기존과 결과 비교 후 저장)
$T python tools/split_det.py $W/onnx/det_top.onnx $W/onnx dettop backbone
for f in dettop_bb dettop_nh pose; do $T python tools/u8_input.py $W/onnx/$f.onnx $W/onnx/${f}_u8.onnx; done

B="docker run --rm --gpus all -v $PWD:/ws -w /ws pose3d_gpu python inference/build_engine.py --max-batch 16 --opt-batch 8 --hw-compat"
$B --onnx $W/onnx/dettop_bb_u8.onnx --out $W/ctx/engines/det_bb.plan --no-tf32
$B --onnx $W/onnx/dettop_nh_u8.onnx --out $W/ctx/engines/det_nh.plan --no-tf32
$B --onnx $W/onnx/pose_u8.onnx      --out $W/ctx/engines/pose.plan --no-tf32
$B --onnx $W/onnx/dettop_bb_u8.onnx --out $W/ctx/engines/det_bb_fast.plan --fp16

cp image/Dockerfile inference/prepost.py inference/cuda_rt.py inference/server.py $W/ctx/
docker build -t pose3d-trt:latest $W/ctx
