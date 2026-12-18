"""ONNX → TensorRT 엔진. 엔진은 GPU 세대마다 따로 만들어야 한다 (5070 Ti 용을 L4 에서 못 씀).

  python build_engine.py --onnx det.onnx --out det_fp16.plan --fp16 --max-batch 32
"""
import argparse
import time
from pathlib import Path

import tensorrt as trt

SHAPES = {"det": (3, 640, 640), "pose": (3, 384, 288)}
HW_COMPAT = False
CONV_OUT_FP32 = False
NO_TF32 = False
DYN_HW = ((160, 160), (480, 640), (640, 640))   # 가변 크기 검출의 (최소, 최적, 최대) 높이·너비


def build(onnx: Path, out: Path, fp16: bool, min_b: int, opt_b: int, max_b: int, workspace_gb: float,
          fp32_tail: bool = False, fp32_regex: str = "", list_layers: bool = False) -> None:
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse(onnx.read_bytes()):
        for i in range(parser.num_errors):
            print(parser.get_error(i))
        raise SystemExit("ONNX 파싱 실패")
    if list_layers:
        for i in range(network.num_layers):
            l = network.get_layer(i)
            print(i, l.type, l.name)
        return
    cfg = builder.create_builder_config()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(workspace_gb * (1 << 30)))
    if NO_TF32:
        cfg.clear_flag(trt.BuilderFlag.TF32)     # 기준 코드처럼 TF32 끔 (엄격한 fp32)
    if HW_COMPAT:
        # Ampere 이후 GPU 어디서나 도는 엔진 (5070 Ti 에서 만들어 L4 에서 쓰기)
        cfg.hardware_compatibility_level = trt.HardwareCompatibilityLevel.AMPERE_PLUS
    if fp16:
        cfg.set_flag(trt.BuilderFlag.FP16)
        if fp32_tail:
            # 마지막 출력 계산(점수 · 상자 복원 · argmax)은 fp32 로 고정
            cfg.set_flag(trt.BuilderFlag.OBEY_PRECISION_CONSTRAINTS)
            n = network.num_layers
            for i in range(max(0, n - 40), n):
                layer = network.get_layer(i)
                if layer.type not in (trt.LayerType.CONSTANT, trt.LayerType.SHAPE):
                    layer.precision = trt.float32
        if fp32_regex:
            # 이름이 정규식에 맞는 층은 fp32 로 고정 (나머지는 fp16 허용)
            import re
            cfg.set_flag(trt.BuilderFlag.OBEY_PRECISION_CONSTRAINTS)
            pat, marked = re.compile(fp32_regex), 0
            for i in range(network.num_layers):
                layer = network.get_layer(i)
                if not pat.search(layer.name) or layer.type in (trt.LayerType.CONSTANT, trt.LayerType.SHAPE):
                    continue
                outs = [layer.get_output(j) for j in range(layer.num_outputs)]
                if any(o.dtype not in (trt.float32, trt.float16) for o in outs):
                    continue      # 인덱스 · 모양 계산 층은 건드리지 않는다
                layer.precision = trt.float32
                for j in range(layer.num_outputs):
                    layer.set_output_type(j, trt.float32)
                marked += 1
            print(f"fp32 고정 층 {marked}개 / 전체 {network.num_layers}개 (정규식 {fp32_regex!r})")
            if CONV_OUT_FP32:
                # 나머지 conv 는 fp16 으로 계산하되 출력은 fp32 로 (fp16 입력 · fp32 누적 · fp32 출력)
                n16 = 0
                for i in range(network.num_layers):
                    layer = network.get_layer(i)
                    if layer.type == trt.LayerType.CONVOLUTION and not pat.search(layer.name):
                        layer.precision = trt.float16
                        layer.set_output_type(0, trt.float32)
                        n16 += 1
                print(f"fp16 계산 · fp32 출력 conv {n16}개")
    prof = builder.create_optimization_profile()
    for k in range(network.num_inputs):
        inp = network.get_input(k)
        if inp.shape[2] == -1:     # 가변 크기 검출 (det_dyn): 높이·너비 범위
            (h0, w0), (h1, w1), (h2, w2) = DYN_HW
            prof.set_shape(inp.name, (min_b, 3, h0, w0), (opt_b, 3, h1, w1), (max_b, 3, h2, w2))
        else:                      # 배치 외 크기가 고정된 입력 (분할 모델의 특징맵 포함)
            rest = tuple(inp.shape[1:])
            prof.set_shape(inp.name, (min_b,) + rest, (opt_b,) + rest, (max_b,) + rest)
    cfg.add_optimization_profile(prof)
    t0 = time.time()
    plan = builder.build_serialized_network(network, cfg)
    if plan is None:
        raise SystemExit("엔진 빌드 실패")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(bytes(plan))
    print(f"[엔진] {out.name} · {'fp16' if fp16 else 'fp32'} · 배치 {min_b}~{max_b}(opt {opt_b}) · "
          f"{len(bytes(plan)) / 1e6:.0f}MB · {time.time() - t0:.0f}초")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--fp32-tail", action="store_true")
    ap.add_argument("--fp32-regex", default="")
    ap.add_argument("--list-layers", action="store_true")
    ap.add_argument("--min-batch", type=int, default=1)
    ap.add_argument("--opt-batch", type=int, default=0)
    ap.add_argument("--max-batch", type=int, default=32)
    ap.add_argument("--workspace-gb", type=float, default=4)
    ap.add_argument("--hw-compat", action="store_true", help="Ampere 이후 GPU 공용 엔진")
    ap.add_argument("--no-tf32", action="store_true", help="TF32 끔 (엄격한 fp32)")
    ap.add_argument("--conv-out-fp32", action="store_true", help="fp32-regex 밖의 conv 를 fp16 계산 · fp32 출력으로")
    a = ap.parse_args()
    global HW_COMPAT, CONV_OUT_FP32, NO_TF32
    HW_COMPAT = a.hw_compat
    NO_TF32 = a.no_tf32
    CONV_OUT_FP32 = a.conv_out_fp32
    build(a.onnx, a.out, a.fp16, a.min_batch, a.opt_batch or a.max_batch, a.max_batch, a.workspace_gb, a.fp32_tail,
          a.fp32_regex, a.list_layers)


if __name__ == "__main__":
    main()
