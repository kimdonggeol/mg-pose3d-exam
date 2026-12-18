"""TensorRT 엔진 실행기 — 입출력은 GPU 위 torch 텐서."""
from pathlib import Path

import tensorrt as trt
import torch

_LOGGER = trt.Logger(trt.Logger.WARNING)
_DTYPES = {trt.float32: torch.float32, trt.float16: torch.float16, trt.int32: torch.int32,
           trt.int64: torch.int64, trt.bool: torch.bool}


class TrtModel:
    def __init__(self, plan: Path, device: str = "cuda:0"):
        self.device = torch.device(device)
        self.engine = trt.Runtime(_LOGGER).deserialize_cuda_engine(Path(plan).read_bytes())
        self.ctx = self.engine.create_execution_context()
        names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        self.inputs = [n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT]
        self.outputs = [n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT]
        self.input = self.inputs[0]
        self.max_batch = self.engine.get_tensor_profile_shape(self.input, 0)[2][0]

    def __call__(self, *xs: torch.Tensor, stream: torch.cuda.Stream = None) -> list:
        """입력이 여럿이면 엔진 입력 순서대로 넘긴다."""
        stream = stream or torch.cuda.current_stream(self.device)
        for name, x in zip(self.inputs, xs):
            x = x.contiguous()
            self.ctx.set_input_shape(name, tuple(x.shape))
            self.ctx.set_tensor_address(name, x.data_ptr())
        outs = []
        for n in self.outputs:
            shape = tuple(self.ctx.get_tensor_shape(n))
            t = torch.empty(shape, dtype=_DTYPES[self.engine.get_tensor_dtype(n)], device=self.device)
            self.ctx.set_tensor_address(n, t.data_ptr())
            outs.append(t)
        if not self.ctx.execute_async_v3(stream.cuda_stream):
            raise RuntimeError("TensorRT 실행 실패")
        return outs


class SplitDet:
    """백본 엔진 + 넥·헤드 엔진을 이어 붙인 검출기. --det 에 "bb.plan,nh.plan" 으로 지정."""

    def __init__(self, bb_plan, nh_plan):
        self.bb, self.nh = TrtModel(bb_plan), TrtModel(nh_plan)
        self.max_batch = min(self.bb.max_batch, self.nh.max_batch)

    def __call__(self, x, stream=None):
        feats = dict(zip(self.bb.outputs, self.bb(x, stream=stream)))
        feats[self.bb.input] = x
        return self.nh(*[feats[n] for n in self.nh.inputs], stream=stream)


def load_det(spec):
    return SplitDet(*spec.split(",")) if "," in spec else TrtModel(spec)
