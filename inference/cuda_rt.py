"""PyTorch 없이 TensorRT 엔진을 돌리는 최소 실행기 (cuda-bindings 의 CUDA 런타임 API 사용).

- 입출력 GPU 버퍼는 최대 배치 크기로 미리 한 번만 잡는다 (요청마다 할당 없음).
- 호스트 쪽은 고정(pinned) 메모리 → 비동기 복사.
- 배치가 맨 앞 차원이라 n 장이면 버퍼 앞부분만 쓴다.
"""
import ctypes
from pathlib import Path

import numpy as np
try:
    import tensorrt as trt
except ImportError:            # 런타임 전용 설치(tensorrt-cu12-bindings)는 모듈 이름이 tensorrt_bindings
    import tensorrt_bindings as trt
from cuda.bindings import runtime as cudart

_LOGGER = trt.Logger(trt.Logger.WARNING)
_NP = {trt.float32: np.float32, trt.float16: np.float16, trt.int32: np.int32, trt.int64: np.int64,
       trt.uint8: np.uint8, trt.bool: np.bool_}


def ck(ret):
    """cudart 호출 결과 (err, *값) 검사"""
    err, *rest = ret if isinstance(ret, tuple) else (ret,)
    if err != cudart.cudaError_t.cudaSuccess:
        raise RuntimeError(f"CUDA 오류: {cudart.cudaGetErrorName(err)[1].decode()}")
    return rest[0] if len(rest) == 1 else (rest or None)


def device_name() -> str:
    return ck(cudart.cudaGetDeviceProperties(0)).name.decode().rstrip("\x00")


class Pinned:
    """고정 호스트 메모리 위의 numpy 배열"""

    def __init__(self, shape, dtype):
        self.nbytes = int(np.prod(shape)) * np.dtype(dtype).itemsize
        self.ptr = ck(cudart.cudaHostAlloc(self.nbytes, cudart.cudaHostAllocDefault))
        buf = (ctypes.c_byte * self.nbytes).from_address(self.ptr)
        self.array = np.frombuffer(buf, dtype=dtype).reshape(shape)


class Stream:
    def __init__(self):
        self.handle = ck(cudart.cudaStreamCreateWithFlags(cudart.cudaStreamNonBlocking))

    def sync(self):
        ck(cudart.cudaStreamSynchronize(self.handle))


class Engine:
    def __init__(self, plan):
        self.engine = trt.Runtime(_LOGGER).deserialize_cuda_engine(Path(plan).read_bytes())
        if self.engine is None:
            raise RuntimeError(f"엔진을 읽지 못함: {plan} (GPU·TensorRT 버전이 맞는지 확인)")
        self.ctx = self.engine.create_execution_context()
        names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        self.inputs = [n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT]
        self.outputs = [n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT]
        self.max_batch = self.engine.get_tensor_profile_shape(self.inputs[0], 0)[2][0]
        self.shape, self.dtype, self.buf = {}, {}, {}
        for n in self.inputs:
            self.shape[n] = tuple(self.engine.get_tensor_profile_shape(n, 0)[2])[1:]
        self.ctx_set = False
        for n in self.inputs:                      # 출력 크기를 알려면 최대 입력 크기를 먼저 넣는다
            self.ctx.set_input_shape(n, (self.max_batch,) + self.shape[n])
        for n in self.outputs:
            self.shape[n] = tuple(self.ctx.get_tensor_shape(n))[1:]
        for n in self.inputs + self.outputs:
            self.dtype[n] = _NP[self.engine.get_tensor_dtype(n)]
        self.own = {}

    def alloc(self, names=None):
        """GPU 버퍼 할당 (다른 엔진 출력과 공유할 입력은 빼고 부른다)"""
        for n in names if names is not None else self.inputs + self.outputs:
            nbytes = self.max_batch * int(np.prod(self.shape[n])) * np.dtype(self.dtype[n]).itemsize
            self.buf[n] = ck(cudart.cudaMalloc(nbytes))
            self.own[n] = nbytes

    def nbytes(self, name, n):
        return n * int(np.prod(self.shape[name])) * np.dtype(self.dtype[name]).itemsize

    def run(self, n: int, stream: Stream):
        for name in self.inputs:
            self.ctx.set_input_shape(name, (n,) + self.shape[name])
        for name in self.inputs + self.outputs:
            self.ctx.set_tensor_address(name, self.buf[name])
        if not self.ctx.execute_async_v3(stream.handle):
            raise RuntimeError("TensorRT 실행 실패")


def h2d(dst_ptr, src: Pinned, nbytes, stream: Stream):
    ck(cudart.cudaMemcpyAsync(dst_ptr, src.ptr, nbytes, cudart.cudaMemcpyKind.cudaMemcpyHostToDevice, stream.handle))


def d2h(dst: Pinned, src_ptr, nbytes, stream: Stream):
    ck(cudart.cudaMemcpyAsync(dst.ptr, src_ptr, nbytes, cudart.cudaMemcpyKind.cudaMemcpyDeviceToHost, stream.handle))


class Detector:
    """검출: 엔진 1개(img_u8 → score, box) 또는 분할 2개(백본 → 넥·헤드). 입력은 (n,640,640,3) uint8."""

    def __init__(self, spec: str):
        plans = spec.split(",")
        self.parts = [Engine(p) for p in plans]
        first, last = self.parts[0], self.parts[-1]
        first.alloc()
        if len(self.parts) == 2:
            share = [n for n in last.inputs if n in first.buf]
            last.alloc([n for n in last.inputs + last.outputs if n not in share])
            for n in share:                        # 백본 출력·원본 입력을 그대로 넘긴다 (복사 없음)
                last.buf[n] = first.buf[n]
        self.inp = first.inputs[0]
        self.max_batch = min(p.max_batch for p in self.parts)
        self.host_in = Pinned((self.max_batch,) + first.shape[self.inp], np.uint8)
        self.out_names = ["score", "box"]
        self.host_out = {n: Pinned((self.max_batch,) + last.shape[n], last.dtype[n]) for n in last.outputs}

    def __call__(self, imgs: list, stream: Stream):
        n = len(imgs)
        first, last = self.parts[0], self.parts[-1]
        for i, im in enumerate(imgs):
            self.host_in.array[i] = im
        h2d(first.buf[self.inp], self.host_in, first.nbytes(self.inp, n), stream)
        for p in self.parts:
            p.run(n, stream)
        for name in self.out_names:
            d2h(self.host_out[name], last.buf[name], last.nbytes(name, n), stream)
        stream.sync()
        return [self.host_out[name].array[:n].copy() for name in self.out_names]


class Pose:
    """자세: (n,384,288,3) uint8 → locs (n,133,3) float"""

    def __init__(self, plan: str):
        self.e = Engine(plan)
        self.e.alloc()
        self.inp = self.e.inputs[0]
        self.max_batch = self.e.max_batch
        self.host_in = Pinned((self.max_batch,) + self.e.shape[self.inp], np.uint8)
        self.locs = next((n for n in self.e.outputs if n == "locs"), self.e.outputs[0])
        self.host_out = Pinned((self.max_batch,) + self.e.shape[self.locs], self.e.dtype[self.locs])

    def __call__(self, crops: list, stream: Stream):
        n = len(crops)
        for i, c in enumerate(crops):
            self.host_in.array[i] = c
        h2d(self.e.buf[self.inp], self.host_in, self.e.nbytes(self.inp, n), stream)
        self.e.run(n, stream)
        d2h(self.host_out, self.e.buf[self.locs], self.e.nbytes(self.locs, n), stream)
        stream.sync()
        return self.host_out.array[:n].copy()
