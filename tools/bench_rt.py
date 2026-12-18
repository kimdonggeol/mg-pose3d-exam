"""런타임(cuda_rt) 그대로 배치 크기별 처리량 측정 — 제출 이미지 안에서 실행.
python bench_rt.py --det bb.plan,nh.plan --pose pose.plan --batches 1,2,4,8 --seconds 3
"""
import argparse
import sys
import time

import numpy as np

sys.path.insert(0, "/app")
from cuda_rt import Detector, Pose, Stream  # noqa: E402


def bench(fn, x, batches, seconds):
    s = Stream()
    for b in batches:
        xs = [x] * b
        fn(xs, s)
        t0, n = time.perf_counter(), 0
        while time.perf_counter() - t0 < seconds:
            fn(xs, s)
            n += 1
        dt = time.perf_counter() - t0
        print(f"    배치 {b:3d}: {n * b / dt:7.1f}장/초 · 1회 {dt / n * 1000:7.1f}ms", flush=True)


ap = argparse.ArgumentParser()
ap.add_argument("--det", action="append", default=[])
ap.add_argument("--pose", action="append", default=[])
ap.add_argument("--batches", default="1,2,4,8")
ap.add_argument("--seconds", type=float, default=3)
a = ap.parse_args()
bs = [int(v) for v in a.batches.split(",")]
rng = np.random.default_rng(0)
for p in a.det:
    print("det", p, flush=True)
    bench(Detector(p), rng.integers(0, 255, (640, 640, 3), np.uint8), bs, a.seconds)
for p in a.pose:
    print("pose", p, flush=True)
    bench(Pose(p), rng.integers(0, 255, (384, 288, 3), np.uint8), bs, a.seconds)
