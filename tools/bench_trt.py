"""TensorRT 엔진 벤치마크.

  # 모델만: 배치별 초당 처리 장수
  python bench_trt.py model --det det.plan --pose pose.plan --batches 1,8,16,32
  # 전체 파이프라인 정확도: 사진 폴더 → jsonl (compare.py 로 채점)
  python bench_trt.py accuracy --det det.plan --pose pose.plan --images DIR --out out.jsonl --batch 16
  # CPU 전처리 비용: 사진 1장당 디코딩 · 리사이즈 · 잘라내기 시간 (스레드 1개)
  python bench_trt.py cpu --images DIR
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "inference"))
import prepost as pp  # noqa: E402
from trt_runner import TrtModel, load_det  # noqa: E402


def gpu_img(batch_hwc_uint8: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(batch_hwc_uint8).cuda(non_blocking=True).permute(0, 3, 1, 2).float()


def bench_model(m: TrtModel, shape, batches, seconds=3.0):
    res = {}
    for b in batches:
        if b > m.max_batch:
            continue
        x = torch.rand((b, *shape), device="cuda") * 255
        for _ in range(5):
            m(x)
        torch.cuda.synchronize()
        n, t0 = 0, time.perf_counter()
        while time.perf_counter() - t0 < seconds:
            m(x)
            n += 1
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        res[b] = (n * b / dt, dt / n * 1000)
    return res


def cmd_model(a):
    batches = [int(v) for v in a.batches.split(",")]
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    dh, dw = (int(v) for v in a.det_hw.split("x"))
    for name, plan, shape in (("det", a.det, (3, dh, dw)), ("pose", a.pose, (3, 384, 288))):
        if not plan:
            continue
        m = load_det(plan) if name == "det" else TrtModel(plan)
        for b, (ips, ms) in bench_model(m, shape, batches).items():
            print(f"  {name:4s} 배치 {b:3d}: {ips:8.1f}장/초 · 1회 {ms:7.2f}ms")


def cmd_accuracy(a):
    det, pose = load_det(a.det), TrtModel(a.pose)
    files = sorted(p for p in Path(a.images).iterdir() if p.suffix.lower() in (".jpg", ".jpeg"))
    if a.limit:
        files = files[:a.limit]
    t0 = time.time()
    with open(a.out, "w", encoding="utf-8") as f:
        for i in range(0, len(files), a.batch):
            chunk = files[i:i + a.batch]
            imgs = [cv2.imdecode(np.frombuffer(p.read_bytes(), np.uint8), cv2.IMREAD_COLOR) for p in chunk]
            dets = [pp.det_resize(im, tight=a.tight) for im in imgs]
            if a.tight:   # 크기가 제각각이라 같은 크기끼리 묶어 실행
                scores, boxes = np.zeros(len(dets), np.float32), np.zeros((len(dets), 4), np.float32)
                groups = {}
                for j, d in enumerate(dets):
                    groups.setdefault(d[0].shape, []).append(j)
                for idxs in groups.values():
                    s, b = det(gpu_img(np.stack([dets[j][0] for j in idxs])))
                    scores[idxs], boxes[idxs] = s.float().cpu().numpy(), b.float().cpu().numpy()
            else:
                scores, boxes = det(gpu_img(np.stack([d[0] for d in dets])))
                scores, boxes = scores.float().cpu().numpy(), boxes.float().cpu().numpy()
            crops, metas = [], []
            for im, (_, sf), s, b in zip(imgs, dets, scores, boxes):
                box = pp.pick_box(float(s), b, sf, im.shape)
                crop, c, sc = pp.pose_crop(im, box)
                crops.append(crop)
                metas.append((box, c, sc))
            locs, _ = pose(gpu_img(np.stack(crops)))
            locs = locs.float().cpu().numpy()
            for p, im, (box, c, sc), lc in zip(chunk, imgs, metas, locs):
                k2, k3 = pp.decode(lc, c, sc, im.shape)
                f.write(json.dumps({"file": p.name, "bbox": [round(float(v), 2) for v in box],
                                    "keypoints_2d": np.round(k2, 2).tolist(),
                                    "keypoints_3d": np.round(k3, 5).tolist()}, separators=(",", ":")) + "\n")
    dt = time.time() - t0
    print(f"[정확도 실행] {len(files)}장 · 배치 {a.batch} · {dt:.1f}초 (직렬 처리, 속도 참고용 아님) → {a.out}")


def cmd_cpu(a):
    files = sorted(p for p in Path(a.images).iterdir() if p.suffix.lower() in (".jpg", ".jpeg"))[:a.limit or 300]
    raw = [p.read_bytes() for p in files]
    cv2.setNumThreads(1)
    t = {"decode": 0.0, "det_resize": 0.0, "pose_crop": 0.0}
    for b in raw:
        t0 = time.perf_counter()
        im = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)
        t1 = time.perf_counter()
        _, sf = pp.det_resize(im)
        t2 = time.perf_counter()
        h, w = im.shape[:2]
        pp.pose_crop(im, np.array([w * .2, h * .1, w * .8, h * .9], np.float32))
        t3 = time.perf_counter()
        t["decode"] += t1 - t0
        t["det_resize"] += t2 - t1
        t["pose_crop"] += t3 - t2
    n = len(raw)
    total = sum(t.values()) / n * 1000
    print(f"CPU 1스레드 · 사진 {n}장 평균: " + " · ".join(f"{k} {v / n * 1000:.2f}ms" for k, v in t.items())
          + f" · 합계 {total:.2f}ms → 코어 1개당 약 {1000 / total:.0f}장/초")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("model")
    m.add_argument("--det")
    m.add_argument("--pose")
    m.add_argument("--batches", default="1,4,8,16,32")
    m.add_argument("--det-hw", default="640x640", help="검출 입력 높이x너비 (가변 엔진이면 예: 480x640)")
    c = sub.add_parser("accuracy")
    c.add_argument("--det", required=True)
    c.add_argument("--pose", required=True)
    c.add_argument("--images", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--batch", type=int, default=16)
    c.add_argument("--limit", type=int, default=0)
    c.add_argument("--tight", action="store_true", help="det_dyn 엔진: 32 배수까지만 패딩")
    p = sub.add_parser("cpu")
    p.add_argument("--images", required=True)
    p.add_argument("--limit", type=int, default=300)
    a = ap.parse_args()
    {"model": cmd_model, "accuracy": cmd_accuracy, "cpu": cmd_cpu}[a.cmd](a)


if __name__ == "__main__":
    main()
