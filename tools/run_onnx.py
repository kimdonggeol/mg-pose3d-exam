"""prepost.py + det.onnx/pose.onnx 로 사진 폴더를 돌려 make_answers.py 와 같은 jsonl 을 만든다.

  python run_onnx.py --onnx DIR --images DIR --out out.jsonl [--limit N] [--provider cpu|cuda|trt] [--batch B]

배치는 사진 B 장을 det 한 번, pose 한 번으로 묶는다 (기준 코드의 배치 16 변형과 같은 방식).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "inference"))
import prepost as pp  # noqa: E402

PROVIDERS = {
    "cpu": ["CPUExecutionProvider"],
    "cuda": ["CUDAExecutionProvider", "CPUExecutionProvider"],
    "trt": ["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", type=Path, required=True)
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--provider", default="cpu", choices=PROVIDERS)
    ap.add_argument("--batch", type=int, default=1)
    args = ap.parse_args()

    so = ort.SessionOptions()
    det = ort.InferenceSession(str(args.onnx / "det.onnx"), so, providers=PROVIDERS[args.provider])
    pose = ort.InferenceSession(str(args.onnx / "pose.onnx"), so, providers=PROVIDERS[args.provider])
    print("providers", det.get_providers())

    files = sorted(p for p in args.images.iterdir() if p.suffix.lower() in (".jpg", ".jpeg"))
    if args.limit:
        files = files[:args.limit]
    t0 = time.time()
    with args.out.open("w", encoding="utf-8") as f:
        for i in range(0, len(files), args.batch):
            chunk = files[i:i + args.batch]
            imgs = [cv2.imread(str(p), cv2.IMREAD_COLOR) for p in chunk]
            dets = [pp.det_resize(im) for im in imgs]
            x = np.stack([d[0] for d in dets]).transpose(0, 3, 1, 2).astype(np.float32)
            scores, boxes = det.run(None, {"img": x})
            crops, metas = [], []
            for im, (_, sf), s, b in zip(imgs, dets, scores, boxes):
                box = pp.pick_box(float(s), b, sf, im.shape)
                crop, c, sc = pp.pose_crop(im, box)
                crops.append(crop)
                metas.append((box, c, sc))
            y = np.stack(crops).transpose(0, 3, 1, 2).astype(np.float32)
            locs, _ = pose.run(None, {"img": y})
            for p, im, (box, c, sc), lc in zip(chunk, imgs, metas, locs):
                k2, k3 = pp.decode(lc, c, sc, im.shape)
                f.write(json.dumps({"file": p.name, "bbox": [round(float(v), 2) for v in box],
                                    "keypoints_2d": np.round(k2, 2).tolist(),
                                    "keypoints_3d": np.round(k3, 5).tolist()}, separators=(",", ":")) + "\n")
    dt = time.time() - t0
    print(f"[완료] {len(files)}장 · {dt:.1f}초 · {len(files) / dt:.1f}장/초 → {args.out}")


if __name__ == "__main__":
    main()
