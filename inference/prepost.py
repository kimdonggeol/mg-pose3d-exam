"""기준 파이프라인(mmdet/mmpose)과 같은 전처리·후처리 — numpy/cv2 만 쓴다.

검출  : cv2 BGR → keep-ratio resize(긴 변 640, bilinear) → 오른쪽/아래 114 패딩 → 640×640
        (정규화·사람 점수 최댓값 고르기·상자 복원은 det.onnx 안에서)
관절  : 상자 → center/scale(×1.25, 3:4 비율 맞춤) → warpAffine 288×384 (bilinear, 테두리 0)
        (정규화·SimCC argmax 는 pose.onnx 안에서)
후처리: 입력 공간 좌표 → 원본 픽셀(2D), 카메라 좌표(3D, mode='3d')
"""
from __future__ import annotations

import numpy as np
import cv2

DET_SIZE = 640
DET_PAD = 114
DET_SCORE_THR = 0.3
POSE_W, POSE_H = 288, 384
BBOX_PADDING = 1.25
SIMCC_SPLIT = 2.0
Z_RANGE = 2.1744869
ROOT_Z = 5.14388
FOCAL = np.array([1145.04940459, 1143.78109572])


# ---------------------------------------------------------------- 검출 입력

def det_resize(img: np.ndarray, tight: bool = False) -> tuple[np.ndarray, tuple[float, float]]:
    """mmcv Resize(scale=(640,640), keep_ratio=True) + Pad(640,640, 114).

    tight=True 면 640×640 대신 32 의 배수까지만 패딩 (det_dyn 엔진용, 계산량 절감 · 결과는 근사)
    반환: (H,W,3) uint8, scale_factor(w, h)
    """
    h, w = img.shape[:2]
    # mmcv.rescale_size: scale = min(max_long/long, max_short/short), 크기 = int(x*scale + 0.5)
    scale = min(DET_SIZE / max(h, w), DET_SIZE / min(h, w))
    nw, nh = int(w * scale + 0.5), int(h * scale + 0.5)
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    ph, pw = ((-(-nh // 32) * 32, -(-nw // 32) * 32) if tight else (DET_SIZE, DET_SIZE))
    out = np.full((ph, pw, 3), DET_PAD, dtype=np.uint8)
    out[:nh, :nw] = resized
    return out, (nw / w, nh / h)


def pick_box(score: float, box640: np.ndarray, scale_factor, shape) -> np.ndarray:
    """det.onnx 출력(사람 최고 점수·상자, 640 공간) → 원본 좌표 상자. 0.3 미만이면 사진 전체."""
    h, w = shape[:2]
    if score < DET_SCORE_THR:
        return np.array([0, 0, w, h], dtype=np.float32)
    sx, sy = scale_factor
    return (box640 / np.array([sx, sy, sx, sy], dtype=np.float32)).astype(np.float32)


# ---------------------------------------------------------------- 관절 입력

def bbox_center_scale(box: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x1, y1, x2, y2 = box
    center = np.array([x1 + x2, y1 + y2], dtype=np.float32) * 0.5
    scale = np.array([x2 - x1, y2 - y1], dtype=np.float32) * BBOX_PADDING
    # TopdownAffine._fix_aspect_ratio
    aspect = POSE_W / POSE_H
    w, h = scale
    if w > h * aspect:
        scale = np.array([w, w / aspect], dtype=np.float32)
    else:
        scale = np.array([h * aspect, h], dtype=np.float32)
    return center, scale


def warp_matrix(center: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """mmpose get_warp_matrix(rot=0, shift=(0,0), inv=False)"""
    src_w = scale[0]
    dst_w, dst_h = POSE_W, POSE_H
    src_dir = np.array([0.0, src_w * -0.5])
    dst_dir = np.array([0.0, dst_w * -0.5])
    src = np.zeros((3, 2), dtype=np.float32)
    src[0] = center
    src[1] = center + src_dir
    src[2] = _third(src[0], src[1])
    dst = np.zeros((3, 2), dtype=np.float32)
    dst[0] = [dst_w * 0.5, dst_h * 0.5]
    dst[1] = np.array([dst_w * 0.5, dst_h * 0.5]) + dst_dir
    dst[2] = _third(dst[0], dst[1])
    return cv2.getAffineTransform(src, dst)


def _third(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    d = a - b
    return b + np.r_[-d[1], d[0]]


def pose_crop(img: np.ndarray, box: np.ndarray):
    center, scale = bbox_center_scale(box)
    m = warp_matrix(center, scale)
    crop = cv2.warpAffine(img, m, (POSE_W, POSE_H), flags=cv2.INTER_LINEAR)
    return crop, center, scale


# ---------------------------------------------------------------- 후처리

def decode(locs: np.ndarray, center: np.ndarray, scale: np.ndarray, shape) -> tuple[np.ndarray, np.ndarray]:
    """pose.onnx 출력 locs (133,3) = SimCC argmax 칸 번호(값 ≤ 0 이면 -1) → (2D px, 3D m)"""
    k = locs.astype(np.float32) / SIMCC_SPLIT
    z = (k[:, 2:3] / (POSE_W / 2) - 1) * Z_RANGE
    input_size = np.array([POSE_W, POSE_H], dtype=np.float32)
    k2 = k[:, :2] / input_size * scale + center - 0.5 * scale
    c = np.array(shape[:2], dtype=np.float64) / 2          # 기준 코드 그대로: ori_shape(h, w)/2
    depth = (z + ROOT_Z).astype(np.float64)
    k3 = np.concatenate([(k2.astype(np.float64) - c) / FOCAL * depth, depth], axis=1)
    return k2.astype(np.float64), k3
