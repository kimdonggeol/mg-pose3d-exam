"""기준 이미지(pose3d_reference) 안에서 두 모델을 ONNX 로 내보낸다.

  python export_onnx.py --out /w/onnx

det.onnx  : 입력 img (N,3,640,640) float32 BGR 0~255 (114 패딩 포함)
            출력 score (N,) = 사람 클래스 최고 점수, box (N,4) = 그 상자 (640 공간, [0,640] 로 자름)
pose.onnx : 입력 img (N,3,384,288) float32 BGR 0~255
            출력 locs (N,133,3) = SimCC argmax 칸 번호 (점수 ≤ 0 이면 -1), score (N,133)

정규화·사람 고르기·argmax 를 그래프 안에 넣어 서버 쪽 일을 줄인다.
사람 최고 점수 상자는 NMS 를 거쳐도 반드시 남으므로 NMS 없이 최댓값만 고르면 기준과 같다.
"""
import argparse
import sys
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, "/m/reference_v1/reference_v1")
from make_answers import load_models  # noqa: E402


class DetWrapper(nn.Module):
    def __init__(self, det):
        super().__init__()
        self.backbone, self.neck, self.head = det.backbone, det.neck, det.bbox_head
        p = det.data_preprocessor
        self.register_buffer("mean", p.mean.view(1, 3, 1, 1).clone())
        self.register_buffer("std", p.std.view(1, 3, 1, 1).clone())
        assert not p._channel_conversion, "RTMDet 은 BGR 그대로 받는다"
        sizes = [(640 // s, 640 // s) for s in (8, 16, 32)]
        priors = self.head.prior_generator.grid_priors(sizes, device="cpu", with_stride=False)
        self.register_buffer("points", torch.cat(priors, 0)[:, :2].clone())   # (A,2) x,y

    def forward(self, img):
        x = (img - self.mean) / self.std
        cls_scores, bbox_preds = self.head(self.neck(self.backbone(x)))
        n = img.shape[0]
        person = torch.cat([c[:, 0].reshape(n, -1) for c in cls_scores], 1).sigmoid()       # (N,A)
        dist = torch.cat([b.permute(0, 2, 3, 1).reshape(n, -1, 4) for b in bbox_preds], 1)  # (N,A,4)
        score, idx = person.max(1)
        d = torch.gather(dist, 1, idx.view(n, 1, 1).expand(n, 1, 4)).squeeze(1)
        p = self.points[idx]
        box = torch.stack([p[:, 0] - d[:, 0], p[:, 1] - d[:, 1], p[:, 0] + d[:, 2], p[:, 1] + d[:, 3]], 1)
        return score, box.clamp(0, 640)


class DetWrapperTop(DetWrapper):
    """사람 점수는 모든 위치에서, 상자 거리(reg)는 최고 점수 위치에서만 계산한다.

    reg 가지 = 3×3 conv 2개 + 1×1 conv 이므로 출력 1칸은 넥 특징 5×5 영역에만 의존한다.
    각 단계(stride 8/16/32)마다 그 칸 주변 5×5 를 떼어 와 padding 0 으로 conv 하고,
    원래 conv 의 0 패딩을 흉내 내려고 특징맵 밖에 해당하는 중간 결과(3×3)는 0 으로 지운다.
    분류 출력도 사람(0번) 채널만 계산한다.
    """

    def __init__(self, det):
        super().__init__(det)
        h = self.head
        assert not h.with_objectness and h.exp_on_reg and len(h.reg_convs[0]) == 2
        assert h.rtm_reg[0].kernel_size == (1, 1) and h.rtm_cls[0].kernel_size == (1, 1)
        import copy
        self.reg = nn.ModuleList()
        for convs in h.reg_convs:
            cs = copy.deepcopy(convs)
            for m in cs:
                m.conv.padding = (0, 0)
            self.reg.append(cs)
        self.cls_w = nn.ParameterList([nn.Parameter(c.weight[:1].clone()) for c in h.rtm_cls])
        self.cls_b = nn.ParameterList([nn.Parameter(c.bias[:1].clone()) for c in h.rtm_cls])
        self.strides = (8, 16, 32)

    def forward(self, img):
        x = (img - self.mean) / self.std
        feats = self.neck(self.backbone(x))
        h, n = self.head, img.shape[0]
        person, sizes = [], []
        for lv, f in enumerate(feats):
            c = f
            for layer in h.cls_convs[lv]:
                c = layer(c)
            person.append(nn.functional.conv2d(c, self.cls_w[lv], self.cls_b[lv]).reshape(n, -1))
            sizes.append((f.shape[2], f.shape[3]))
        score, idx = torch.cat(person, 1).sigmoid().max(1)                 # (N,)
        dists, starts = [], 0
        for lv, (f, (fh, fw), s) in enumerate(zip(feats, sizes, self.strides)):
            local = (idx - starts).clamp(0, fh * fw - 1)                    # 이 단계 기준 위치 (아니면 아무 값)
            starts += fh * fw
            yy, xx = local // fw, local % fw
            fp = nn.functional.pad(f, (2, 2, 2, 2))                         # (N,C,fh+4,fw+4)
            pw = fw + 4
            off = torch.arange(5, device=img.device)
            iy = yy.view(n, 1, 1) + off.view(1, 5, 1)                       # 패딩 좌표 = 원 좌표 + 2 - 2
            ix = xx.view(n, 1, 1) + off.view(1, 1, 5)
            flat = (iy * pw + ix).view(n, 1, 25).expand(n, f.shape[1], 25)
            patch = torch.gather(fp.flatten(2), 2, flat).view(n, f.shape[1], 5, 5)
            r = self.reg[lv][0](patch)                                      # (N,C,3,3)
            o3 = torch.arange(3, device=img.device) - 1
            my = ((yy.view(n, 1) + o3.view(1, 3)) >= 0) & ((yy.view(n, 1) + o3.view(1, 3)) < fh)
            mx = ((xx.view(n, 1) + o3.view(1, 3)) >= 0) & ((xx.view(n, 1) + o3.view(1, 3)) < fw)
            r = r * (my.view(n, 1, 3, 1) & mx.view(n, 1, 1, 3)).to(r.dtype)
            r = self.reg[lv][1](r)                                          # (N,C,1,1)
            dists.append(h.rtm_reg[lv](r).exp().view(n, 4) * s)
        lv_of = (idx >= sizes[0][0] * sizes[0][1]).long() + \
            (idx >= sizes[0][0] * sizes[0][1] + sizes[1][0] * sizes[1][1]).long()
        d = torch.stack(dists, 1).gather(1, lv_of.view(n, 1, 1).expand(n, 1, 4)).squeeze(1)
        p = self.points[idx]
        box = torch.stack([p[:, 0] - d[:, 0], p[:, 1] - d[:, 1], p[:, 0] + d[:, 2], p[:, 1] + d[:, 3]], 1)
        return score, box.clamp(0, 640)


class DetWrapperDyn(DetWrapper):
    """입력 높이·너비가 32 의 배수면 아무 크기나 받는다 (패딩을 줄여 계산량 절감).

    앵커 좌표를 그래프 안에서 만들고, 상자는 기준처럼 640 으로 자른다
    (기준은 640×640 패딩 공간에서 자르므로 원본 밖 패딩 영역까지 상자가 갈 수 있다).
    """

    def forward(self, img):
        x = (img - self.mean) / self.std
        cls_scores, bbox_preds = self.head(self.neck(self.backbone(x)))
        n = img.shape[0]
        pts = []
        for c, s in zip(cls_scores, (8, 16, 32)):
            h, w = c.shape[2], c.shape[3]
            ys = torch.arange(h, device=img.device, dtype=torch.float32) * s
            xs = torch.arange(w, device=img.device, dtype=torch.float32) * s
            yy = ys.view(-1, 1).expand(h, w).reshape(-1)
            xx = xs.view(1, -1).expand(h, w).reshape(-1)
            pts.append(torch.stack([xx, yy], 1))
        points = torch.cat(pts, 0)
        person = torch.cat([c[:, 0].reshape(n, -1) for c in cls_scores], 1).sigmoid()
        dist = torch.cat([b.permute(0, 2, 3, 1).reshape(n, -1, 4) for b in bbox_preds], 1)
        score, idx = person.max(1)
        d = torch.gather(dist, 1, idx.view(n, 1, 1).expand(n, 1, 4)).squeeze(1)
        p = points[idx]
        box = torch.stack([p[:, 0] - d[:, 0], p[:, 1] - d[:, 1], p[:, 0] + d[:, 2], p[:, 1] + d[:, 3]], 1)
        return score, box.clamp(0, 640)


class PoseWrapper(nn.Module):
    def __init__(self, pose):
        super().__init__()
        self.backbone, self.neck, self.head = pose.backbone, pose.neck, pose.head
        p = pose.data_preprocessor
        self.register_buffer("mean", p.mean.view(1, 3, 1, 1).clone())
        self.register_buffer("std", p.std.view(1, 3, 1, 1).clone())
        assert p._channel_conversion, "RTMW3D 는 RGB 로 바꿔 받는다"

    def forward(self, img):
        x = (img.flip(1) - self.mean) / self.std
        feats = self.backbone(x)
        if self.neck is not None:
            feats = self.neck(feats)
        sx, sy, sz = self.head(feats)
        vx, ix = sx.max(-1)
        vy, iy = sy.max(-1)
        _, iz = sz.max(-1)
        locs = torch.stack([ix, iy, iz], -1).float()
        val = torch.minimum(vx, vy)
        locs = torch.where((val <= 0).unsqueeze(-1), torch.full_like(locs, -1.0), locs)
        return locs, val


class DetWrapperTopHW(DetWrapperTop):
    """DetWrapperTop 을 고정 크기 (H,W) 입력용으로 (패딩을 줄인 검출: 640×480 · 480×640).
    앵커 좌표만 (H,W) 격자로 다시 만들고, 상자는 기준처럼 640 으로 자른다 → 같은 배율이면 상자가 같다."""

    def __init__(self, det, h, w):
        super().__init__(det)
        sizes = [(h // s, w // s) for s in (8, 16, 32)]
        priors = self.head.prior_generator.grid_priors(sizes, device="cpu", with_stride=False)
        self.points = torch.cat(priors, 0)[:, :2].clone()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--top-shape", default="", help="H,W 고정 크기 det_top_HxW.onnx 만 내보내기 (예: 480,640)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--dyn-only", action="store_true", help="가변 크기 det_dyn.onnx 만 내보내기")
    ap.add_argument("--top-only", action="store_true", help="reg 를 최고 점수 위치만 계산하는 det_top.onnx 만 (기존 래퍼와 비교 후)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    det, pose = load_models("cpu")
    det.eval()
    pose.eval()
    if args.top_shape:
        h, w = map(int, args.top_shape.split(","))
        m = DetWrapperTopHW(det, h, w).eval()
        with torch.no_grad():
            torch.onnx.export(m, torch.rand(1, 3, h, w) * 255, str(args.out / f"det_top_{h}x{w}.onnx"),
                              input_names=["img"], output_names=["score", "box"], opset_version=args.opset,
                              dynamic_axes={"img": {0: "n"}, "score": {0: "n"}, "box": {0: "n"}})
        print("exported", h, w)
        return
    if args.top_only:
        import cv2
        import numpy as np
        sys.path.insert(0, "/inf")
        import prepost as pp
        full, top = DetWrapper(det).eval(), DetWrapperTop(det).eval()
        files = sorted(Path("/m/coco_val/images").glob("*.jpg"))[:48]
        if files:   # 실제 사진(있으면)으로 비교, 없으면 무작위 입력
            x = torch.from_numpy(np.stack([pp.det_resize(cv2.imread(str(f)))[0] for f in files])).permute(0, 3, 1, 2).float()
        else:
            x = torch.rand(48, 3, 640, 640) * 255
        # 경계 사례: 사진을 뒤집거나 잘라 사람이 가장자리·다른 단계에 걸리게
        x = torch.cat([x, x.flip(3), x.flip(2), torch.roll(x, 300, 3)])
        with torch.no_grad():
            for i in range(0, len(x), 16):
                s1, b1 = full(x[i:i + 16])
                s2, b2 = top(x[i:i + 16])
                print(f"비교 {i:3d}~: 점수 최대차 {float((s1 - s2).abs().max()):.2e} · 상자 최대차 {float((b1 - b2).abs().max()):.4f}px")
            torch.onnx.export(top, x[:1], str(args.out / "det_top.onnx"), input_names=["img"], output_names=["score", "box"],
                              opset_version=args.opset, dynamic_axes={"img": {0: "n"}, "score": {0: "n"}, "box": {0: "n"}})
        print("det_top.onnx", round((args.out / "det_top.onnx").stat().st_size / 1e6, 1), "MB")
        return
    if args.dyn_only:
        dd = DetWrapperDyn(det).eval()
        with torch.no_grad():
            torch.onnx.export(dd, torch.rand(1, 3, 480, 640) * 255, str(args.out / "det_dyn.onnx"),
                              input_names=["img"], output_names=["score", "box"], opset_version=args.opset,
                              dynamic_axes={"img": {0: "n", 2: "h", 3: "w"}, "score": {0: "n"}, "box": {0: "n"}})
        print("det_dyn.onnx", round((args.out / "det_dyn.onnx").stat().st_size / 1e6, 1), "MB")
        return
    dw, pw = DetWrapper(det).eval(), PoseWrapper(pose).eval()

    with torch.no_grad():
        torch.onnx.export(dw, torch.rand(1, 3, 640, 640) * 255, str(args.out / "det.onnx"),
                          input_names=["img"], output_names=["score", "box"], opset_version=args.opset,
                          dynamic_axes={"img": {0: "n"}, "score": {0: "n"}, "box": {0: "n"}})
        torch.onnx.export(pw, torch.rand(1, 3, 384, 288) * 255, str(args.out / "pose.onnx"),
                          input_names=["img"], output_names=["locs", "score"], opset_version=args.opset,
                          dynamic_axes={"img": {0: "n"}, "locs": {0: "n"}, "score": {0: "n"}})
        # 래퍼 자체를 저장해 두면 GPU 쪽(PyTorch)에서도 같은 그래프로 비교할 수 있다
        torch.save({"det": dw.state_dict(), "pose": pw.state_dict()}, args.out / "wrappers_state.pt")
    for f in ("det.onnx", "pose.onnx"):
        print(f, round((args.out / f).stat().st_size / 1e6, 1), "MB")


if __name__ == "__main__":
    main()
