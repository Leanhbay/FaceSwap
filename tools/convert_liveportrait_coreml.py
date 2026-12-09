#!/usr/bin/env python3
"""
Convert LivePortrait (MIT License) to FP16 Core ML (.mlpackage) for iOS 16+ (A15 / iPhone 13 mini).
Exports 4 lightweight Core ML models for 2.3x Wide-Crop Source-Mouth Retargeting:
  1. lp_appearance.mlpackage      (~1.7 MB FP16) - runs ONCE on source photo, then unloaded!
  2. lp_motion.mlpackage          (~56 MB FP16)  - extracts 21x3 keypoints + expression per frame
  3. lp_stitching.mlpackage       (~0.1 MB FP16) - aligns retargeted mouth keypoints seamlessly
  4. lp_warping_spade.mlpackage   (~210 MB FP16) - synthesizes 100% pure source lips (NO TensorRT plugin!)
"""

import argparse
import os
import torch
import torch.nn.functional as F
import coremltools as ct
from huggingface_hub import hf_hub_download


def trilinear_grid_sample_coreml(vol: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
    """
    Core ML-native 5D trilinear grid_sample replacement (zero custom C++/TensorRT plugins).
    vol:  [N, C, D, H, W]
    grid: [N, Do, Ho, Wo, 3] in [-1, 1] (x, y, z)
    """
    N, C, D, H, W = vol.shape
    _, Do, Ho, Wo, _ = grid.shape

    gx = (grid[..., 0] + 1.0) * 0.5 * (W - 1)
    gy = (grid[..., 1] + 1.0) * 0.5 * (H - 1)
    gz = (grid[..., 2] + 1.0) * 0.5 * (D - 1)

    gx = torch.clamp(gx, 0.0, float(W - 1))
    gy = torch.clamp(gy, 0.0, float(H - 1))
    gz = torch.clamp(gz, 0.0, float(D - 1))

    x0 = torch.floor(gx).long()
    y0 = torch.floor(gy).long()
    z0 = torch.floor(gz).long()
    x1 = torch.clamp(x0 + 1, max=W - 1)
    y1 = torch.clamp(y0 + 1, max=H - 1)
    z1 = torch.clamp(z0 + 1, max=D - 1)

    wx = (gx - x0.float()).unsqueeze(1)
    wy = (gy - y0.float()).unsqueeze(1)
    wz = (gz - z0.float()).unsqueeze(1)

    vol_flat = vol.reshape(N, C, D * H * W)
    stride_z = H * W
    stride_y = W

    def gather_at(zi, yi, xi):
        idx = (zi * stride_z + yi * stride_y + xi).reshape(N, 1, Do * Ho * Wo).expand(N, C, -1)
        return torch.gather(vol_flat, 2, idx).reshape(N, C, Do, Ho, Wo)

    c000 = gather_at(z0, y0, x0)
    c001 = gather_at(z0, y0, x1)
    c010 = gather_at(z0, y1, x0)
    c011 = gather_at(z0, y1, x1)
    c100 = gather_at(z1, y0, x0)
    c101 = gather_at(z1, y0, x1)
    c110 = gather_at(z1, y1, x0)
    c111 = gather_at(z1, y1, x1)

    c00 = c000 * (1.0 - wx) + c001 * wx
    c01 = c010 * (1.0 - wx) + c011 * wx
    c10 = c100 * (1.0 - wx) + c101 * wx
    c11 = c110 * (1.0 - wx) + c111 * wx
    c0 = c00 * (1.0 - wy) + c01 * wy
    c1 = c10 * (1.0 - wy) + c11 * wy
    return c0 * (1.0 - wz) + c1 * wz


def patch_5d_grid_sample():
    orig_grid_sample = F.grid_sample

    def wrapped_grid_sample(inp, grid, mode="bilinear", padding_mode="zeros", align_corners=None):
        if inp.ndim == 5:
            return trilinear_grid_sample_coreml(inp, grid)
        return orig_grid_sample(inp, grid, mode=mode, padding_mode=padding_mode, align_corners=align_corners)

    F.grid_sample = wrapped_grid_sample


def convert_onnx_to_coreml_fp16(onnx_path: str, out_mlpackage: str, sample_inputs, input_specs, compute_units):
    import onnx2torch
    print(f"[1/3] Loading ONNX -> PyTorch: {os.path.basename(onnx_path)}", flush=True)
    torch_model = onnx2torch.convert(onnx_path).eval()

    print("[2/3] Tracing PyTorch graph (FP32)...", flush=True)
    with torch.no_grad():
        traced = torch.jit.trace(torch_model, sample_inputs, strict=False)

    print(f"[3/3] Converting to Core ML FP16 -> {out_mlpackage}", flush=True)
    mlmodel = ct.convert(
        traced,
        convert_to="mlprogram",
        inputs=input_specs,
        compute_precision=ct.precision.FLOAT16,
        minimum_deployment_target=ct.target.iOS16,
        compute_units=compute_units,
    )
    mlmodel.save(out_mlpackage)
    print(f"[OK] Saved {out_mlpackage}\n", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default="warmshao/FasterLivePortrait")
    parser.add_argument("--out", default="./FaceSwap/Resources/LivePortraitModels")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    patch_5d_grid_sample()

    # Standard ONNX files (use warping_spade.onnx, NOT warping_spade-fix.onnx which needs TensorRT plugin!)
    targets = [
        (
            "liveportrait_onnx/appearance_feature_extractor.onnx",
            "lp_appearance.mlpackage",
            (torch.randn(1, 3, 256, 256),),
            [ct.TensorType(name="img", shape=(1, 3, 256, 256))],
            ct.ComputeUnit.ALL,
        ),
        (
            "liveportrait_onnx/motion_extractor.onnx",
            "lp_motion.mlpackage",
            (torch.randn(1, 3, 256, 256),),
            [ct.TensorType(name="img", shape=(1, 3, 256, 256))],
            ct.ComputeUnit.ALL,
        ),
        (
            "liveportrait_onnx/stitching.onnx",
            "lp_stitching.mlpackage",
            (torch.randn(1, 126),),
            [ct.TensorType(name="input", shape=(1, 126))],
            ct.ComputeUnit.CPU_AND_NE,
        ),
        (
            "liveportrait_onnx/warping_spade.onnx",
            "lp_warping_spade.mlpackage",
            (
                torch.randn(1, 32, 16, 64, 64),
                torch.randn(1, 21, 3),
                torch.randn(1, 21, 3),
            ),
            [
                ct.TensorType(name="feature_3d", shape=(1, 32, 16, 64, 64)),
                ct.TensorType(name="kp_driving", shape=(1, 21, 3)),
                ct.TensorType(name="kp_source", shape=(1, 21, 3)),
            ],
            ct.ComputeUnit.CPU_AND_GPU,  # 5D gather runs fastest & safest on A15 Metal GPU
        ),
    ]

    for hf_file, out_name, sample_in, specs, cu in targets:
        out_pkg = os.path.join(args.out, out_name)
        manifest = os.path.join(out_pkg, "Manifest.json")
        if os.path.isfile(manifest):
            print(f"[CACHE] Already exists: {out_pkg}", flush=True)
            continue
        local_onnx = hf_hub_download(repo_id=args.repo, filename=hf_file)
        convert_onnx_to_coreml_fp16(local_onnx, out_pkg, sample_in, specs, cu)
        if not os.path.isfile(manifest):
            raise RuntimeError(f"Failed to generate {manifest}")

    print("ALL 4 LIVEPORTRAIT FP16 COREML MODELS READY:", args.out, flush=True)


if __name__ == "__main__":
    main()
