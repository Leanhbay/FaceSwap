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
import torch.nn as nn
import torch.nn.functional as F
import coremltools as ct
from huggingface_hub import hf_hub_download


def trilinear_grid_sample_coreml(
    vol: torch.Tensor,
    grid: torch.Tensor,
    align_corners: bool = False,
    padding_mode: str = "zeros",
) -> torch.Tensor:
    """
    Core ML-native 5D trilinear grid_sample replacement (zero custom C++/TensorRT plugins).
    vol:  [N, C, D, H, W]
    grid: [N, Do, Ho, Wo, 3] in [-1, 1] (x, y, z)
    """
    N, C, D, H, W = vol.shape
    _, Do, Ho, Wo, _ = grid.shape

    if align_corners:
        gx = (grid[..., 0] + 1.0) * 0.5 * float(W - 1)
        gy = (grid[..., 1] + 1.0) * 0.5 * float(H - 1)
        gz = (grid[..., 2] + 1.0) * 0.5 * float(D - 1)
    else:
        gx = ((grid[..., 0] + 1.0) * float(W) - 1.0) * 0.5
        gy = ((grid[..., 1] + 1.0) * float(H) - 1.0) * 0.5
        gz = ((grid[..., 2] + 1.0) * float(D) - 1.0) * 0.5

    if padding_mode == "zeros":
        in_bounds = (
            (gx >= 0.0) & (gx <= float(W - 1)) &
            (gy >= 0.0) & (gy <= float(H - 1)) &
            (gz >= 0.0) & (gz <= float(D - 1))
        ).to(vol.dtype).unsqueeze(1)
    else:
        in_bounds = None

    gx = torch.clamp(gx, 0.0, float(W - 1))
    gy = torch.clamp(gy, 0.0, float(H - 1))
    gz = torch.clamp(gz, 0.0, float(D - 1))

    # Keep all floor/clamp/stride math in float32, then cast to int64/int32 IMMEDIATELY
    # before torch.gather so coremltools MIL gather_along_axis always receives int32 indices!
    x0_f = torch.floor(gx)
    y0_f = torch.floor(gy)
    z0_f = torch.floor(gz)
    x1_f = torch.clamp(x0_f + 1.0, max=float(W - 1))
    y1_f = torch.clamp(y0_f + 1.0, max=float(H - 1))
    z1_f = torch.clamp(z0_f + 1.0, max=float(D - 1))

    wx = (gx - x0_f).unsqueeze(1)
    wy = (gy - y0_f).unsqueeze(1)
    wz = (gz - z0_f).unsqueeze(1)

    vol_flat = vol.reshape(N, C, D * H * W)
    stride_z = float(H * W)
    stride_y = float(W)

    def gather_at(zi_f, yi_f, xi_f):
        idx_f = (zi_f * stride_z + yi_f * stride_y + xi_f).reshape(N, 1, Do * Ho * Wo).expand(N, C, -1)
        idx = idx_f.to(torch.int64)
        return torch.gather(vol_flat, 2, idx).reshape(N, C, Do, Ho, Wo)

    c000 = gather_at(z0_f, y0_f, x0_f)
    c001 = gather_at(z0_f, y0_f, x1_f)
    c010 = gather_at(z0_f, y1_f, x0_f)
    c011 = gather_at(z0_f, y1_f, x1_f)
    c100 = gather_at(z1_f, y0_f, x0_f)
    c101 = gather_at(z1_f, y0_f, x1_f)
    c110 = gather_at(z1_f, y1_f, x0_f)
    c111 = gather_at(z1_f, y1_f, x1_f)

    c00 = c000 * (1.0 - wx) + c001 * wx
    c01 = c010 * (1.0 - wx) + c011 * wx
    c10 = c100 * (1.0 - wx) + c101 * wx
    c11 = c110 * (1.0 - wx) + c111 * wx
    c0 = c00 * (1.0 - wy) + c01 * wy
    c1 = c10 * (1.0 - wy) + c11 * wy
    out = c0 * (1.0 - wz) + c1 * wz
    if in_bounds is not None:
        out = out * in_bounds
    return out


def register_onnx2torch_gridsample():
    """Register ONNX GridSample (opset 16/20/22) in onnx2torch with 5D Core ML trilinear support."""
    from onnx2torch.node_converters.registry import add_converter
    from onnx2torch.onnx_graph import OnnxGraph
    from onnx2torch.onnx_node import OnnxNode
    from onnx2torch.utils.common import OnnxToTorchModule, OperationConverterResult, onnx_mapping_from_node

    class OnnxGridSample(nn.Module, OnnxToTorchModule):
        def __init__(self, mode: str = "bilinear", padding_mode: str = "zeros", align_corners: bool = False):
            super().__init__()
            self.mode = mode
            self.padding_mode = padding_mode
            self.align_corners = align_corners

        def forward(self, inp: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
            if inp.ndim == 5:
                return trilinear_grid_sample_coreml(
                    inp, grid, align_corners=self.align_corners, padding_mode=self.padding_mode
                )
            return F.grid_sample(
                inp,
                grid,
                mode=self.mode,
                padding_mode=self.padding_mode,
                align_corners=self.align_corners,
            )

    @add_converter(operation_type="GridSample", version=16)
    @add_converter(operation_type="GridSample", version=20)
    @add_converter(operation_type="GridSample", version=22)
    def _(node: OnnxNode, graph: OnnxGraph) -> OperationConverterResult:
        raw_mode = node.attributes.get("mode", "linear")
        if isinstance(raw_mode, bytes):
            raw_mode = raw_mode.decode("utf-8")
        mode_map = {"linear": "bilinear", "bilinear": "bilinear", "nearest": "nearest", "cubic": "bicubic", "bicubic": "bicubic"}
        mode = mode_map.get(str(raw_mode).lower(), "bilinear")

        raw_pad = node.attributes.get("padding_mode", "zeros")
        if isinstance(raw_pad, bytes):
            raw_pad = raw_pad.decode("utf-8")
        pad = str(raw_pad).lower()
        if pad not in ("zeros", "border", "reflection"):
            pad = "zeros"

        align_corners = bool(node.attributes.get("align_corners", 0))
        return OperationConverterResult(
            torch_module=OnnxGridSample(mode=mode, padding_mode=pad, align_corners=align_corners),
            onnx_mapping=onnx_mapping_from_node(node=node),
        )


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
    register_onnx2torch_gridsample()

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
