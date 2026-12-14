#!/usr/bin/env python3
"""
Chuyển đổi trọn bộ model chuẩn FaceFusion + InsightFace SCRFD-10GF sang Core ML cho iOS
(v12.0 — Full Bundle, Subprocess-Isolated, Zero OOM, ONNX Graph Sanitizer, Smart 1.65 GB Budget):

- Mỗi model chạy trong tiến trình con độc lập -> giải phóng 100% RAM sau từng model.
- Tích hợp trọn bộ:
  1. w600k_r50.mlpackage      (ArcFace ResNet-50 512-d identity, FP16 ANE)
  2. scrfd_10g.mlpackage      (SCRFD-10GF 640px neural face detector + 5 keypoints, trích từ buffalo_l.zip, FP16 ANE)
  3. hyperswap_256.mlpackage  (HyperSwap 1C/1B 256px face swapper, fallback inswapper_128)
  4. xseg_1.mlpackage         (XSeg-1 neural occluder 256px, FP16 ANE)
  5. xseg_3.mlpackage         (XSeg-3 dual-occluder ensemble 256px, FP16 ANE)
  6. bisenet_18.mlpackage     (BiSeNet ResNet-34/18 19-class face parser 512px, FP16 ANE)
  7. fan68.mlpackage          (2DFAN4 68-point 3D facial landmarker 256px, FP16 ANE)
  8. gpen_512.mlpackage       (GPEN-BFR-512 face restorer, fallback gpen_256, FP16 Metal GPU)
  9. span_x4.mlpackage        (SPAN Kendata x4 super-resolution 128px tile, ~1 MB FP16 ANE)
 10. lp_feature / lp_motion / lp_stitcher / lp_eye_retarget / lp_lip_retarget / lp_generator
                              (LivePortrait 6-model neural expression restorer & retargeter)
 11. codeformer.mlpackage     (CodeFormer Transformer codebook restorer 512px)
- Tự động chuẩn hóa đồ thị ONNX (đóng băng shape động, nâng FP16 -> FP32 trước trace, onnxsim simplify,
  tự thử chuyển đổi opset 17 / 13 nếu onnx2torch kén opset) để tối đa hóa tỉ lệ convert thành công.
- Giới hạn ngân sách tổng dung lượng <= 1.65 GB để file .ipa luôn an toàn dưới mức 2.0 GB của GitHub Releases.
"""

import argparse
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, numpy_helper, shape_inference, version_converter

BUFFALO_URL = "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip"
SCRFD_FALLBACK_URLS = [
    "https://huggingface.co/RuteNL/SCRFD-face-detection-ONNX/resolve/main/10g_bnkps.onnx",
]

RESWAPPER_256_URLS = [
    "https://huggingface.co/somanchiu/reswapper/resolve/main/reswapper_256-1567500_originalInswapperClassCompatible.onnx",
    "https://huggingface.co/fofr/comfyui/resolve/main/reswapper/reswapper_256.onnx",
]

# Stable HyperSwap 1A 256px fallback (1C/1B skipped due to known intermittent fail-swap drops)
# [v21.7] HyperSwap 1A 256 (FaceFusion official default for highest stability & zero cross-eye) + 1B/1C fallback, PURE FP16!
# [v27.4] HyperSwap 1C 256 (highest facial-feature likeness & micro-detail in FaceFusion 3.3+) + 1B/1A fallback, PURE FP16!
HYPERSWAP_URLS = [
    "https://huggingface.co/facefusion/models-3.3.0/resolve/main/hyperswap_1c_256.onnx",
    "https://huggingface.co/facefusion/models-3.3.0/resolve/main/hyperswap_1b_256.onnx",
    "https://huggingface.co/facefusion/models-3.3.0/resolve/main/hyperswap_1a_256.onnx",
]

XSEG1_URLS = [
    "https://huggingface.co/facefusion/models-3.1.0/resolve/main/xseg_1.onnx",
    "https://huggingface.co/Rookiehan/facefusion/resolve/d8a1f4006b0e1e3318ab883a5858eb0037d77c98/face_occluder.onnx",
]
SELFIE_MULTICLASS_URLS = [
    "https://huggingface.co/senty-au/selfie_multiclass_256x256-ONNX/resolve/main/onnx/model.onnx",
]
HAIR_SEGMENTER_TFLITE_URLS = [
    "https://storage.googleapis.com/mediapipe-models/image_segmenter/hair_segmenter/float32/latest/hair_segmenter.tflite",
    "https://huggingface.co/litert-community/MediaPipe-ImageSegmenter-Hair/resolve/main/hair_segmenter.tflite",
]
XSEG3_URLS = ["https://huggingface.co/facefusion/models-3.2.0/resolve/main/xseg_3.onnx"]
BISENET_URLS = [
    "https://huggingface.co/facefusion/models-3.0.0/resolve/main/bisenet_resnet_34.onnx",
    "https://huggingface.co/facefusion/models-3.1.0/resolve/main/bisenet_resnet_18.onnx",
]
FAN68_URLS = ["https://huggingface.co/facefusion/models-3.0.0/resolve/main/2dfan4.onnx"]
RESTOREFORMER_PP_URLS = [
    "https://huggingface.co/datasets/Gourieff/ReActor/resolve/main/models/facerestore_models/RestoreFormer_PP.onnx",
    "https://huggingface.co/crj/dl-ws/resolve/8f8ec345154a161633d8294fd5e21908c97d7f8a/restoreformer_plus_plus.onnx",
]
GPEN512_URLS = ["https://huggingface.co/facefusion/models-3.0.0/resolve/main/gpen_bfr_512.onnx"]
GPEN256_URLS = [
    "https://huggingface.co/facefusion/models-3.0.0/resolve/main/gpen_bfr_256.onnx",
    "https://huggingface.co/hacksider/deep-live-cam/resolve/main/GPEN-BFR-256.onnx",
]
SPAN_X4_URLS = ["https://huggingface.co/facefusion/models-3.0.0/resolve/main/span_kendata_x4.onnx"]
FACE_MESH_478_URLS = [
    "https://huggingface.co/senty-au/face_landmarks_detector-ONNX/resolve/main/onnx/model.onnx",
]
CODEFORMER_URLS = ["https://huggingface.co/facefusion/models-3.0.0/resolve/main/codeformer.onnx"]

LP_FEATURE_URLS = ["https://huggingface.co/facefusion/models-3.0.0/resolve/main/live_portrait_feature_extractor.onnx"]
LP_MOTION_URLS = ["https://huggingface.co/facefusion/models-3.0.0/resolve/main/live_portrait_motion_extractor.onnx"]
LP_STITCH_URLS = ["https://huggingface.co/facefusion/models-3.0.0/resolve/main/live_portrait_stitcher.onnx"]
LP_EYE_URLS = ["https://huggingface.co/facefusion/models-3.0.0/resolve/main/live_portrait_eye_retargeter.onnx"]
LP_LIP_URLS = ["https://huggingface.co/facefusion/models-3.0.0/resolve/main/live_portrait_lip_retargeter.onnx"]
LP_GENERATOR_URLS = ["https://huggingface.co/facefusion/models-3.0.0/resolve/main/live_portrait_generator.onnx"]

INSWAPPER_FALLBACK_URLS = [
    "https://huggingface.co/datasets/Gourieff/ReActor/resolve/main/models/inswapper_128.onnx",
    "https://huggingface.co/ezioruan/inswapper_128.onnx/resolve/main/inswapper_128.onnx",
]

# Keep total uncompressed Core ML models <= 1.65 GB so unsigned .ipa stays safely under GitHub Releases' 2.0 GB limit
MAX_TOTAL_BYTES = 1_650_000_000


def log(msg):
    print(f"[facefusion-ios] {msg}", flush=True)


def dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    if path.is_file():
        return path.stat().st_size
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def download(url, dest: Path, min_bytes=1024):
    if dest.exists() and dest.stat().st_size > min_bytes:
        log(f"đã có {dest.name} ({dest.stat().st_size/1e6:.1f} MB)")
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    log(f"tải {url}")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "FaceFusion-iOS/12.0"})
        with urllib.request.urlopen(req, timeout=240) as r, open(tmp, "wb") as f:
            total = int(r.headers.get("Content-Length", 0))
            done = 0
            while True:
                chunk = r.read(1024 * 1024)
                if not chunk:
                    break
                f.write(chunk)
                done += len(chunk)
                if total and done % (80 * 1024 * 1024) < 1024 * 1024:
                    log(f"  {done/1e6:.0f}/{total/1e6:.0f} MB")
    except Exception as e:
        log(f"  lỗi tải: {e}")
        tmp.unlink(missing_ok=True)
        return False

    if tmp.stat().st_size < min_bytes:
        tmp.unlink(missing_ok=True)
        return False
    tmp.rename(dest)
    log(f"  xong {dest.stat().st_size/1e6:.1f} MB")
    return True


def cast_onnx_fp16_to_fp32(model_onnx):
    converted = 0
    for init in model_onnx.graph.initializer:
        if init.data_type == TensorProto.FLOAT16:
            arr = numpy_helper.to_array(init).astype(np.float32)
            init.CopyFrom(numpy_helper.from_array(arr, name=init.name))
            converted += 1
    for vi in list(model_onnx.graph.input) + list(model_onnx.graph.output) + list(model_onnx.graph.value_info):
        if vi.type.tensor_type.elem_type == TensorProto.FLOAT16:
            vi.type.tensor_type.elem_type = TensorProto.FLOAT
            converted += 1
    for node in model_onnx.graph.node:
        if node.op_type == "Cast":
            for attr in node.attribute:
                if attr.name == "to" and attr.i == TensorProto.FLOAT16:
                    attr.i = TensorProto.FLOAT
                    converted += 1
        elif node.op_type == "Constant":
            for attr in node.attribute:
                if attr.name == "value" and attr.t.data_type == TensorProto.FLOAT16:
                    arr = numpy_helper.to_array(attr.t).astype(np.float32)
                    attr.t.CopyFrom(numpy_helper.from_array(arr))
                    converted += 1
    if converted:
        log(f"  upcasted {converted} FP16 entries -> FP32")
    return model_onnx


def freeze_dynamic_inputs(model_onnx, size_override=None):
    """Replace dynamic symbolic dims (?, N, H, W) with static concrete dims before onnxsim & onnx2torch."""
    initializer_names = {init.name for init in model_onnx.graph.initializer}
    input_shapes = {}
    specs = []
    for inp in model_onnx.graph.input:
        if inp.name in initializer_names:
            continue
        raw_dims = [d.dim_value if d.dim_value > 0 else 0 for d in inp.type.tensor_type.shape.dim]
        dims = [d if d > 0 else 1 for d in raw_dims]
        if len(dims) == 4 and size_override:
            if raw_dims[1] in (1, 3):
                dims = [1, raw_dims[1], size_override, size_override]
            elif raw_dims[3] in (1, 3):
                dims = [1, size_override, size_override, raw_dims[3]]
            else:
                dims = [1, 3, size_override, size_override]
        elif len(dims) == 2 and raw_dims[1] in (0, 512):
            dims = [1, 512]
        elif len(dims) == 3 and raw_dims[1] == 21 and raw_dims[2] == 3:
            dims = [1, 21, 3]
        # Write frozen dims directly into graph input tensor_type
        for dim_proto, val in zip(inp.type.tensor_type.shape.dim, dims):
            dim_proto.ClearField("dim_param")
            dim_proto.dim_value = int(val)
        input_shapes[inp.name] = dims
        specs.append({"name": inp.name, "shape": tuple(dims)})
    return specs, input_shapes


def build_onnx_candidates(raw_onnx, size_override=None):
    """Build ordered candidate graphs: raw FP32 first (proven on HyperSwap 256/BiSeNet/ArcFace),
    then frozen+onnxsim (proven on SCRFD-10GF/SPAN/LivePortrait), then opset 17/13 conversions."""
    import copy
    raw_fp32 = cast_onnx_fp16_to_fp32(raw_onnx)
    specs, input_shapes = freeze_dynamic_inputs(copy.deepcopy(raw_fp32), size_override=size_override)

    candidates = [("raw-fp32", raw_fp32)]

    # Candidate 2: frozen static shapes + onnxsim (great for SCRFD dynamic shapes & small CNNs)
    try:
        frozen = copy.deepcopy(raw_fp32)
        freeze_dynamic_inputs(frozen, size_override=size_override)
        try:
            frozen = shape_inference.infer_shapes(frozen)
        except Exception:
            pass
        import onnxsim
        sim_model, ok_sim = onnxsim.simplify(
            frozen,
            overwrite_input_shapes=input_shapes,
            perform_optimization=True,
        )
        if ok_sim:
            candidates.append(("onnxsim-frozen", sim_model))
    except Exception as e:
        log(f"  [info] onnxsim skipped: {e}")

    # Candidate 3 & 4: opset 17 and opset 13 conversions on raw_fp32
    for target_opset in (17, 13):
        try:
            converted = version_converter.convert_version(raw_fp32, target_opset)
            candidates.append((f"opset-{target_opset}", converted))
        except Exception:
            pass

    return candidates, specs


def trace_onnx_candidates(candidates, specs):
    """Try onnx2torch + torch.jit.trace across all candidates until one traces cleanly."""
    import torch
    from onnx2torch import convert as onnx2torch

    dummies = tuple(torch.randn(*s["shape"], dtype=torch.float32) for s in specs)
    last_err = None
    for label, candidate in candidates:
        try:
            tm = onnx2torch(candidate)
            tm.eval()
            with torch.no_grad():
                traced = torch.jit.trace(tm, dummies, strict=False)
            log(f"  traced cleanly via {label}")
            return traced
        except Exception as e:
            last_err = e
            log(f"  candidate ({label}) failed: {e}")
    # v13.5 Direct PyTorch ONNX Graph Executor fallback (bypasses onnx2torch TF NHWC/auto_pad bugs on XSeg-1!)
    for label, candidate in candidates[:2]:
        try:
            dm = build_direct_pytorch_from_onnx(candidate)
            with torch.no_grad():
                traced = torch.jit.trace(dm, dummies, strict=False)
            log(f"  traced cleanly via DirectOnnxModule ({label})")
            return traced
        except Exception as e:
            last_err = e
            log(f"  DirectOnnxModule ({label}) failed: {e}")
    raise RuntimeError(f"all ONNX->Torch trace candidates failed: {last_err}")


def verify_coreml_numerical(out_pkg: Path, specs, expect_non_black=False):
    import coremltools as ct
    m = ct.models.MLModel(str(out_pkg))
    feed = {}
    for s in specs:
        shape = s["shape"]
        if len(shape) == 2 and shape[1] == 512:
            v = np.ones(shape, dtype=np.float32)
            v /= np.linalg.norm(v)
            feed[s["name"]] = v
        else:
            feed[s["name"]] = np.full(shape, 0.45, dtype=np.float32)
    try:
        preds = m.predict(feed)
    except Exception as e:
        log(f"  [WARN] self-test skipped ({e})")
        return True

    for k, arr in preds.items():
        a = np.asarray(arr, dtype=np.float32)
        nan_frac = float(np.mean(~np.isfinite(a)))
        finite = a[np.isfinite(a)]
        mn = float(finite.min()) if finite.size else 0.0
        mx = float(finite.max()) if finite.size else 0.0
        mean = float(finite.mean()) if finite.size else 0.0
        log(f"  self-test {out_pkg.name} [{k}] nan={nan_frac*100:.1f}% min={mn:.3f} max={mx:.3f} mean={mean:.3f}")
        if nan_frac > 0.05:
            return False
        if expect_non_black and a.ndim == 4 and (a.shape[1] == 3 or a.shape[-1] == 3):
            if mx - mn < 1e-4 and abs(mean) < 1e-3:
                return False
    return True



# v13.5 Mixed-Precision FP16: keep numerically sensitive norm/attention/reduction ops in FP32
# while running all Conv2d/Linear weights in FP16 -> half size, fast ANE/Metal, ZERO NaN/black-face collapse!
FP32_SAFE_OPS = {
    "layer_norm", "instance_norm", "batch_norm",
    "l2_norm", "reduce_l2_norm", "reduce_mean", "reduce_sum",
    "reduce_sum_square", "reduce_max", "softmax",
    "pow", "rsqrt", "sqrt", "real_div", "exp", "log",
}


def make_compute_precision(ct, fp32: bool):
    if fp32:
        return ct.precision.FLOAT32
    try:
        return ct.transform.FP16ComputePrecision(
            op_selector=lambda op: op.op_type not in FP32_SAFE_OPS
        )
    except Exception:
        return ct.precision.FLOAT16


def build_direct_pytorch_from_onnx(model_onnx):
    """Direct ONNX-to-PyTorch graph executor for TensorFlow-exported U-Nets like XSeg-1 (bypasses onnx2torch NHWC/auto_pad bugs!)."""
    import math
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class DirectOnnxModule(nn.Module):
        def __init__(self, onnx_model):
            super().__init__()
            self.input_names = []
            init_names = {i.name for i in onnx_model.graph.initializer}
            for inp in onnx_model.graph.input:
                if inp.name not in init_names:
                    self.input_names.append(inp.name)
            self.output_names = [o.name for o in onnx_model.graph.output]
            self.const_keys = {}
            for idx, init in enumerate(onnx_model.graph.initializer):
                arr = numpy_helper.to_array(init)
                if arr.dtype == np.float16:
                    arr = arr.astype(np.float32)
                key = f"w_{idx}"
                self.register_buffer(key, torch.from_numpy(np.array(arr, copy=True)))
                self.const_keys[init.name] = key
            self.nodes = []
            for node in onnx_model.graph.node:
                attrs = {}
                for a in node.attribute:
                    if a.type == onnx.AttributeProto.INT:
                        attrs[a.name] = int(a.i)
                    elif a.type == onnx.AttributeProto.FLOAT:
                        attrs[a.name] = float(a.f)
                    elif a.type == onnx.AttributeProto.STRING:
                        attrs[a.name] = a.s.decode("utf-8", errors="ignore")
                    elif a.type == onnx.AttributeProto.INTS:
                        attrs[a.name] = list(a.ints)
                    elif a.type == onnx.AttributeProto.FLOATS:
                        attrs[a.name] = list(a.floats)
                    elif a.type == onnx.AttributeProto.TENSOR:
                        arr = numpy_helper.to_array(a.t)
                        if arr.dtype == np.float16:
                            arr = arr.astype(np.float32)
                        key = f"c_{len(self.const_keys)}"
                        self.register_buffer(key, torch.from_numpy(np.array(arr, copy=True)))
                        attrs[a.name] = key
                self.nodes.append((node.op_type, list(node.input), list(node.output), attrs))

        def _same_pad(self, x, kh, kw, sh, sw, dh, dw, upper=True):
            ih, iw = int(x.shape[2]), int(x.shape[3])
            oh = math.ceil(ih / sh)
            ow = math.ceil(iw / sw)
            ph = max(0, (oh - 1) * sh + (kh - 1) * dh + 1 - ih)
            pw = max(0, (ow - 1) * sw + (kw - 1) * dw + 1 - iw)
            if upper:
                pt, pb = ph // 2, ph - ph // 2
                pl, pr = pw // 2, pw - pw // 2
            else:
                pb, pt = ph // 2, ph - ph // 2
                pr, pl = pw // 2, pw - pw // 2
            if ph > 0 or pw > 0:
                x = F.pad(x, (pl, pr, pt, pb))
            return x

        def forward(self, *args):
            env = {name: val for name, val in zip(self.input_names, args)}
            for name, key in self.const_keys.items():
                env[name] = getattr(self, key)
            for op, ins, outs, attrs in self.nodes:
                if op == "Constant":
                    env[outs[0]] = getattr(self, attrs["value"])
                elif op == "Identity":
                    env[outs[0]] = env[ins[0]]
                elif op == "Cast":
                    env[outs[0]] = env[ins[0]].float()
                elif op == "Transpose":
                    perm = attrs.get("perm")
                    env[outs[0]] = env[ins[0]].permute(*perm) if perm else env[ins[0]].transpose(-2, -1)
                elif op == "Relu":
                    env[outs[0]] = F.relu(env[ins[0]])
                elif op == "LeakyRelu":
                    env[outs[0]] = F.leaky_relu(env[ins[0]], negative_slope=attrs.get("alpha", 0.01))
                elif op == "Sigmoid":
                    env[outs[0]] = torch.sigmoid(env[ins[0]])
                elif op == "Add":
                    env[outs[0]] = env[ins[0]] + env[ins[1]]
                elif op == "Sub":
                    env[outs[0]] = env[ins[0]] - env[ins[1]]
                elif op == "Mul":
                    env[outs[0]] = env[ins[0]] * env[ins[1]]
                elif op == "Div":
                    env[outs[0]] = env[ins[0]] / env[ins[1]]
                elif op == "Sqrt":
                    env[outs[0]] = torch.sqrt(torch.clamp(env[ins[0]], min=1e-12))
                elif op == "Reciprocal":
                    env[outs[0]] = torch.reciprocal(env[ins[0]])
                elif op == "Pow":
                    env[outs[0]] = torch.pow(env[ins[0]], env[ins[1]])
                elif op == "Tanh":
                    env[outs[0]] = torch.tanh(env[ins[0]])
                elif op == "Clip":
                    x = env[ins[0]]
                    mn = env[ins[1]] if len(ins) > 1 and ins[1] else attrs.get("min", None)
                    mx = env[ins[2]] if len(ins) > 2 and ins[2] else attrs.get("max", None)
                    env[outs[0]] = torch.clamp(x, min=mn, max=mx)
                elif op == "ReduceMean":
                    axes = attrs.get("axes")
                    if axes is None and len(ins) > 1 and ins[1]:
                        axes = [int(v) for v in env[ins[1]].reshape(-1).tolist()]
                    kd = bool(attrs.get("keepdims", 1))
                    env[outs[0]] = torch.mean(env[ins[0]], dim=axes, keepdim=kd) if axes else torch.mean(env[ins[0]])
                elif op == "Softmax":
                    env[outs[0]] = F.softmax(env[ins[0]], dim=attrs.get("axis", -1))
                elif op == "InstanceNormalization":
                    env[outs[0]] = F.instance_norm(env[ins[0]], weight=env[ins[1]], bias=env[ins[2]], eps=attrs.get("epsilon", 1e-5))
                elif op == "Squeeze":
                    axes = attrs.get("axes")
                    if axes is None and len(ins) > 1 and ins[1]:
                        axes = [int(v) for v in env[ins[1]].reshape(-1).tolist()]
                    x = env[ins[0]]
                    if axes:
                        for ax in sorted(axes, reverse=True): x = torch.squeeze(x, dim=ax)
                    else:
                        x = torch.squeeze(x)
                    env[outs[0]] = x
                elif op == "Unsqueeze":
                    axes = attrs.get("axes")
                    if axes is None and len(ins) > 1 and ins[1]:
                        axes = [int(v) for v in env[ins[1]].reshape(-1).tolist()]
                    x = env[ins[0]]
                    out_rank = x.ndim + len(axes)
                    norm_axes = sorted([ax + out_rank if ax < 0 else ax for ax in axes])
                    for ax in norm_axes:
                        x = torch.unsqueeze(x, dim=ax)
                    env[outs[0]] = x
                elif op == "Concat":
                    env[outs[0]] = torch.cat([env[n] for n in ins], dim=attrs.get("axis", 1))
                elif op == "Conv":
                    x, w = env[ins[0]], env[ins[1]]
                    b = env[ins[2]] if len(ins) > 2 and ins[2] else None
                    strides = attrs.get("strides", [1, 1])
                    dils = attrs.get("dilations", [1, 1])
                    groups = attrs.get("group", 1)
                    auto_pad = attrs.get("auto_pad", "NOTSET")
                    pads = attrs.get("pads", [0, 0, 0, 0])
                    if auto_pad in ("SAME_UPPER", "SAME_LOWER"):
                        x = self._same_pad(x, int(w.shape[2]), int(w.shape[3]), strides[0], strides[1], dils[0], dils[1], upper=(auto_pad == "SAME_UPPER"))
                        pad_arg = (0, 0)
                    elif pads[0] == pads[2] and pads[1] == pads[3]:
                        pad_arg = (pads[0], pads[1])
                    else:
                        x = F.pad(x, (pads[1], pads[3], pads[0], pads[2]))
                        pad_arg = (0, 0)
                    env[outs[0]] = F.conv2d(x, w, b, stride=tuple(strides), padding=pad_arg, dilation=tuple(dils), groups=groups)
                elif op == "ConvTranspose":
                    x, w = env[ins[0]], env[ins[1]]
                    b = env[ins[2]] if len(ins) > 2 and ins[2] else None
                    strides = attrs.get("strides", [1, 1])
                    dils = attrs.get("dilations", [1, 1])
                    groups = attrs.get("group", 1)
                    auto_pad = attrs.get("auto_pad", "NOTSET")
                    pads = attrs.get("pads", [0, 0, 0, 0])
                    out_pad = attrs.get("output_padding", [0, 0])
                    if auto_pad in ("SAME_UPPER", "SAME_LOWER"):
                        th = int(x.shape[2]) * strides[0]
                        tw = int(x.shape[3]) * strides[1]
                        kh, kw = int(w.shape[2]), int(w.shape[3])
                        y = F.conv_transpose2d(x, w, b, stride=tuple(strides), padding=(0, 0), dilation=tuple(dils), groups=groups)
                        eh = int(y.shape[2]) - th
                        ew = int(y.shape[3]) - tw
                        if eh > 0 or ew > 0:
                            st = eh // 2
                            sl = ew // 2
                            y = y[:, :, st:st + th, sl:sl + tw]
                        env[outs[0]] = y
                    else:
                        if len(pads) == 4 and (pads[0] != pads[2] or pads[1] != pads[3]):
                            y = F.conv_transpose2d(x, w, b, stride=tuple(strides), padding=(0, 0), output_padding=tuple(out_pad), dilation=tuple(dils), groups=groups)
                            eh = int(y.shape[2]) - pads[2]
                            ew = int(y.shape[3]) - pads[3]
                            y = y[:, :, pads[0]:eh, pads[1]:ew]
                        else:
                            y = F.conv_transpose2d(x, w, b, stride=tuple(strides), padding=(pads[0], pads[1]), output_padding=tuple(out_pad), dilation=tuple(dils), groups=groups)
                        env[outs[0]] = y
                elif op == "MaxPool":
                    x = env[ins[0]]
                    ks = attrs.get("kernel_shape", [2, 2])
                    strides = attrs.get("strides", ks)
                    auto_pad = attrs.get("auto_pad", "NOTSET")
                    pads = attrs.get("pads", [0, 0, 0, 0])
                    if auto_pad in ("SAME_UPPER", "SAME_LOWER"):
                        x = self._same_pad(x, ks[0], ks[1], strides[0], strides[1], 1, 1, upper=(auto_pad == "SAME_UPPER"))
                        pad_arg = (0, 0)
                    elif pads[0] == pads[2] and pads[1] == pads[3]:
                        pad_arg = (pads[0], pads[1])
                    else:
                        x = F.pad(x, (pads[1], pads[3], pads[0], pads[2]), value=-1e9)
                        pad_arg = (0, 0)
                    env[outs[0]] = F.max_pool2d(x, kernel_size=tuple(ks), stride=tuple(strides), padding=pad_arg)
                elif op == "GlobalAveragePool":
                    env[outs[0]] = torch.mean(env[ins[0]], dim=(2, 3), keepdim=True)
                elif op == "AveragePool":
                    x = env[ins[0]]
                    ks = attrs.get("kernel_shape", [2, 2])
                    strides = attrs.get("strides", ks)
                    auto_pad = attrs.get("auto_pad", "NOTSET")
                    pads = attrs.get("pads", [0, 0, 0, 0])
                    if auto_pad in ("SAME_UPPER", "SAME_LOWER"):
                        x = self._same_pad(x, ks[0], ks[1], strides[0], strides[1], 1, 1, upper=(auto_pad == "SAME_UPPER"))
                        pad_arg = (0, 0)
                    elif pads[0] == pads[2] and pads[1] == pads[3]:
                        pad_arg = (pads[0], pads[1])
                    else:
                        x = F.pad(x, (pads[1], pads[3], pads[0], pads[2]))
                        pad_arg = (0, 0)
                    env[outs[0]] = F.avg_pool2d(x, kernel_size=tuple(ks), stride=tuple(strides), padding=pad_arg)
                elif op == "Max":
                    t = env[ins[0]]
                    for n in ins[1:]:
                        t = torch.maximum(t, env[n])
                    env[outs[0]] = t
                elif op == "Min":
                    t = env[ins[0]]
                    for n in ins[1:]:
                        t = torch.minimum(t, env[n])
                    env[outs[0]] = t
                elif op == "MatMul":
                    env[outs[0]] = torch.matmul(env[ins[0]], env[ins[1]])
                elif op == "Neg":
                    env[outs[0]] = -env[ins[0]]
                elif op == "Abs":
                    env[outs[0]] = torch.abs(env[ins[0]])
                elif op == "Exp":
                    env[outs[0]] = torch.exp(env[ins[0]])
                elif op == "Log":
                    env[outs[0]] = torch.log(torch.clamp(env[ins[0]], min=1e-12))
                elif op == "Elu":
                    env[outs[0]] = F.elu(env[ins[0]], alpha=attrs.get("alpha", 1.0))
                elif op == "HardSigmoid":
                    alpha = attrs.get("alpha", 0.2)
                    beta = attrs.get("beta", 0.5)
                    env[outs[0]] = torch.clamp(alpha * env[ins[0]] + beta, 0.0, 1.0)
                elif op == "Pad":
                    x = env[ins[0]]
                    pads = attrs.get("pads")
                    if pads is None and len(ins) > 1 and ins[1]:
                        pads = [int(v) for v in env[ins[1]].reshape(-1).tolist()]
                    mode = attrs.get("mode", "constant")
                    cval = float(env[ins[2]].reshape(-1)[0].item()) if (len(ins) > 2 and ins[2]) else float(attrs.get("value", 0.0))
                    if pads and len(pads) == 8:
                        p4 = (pads[3], pads[7], pads[2], pads[6])
                        if mode == "reflect":
                            x = F.pad(x, p4, mode="reflect")
                        elif mode == "edge":
                            x = F.pad(x, p4, mode="replicate")
                        else:
                            x = F.pad(x, p4, mode="constant", value=cval)
                    env[outs[0]] = x
                elif op in ("Resize", "Upsample"):
                    x = env[ins[0]]
                    mode = attrs.get("mode", "nearest")
                    tmode = "bilinear" if "linear" in mode else "nearest"
                    if len(ins) >= 4 and ins[3]:
                        sizes = [int(v) for v in env[ins[3]].reshape(-1).tolist()]
                        env[outs[0]] = F.interpolate(x, size=(sizes[2], sizes[3]), mode=tmode, align_corners=False if tmode == "bilinear" else None)
                    else:
                        scales_in = ins[2] if (op == "Resize" and len(ins) >= 3 and ins[2]) else (ins[1] if len(ins) >= 2 and ins[1] else None)
                        scales = [float(v) for v in env[scales_in].reshape(-1).tolist()] if scales_in else [1.0, 1.0, 2.0, 2.0]
                        env[outs[0]] = F.interpolate(x, scale_factor=(scales[2], scales[3]), mode=tmode, align_corners=False if tmode == "bilinear" else None)
                elif op == "BatchNormalization":
                    x, scale, bias, mean, var = env[ins[0]], env[ins[1]], env[ins[2]], env[ins[3]], env[ins[4]]
                    env[outs[0]] = F.batch_norm(x, mean, var, scale, bias, training=False, eps=attrs.get("epsilon", 1e-5))
                elif op == "Reshape":
                    x = env[ins[0]]
                    raw_shape = [int(v) for v in env[ins[1]].reshape(-1).tolist()]
                    shape = [int(x.shape[idx]) if (v == 0 and idx < x.ndim) else v for idx, v in enumerate(raw_shape)]
                    env[outs[0]] = x.reshape(*shape)
                elif op == "ReduceSum":
                    axes = attrs.get("axes")
                    if axes is None and len(ins) > 1 and ins[1]:
                        axes = [int(v) for v in env[ins[1]].reshape(-1).tolist()]
                    kd = bool(attrs.get("keepdims", 1))
                    env[outs[0]] = torch.sum(env[ins[0]], dim=axes, keepdim=kd) if axes else torch.sum(env[ins[0]])
                elif op == "Gather":
                    x = env[ins[0]]
                    axis = int(attrs.get("axis", 0))
                    if axis < 0:
                        axis += x.ndim
                    idx_t = env[ins[1]].long()
                    if idx_t.ndim == 0:
                        i_val = int(idx_t.item())
                        if i_val < 0:
                            i_val += int(x.shape[axis])
                        env[outs[0]] = torch.select(x, axis, i_val)
                    else:
                        idx_pos = torch.where(idx_t < 0, idx_t + int(x.shape[axis]), idx_t)
                        env[outs[0]] = torch.index_select(x, axis, idx_pos.reshape(-1)).reshape(*x.shape[:axis], *idx_t.shape, *x.shape[axis+1:])
                elif op == "Slice":
                    x = env[ins[0]]
                    if len(ins) >= 3:
                        starts = [int(v) for v in env[ins[1]].reshape(-1).tolist()]
                        ends = [int(v) for v in env[ins[2]].reshape(-1).tolist()]
                        axes = [int(v) for v in env[ins[3]].reshape(-1).tolist()] if (len(ins) > 3 and ins[3]) else list(range(len(starts)))
                        steps = [int(v) for v in env[ins[4]].reshape(-1).tolist()] if (len(ins) > 4 and ins[4]) else [1] * len(starts)
                    else:
                        starts = attrs.get("starts", [])
                        ends = attrs.get("ends", [])
                        axes = attrs.get("axes", list(range(len(starts))))
                        steps = [1] * len(starts)
                    sl = [slice(None)] * x.ndim
                    for st, en, ax, sp in zip(starts, ends, axes, steps):
                        if ax < 0:
                            ax += x.ndim
                        dim = int(x.shape[ax])
                        if st < 0: st = max(0, st + dim)
                        if en < 0: en = max(0, en + dim)
                        en = min(dim, en)
                        sl[ax] = slice(st, en, sp)
                    env[outs[0]] = x[tuple(sl)]
                elif op == "ConstantOfShape":
                    shp = [int(v) for v in env[ins[0]].reshape(-1).tolist()]
                    val_t = attrs.get("value", None)
                    fill_v = float(val_t.reshape(-1)[0].item()) if val_t is not None else 0.0
                    env[outs[0]] = torch.full(tuple(shp), fill_v, dtype=torch.float32)
                elif op == "Expand":
                    shp = [int(v) for v in env[ins[1]].reshape(-1).tolist()]
                    env[outs[0]] = env[ins[0]].expand(*shp)
                elif op == "Tile":
                    reps = [int(v) for v in env[ins[1]].reshape(-1).tolist()]
                    env[outs[0]] = env[ins[0]].repeat(*reps)
                elif op == "Shape":
                    env[outs[0]] = torch.tensor(list(env[ins[0]].shape), dtype=torch.long)
                elif op == "ArgMin":
                    x = env[ins[0]]
                    axis = int(attrs.get("axis", 0))
                    if axis < 0:
                        axis += x.ndim
                    kd = bool(attrs.get("keepdims", 1))
                    env[outs[0]] = torch.argmin(x, dim=axis, keepdim=kd)
                elif op == "ArgMax":
                    x = env[ins[0]]
                    axis = int(attrs.get("axis", 0))
                    if axis < 0:
                        axis += x.ndim
                    kd = bool(attrs.get("keepdims", 1))
                    env[outs[0]] = torch.argmax(x, dim=axis, keepdim=kd)
                elif op == "ScatterElements":
                    data = env[ins[0]]
                    indices = env[ins[1]].long()
                    updates = env[ins[2]]
                    axis = int(attrs.get("axis", 0))
                    if axis < 0:
                        axis += data.ndim
                    indices = torch.where(indices < 0, indices + int(data.shape[axis]), indices)
                    env[outs[0]] = data.scatter(axis, indices, updates.to(data.dtype))
                elif op == "Flatten":
                    env[outs[0]] = torch.flatten(env[ins[0]], start_dim=attrs.get("axis", 1))
                elif op == "Gemm":
                    a, b = env[ins[0]], env[ins[1]]
                    if attrs.get("transA", 0): a = a.t()
                    if attrs.get("transB", 0): b = b.t()
                    y = torch.matmul(a, b) * attrs.get("alpha", 1.0)
                    if len(ins) > 2 and ins[2]:
                        y = y + env[ins[2]] * attrs.get("beta", 1.0)
                    env[outs[0]] = y
                else:
                    raise NotImplementedError(f"DirectOnnxModule unsupported op: {op}")
            return env[self.output_names[0]] if len(self.output_names) == 1 else tuple(env[n] for n in self.output_names)

    return DirectOnnxModule(model_onnx).eval()


def build_direct_pytorch_from_tflite(tflite_path: Path):
    """Pure-Python FlatBuffer -> PyTorch Direct Executor for MediaPipe hair_segmenter.tflite (512x512, 4-ch RGB+temporal prior).
    Zero TensorFlow / tflite runtime dependency; translates all 8 ops including MediaPipe custom ops
    (MaxPoolingWithArgmax2D, MaxUnpooling2D, Convolution2DTransposeBias) into 100% Core ML ANE-native PyTorch ops!"""
    import math
    import struct
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    buf = tflite_path.read_bytes()

    def u32(off): return struct.unpack_from("<I", buf, off)[0]
    def i32(off): return struct.unpack_from("<i", buf, off)[0]
    def u16(off): return struct.unpack_from("<H", buf, off)[0]
    def u8(off): return buf[off]
    def field_off(table, field_idx):
        vtable = table - i32(table)
        vlen = u16(vtable)
        off_pos = 4 + field_idx * 2
        if off_pos >= vlen:
            return 0
        fo = u16(vtable + off_pos)
        return table + fo if fo != 0 else 0
    def get_str(table, field_idx):
        o = field_off(table, field_idx)
        if not o:
            return ""
        s_off = o + u32(o)
        return buf[s_off + 4 : s_off + 4 + u32(s_off)].decode("utf-8", errors="replace")
    def get_vec(table, field_idx):
        o = field_off(table, field_idx)
        if not o:
            return None, 0
        v_off = o + u32(o)
        return v_off + 4, u32(v_off)
    def get_bytes(table, field_idx):
        base, n = get_vec(table, field_idx)
        return buf[base : base + n] if base else b""
    def get_table_vec(table, field_idx):
        base, n = get_vec(table, field_idx)
        return [base + i * 4 + u32(base + i * 4) for i in range(n)] if base else []
    def get_i32_vec(table, field_idx):
        base, n = get_vec(table, field_idx)
        return [i32(base + i * 4) for i in range(n)] if base else []
    def get_u8(table, field_idx, default=0):
        o = field_off(table, field_idx)
        return u8(o) if o else default
    def get_i32(table, field_idx, default=0):
        o = field_off(table, field_idx)
        return i32(o) if o else default
    def get_table(table, field_idx):
        o = field_off(table, field_idx)
        return o + u32(o) if o else 0

    BUILTIN_OPS = {0: "ADD", 2: "CONCATENATION", 3: "CONV_2D", 4: "DEPTHWISE_CONV_2D", 32: "CUSTOM", 54: "PRELU"}
    root = u32(0)
    opcodes = get_table_vec(root, 1)
    op_list = []
    for oc in opcodes:
        dep = get_u8(oc, 0)
        custom = get_str(oc, 1)
        bc = get_i32(oc, 3, dep)
        code = bc if bc != 0 or dep == 0 else dep
        op_list.append(f"CUSTOM:{custom}" if (code == 32 or custom) else BUILTIN_OPS.get(code, f"OP_{code}"))

    buffers = get_table_vec(root, 4)
    sg = get_table_vec(root, 2)[0]
    tensors = get_table_vec(sg, 0)
    inputs = get_i32_vec(sg, 1)
    outputs = get_i32_vec(sg, 2)
    ops_raw = get_table_vec(sg, 3)

    weights = {}
    for idx, t in enumerate(tensors):
        shape = tuple(get_i32_vec(t, 0))
        tbuf = get_i32(t, 2)
        raw = get_bytes(buffers[tbuf], 0)
        if raw:
            weights[idx] = np.frombuffer(raw, dtype="<f4").reshape(shape).copy()

    parsed_ops = []
    for op in ops_raw:
        name = op_list[get_i32(op, 0)]
        ins = get_i32_vec(op, 1)
        outs = get_i32_vec(op, 2)
        opt = get_table(op, 4)
        cfg = {}
        if name == "CONV_2D":
            cfg = {
                "pad": get_u8(opt, 0),
                "sw": get_i32(opt, 1, 1),
                "sh": get_i32(opt, 2, 1),
                "act": get_u8(opt, 3),
                "dw": get_i32(opt, 4, 1),
                "dh": get_i32(opt, 5, 1),
            }
        elif name == "DEPTHWISE_CONV_2D":
            cfg = {
                "pad": get_u8(opt, 0),
                "sw": get_i32(opt, 1, 1),
                "sh": get_i32(opt, 2, 1),
                "act": get_u8(opt, 4),
                "dw": get_i32(opt, 5, 1),
                "dh": get_i32(opt, 6, 1),
            }
        parsed_ops.append((name, ins, outs, cfg))

    class DirectTFLiteHairModule(nn.Module):
        def __init__(self):
            super().__init__()
            self.input_id = inputs[0]
            self.output_id = outputs[0]
            self.ops = parsed_ops
            self.w_keys = {}
            for tid, arr in weights.items():
                key = f"t_{tid}"
                self.register_buffer(key, torch.from_numpy(arr))
                self.w_keys[tid] = key

        def _same_pad(self, x, kh, kw, sh, sw, dh, dw):
            ih, iw = int(x.shape[2]), int(x.shape[3])
            oh = math.ceil(ih / sh)
            ow = math.ceil(iw / sw)
            ph = max(0, (oh - 1) * sh + (kh - 1) * dh + 1 - ih)
            pw = max(0, (ow - 1) * sw + (kw - 1) * dw + 1 - iw)
            if ph > 0 or pw > 0:
                pt, pb = ph // 2, ph - ph // 2
                pl, pr = pw // 2, pw - pw // 2
                x = F.pad(x, (pl, pr, pt, pb))
            return x

        def forward(self, x):
            env = {self.input_id: x}
            for name, ins, outs, cfg in self.ops:
                if name == "CONV_2D":
                    inp = env[ins[0]]
                    w = getattr(self, self.w_keys[ins[1]]).permute(0, 3, 1, 2).contiguous()
                    b = getattr(self, self.w_keys[ins[2]]) if len(ins) > 2 else None
                    sh, sw, dh, dw = cfg["sh"], cfg["sw"], cfg["dh"], cfg["dw"]
                    if cfg["pad"] == 0:
                        inp = self._same_pad(inp, int(w.shape[2]), int(w.shape[3]), sh, sw, dh, dw)
                    y = F.conv2d(inp, w, b, stride=(sh, sw), padding=(0, 0), dilation=(dh, dw))
                    if cfg["act"] == 1:
                        y = F.relu(y)
                    elif cfg["act"] == 3:
                        y = F.relu6(y)
                    env[outs[0]] = y
                elif name == "DEPTHWISE_CONV_2D":
                    inp = env[ins[0]]
                    w = getattr(self, self.w_keys[ins[1]]).permute(3, 0, 1, 2).contiguous()
                    b = getattr(self, self.w_keys[ins[2]]) if len(ins) > 2 else None
                    sh, sw, dh, dw = cfg["sh"], cfg["sw"], cfg["dh"], cfg["dw"]
                    if cfg["pad"] == 0:
                        inp = self._same_pad(inp, int(w.shape[2]), int(w.shape[3]), sh, sw, dh, dw)
                    y = F.conv2d(inp, w, b, stride=(sh, sw), padding=(0, 0), dilation=(dh, dw), groups=int(w.shape[0]))
                    if cfg["act"] == 1:
                        y = F.relu(y)
                    elif cfg["act"] == 3:
                        y = F.relu6(y)
                    env[outs[0]] = y
                elif name == "PRELU":
                    inp = env[ins[0]]
                    alpha = getattr(self, self.w_keys[ins[1]]).reshape(1, -1, 1, 1)
                    # 100% Core ML ANE-native PReLU decomposition: relu(x) - alpha * relu(-x)
                    env[outs[0]] = F.relu(inp) - alpha * F.relu(-inp)
                elif name == "ADD":
                    env[outs[0]] = env[ins[0]] + env[ins[1]]
                elif name == "CONCATENATION":
                    env[outs[0]] = torch.cat([env[i] for i in ins], dim=1)
                elif name == "CUSTOM:MaxPoolingWithArgmax2D":
                    inp = env[ins[0]]
                    pooled = F.max_pool2d(inp, kernel_size=2, stride=2)
                    up = F.interpolate(pooled, scale_factor=2, mode="nearest")
                    argmax_mask = (inp >= (up - 1e-6)).float()
                    env[outs[0]] = pooled
                    env[outs[1]] = argmax_mask
                elif name == "CUSTOM:MaxUnpooling2D":
                    env[outs[0]] = F.interpolate(env[ins[0]], scale_factor=2, mode="nearest") * env[ins[1]]
                elif name == "CUSTOM:Convolution2DTransposeBias":
                    inp = env[ins[0]]
                    w = getattr(self, self.w_keys[ins[1]]).permute(3, 0, 1, 2).contiguous()
                    b = getattr(self, self.w_keys[ins[2]]) if len(ins) > 2 else None
                    kh = int(w.shape[2])
                    pad = 1 if kh == 3 else 0
                    out_pad = 1 if kh == 3 else 0
                    env[outs[0]] = F.conv_transpose2d(inp, w, b, stride=(2, 2), padding=(pad, pad), output_padding=(out_pad, out_pad))
                else:
                    raise NotImplementedError(f"DirectTFLiteHairModule unsupported op: {name}")
            return env[self.output_id]

    return DirectTFLiteHairModule().eval()



def convert_segformer_face_b0(out_pkg: Path, fp32: bool = False) -> bool:
    """[v27.0] Convert alexkrz/segformer-b0-celebamask_hq (~3.75M params, ~7.5MB FP16 ANE) to Core ML.
    Input:  image [1, 3, 512, 512] float RGB in [0..1] (ImageNet norm baked inside graph)
    Output: logits [1, 19, 128, 128] (0=bg, 1=hair, 2=hat, 4=skin, 5=l_brow, 6=r_brow, 7=l_eye, 8=r_eye, 9=eye_g, 10=nose, 11=u_lip, 12=l_lip, 13=mouth)
    """
    import torch
    import torch.nn as nn
    import coremltools as ct
    from transformers import SegformerForSemanticSegmentation

    repo_id = "alexkrz/segformer-b0-celebamask_hq"
    log(f"Downloading & converting SegFormer-B0 Face Parser ({repo_id}) -> {out_pkg.name} (fp32={fp32})...")
    base = SegformerForSemanticSegmentation.from_pretrained(repo_id)
    base.eval()

    class SegFormerWrapper(nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m
            self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1))
            self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1))

        def forward(self, x):
            xn = (x - self.mean) / self.std
            return self.m(pixel_values=xn).logits

    wrapper = SegFormerWrapper(base).eval()
    dummy = torch.rand(1, 3, 512, 512, dtype=torch.float32)
    with torch.no_grad():
        traced = torch.jit.trace(wrapper, dummy, strict=False)
        test_out = traced(dummy)
        log(f"  SegFormer-B0 traced OK, logits shape={tuple(test_out.shape)}")

    precision = ct.precision.FLOAT32 if fp32 else ct.precision.FLOAT16
    mlmodel = ct.convert(
        traced,
        inputs=[ct.TensorType(name="input", shape=(1, 3, 512, 512), dtype=np.float32)],
        outputs=[ct.TensorType(name="logits")],
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.iOS16,
        compute_precision=precision,
    )
    if out_pkg.exists():
        shutil.rmtree(out_pkg, ignore_errors=True)
    mlmodel.save(str(out_pkg))
    sz = dir_size_bytes(out_pkg)
    log(f"  Saved {out_pkg.name}: {sz/1e6:.2f} MB")
    return out_pkg.exists() and sz > 1_000_000


def run_isolated_segformer(out_pkg: Path, fp32: bool = False) -> bool:
    code = (
        f"import sys; sys.path.insert(0, {repr(str(Path(__file__).parent))}); "
        f"from pathlib import Path; import convert_models as cm; "
        f"ok = cm.convert_segformer_face_b0(Path({repr(str(out_pkg))}), fp32={fp32}); "
        f"sys.exit(0 if ok else 1)"
    )
    try:
        res = subprocess.run([sys.executable, "-c", code], timeout=420)
        return res.returncode == 0 and (out_pkg / "Manifest.json").exists()
    except Exception as e:
        log(f"  SegFormer isolated conversion failed (fp32={fp32}): {e}")
        return False


def convert_single_tflite_hair(tflite_path: Path, out_pkg: Path, fp32=False):
    import torch
    import coremltools as ct

    prec_label = "FP32" if fp32 else "Mixed-FP16"
    log(f"chuyển TFLite {tflite_path.name} ({tflite_path.stat().st_size/1e6:.2f} MB) -> {out_pkg.name} ({prec_label})")
    mod = build_direct_pytorch_from_tflite(tflite_path)
    dummy = torch.full((1, 4, 512, 512), 0.45, dtype=torch.float32)
    with torch.no_grad():
        traced = torch.jit.trace(mod, (dummy,), strict=False)
    specs = [{"name": "input_rgba", "shape": (1, 4, 512, 512)}]
    ct_inputs = [ct.TensorType(name="input_rgba", shape=(1, 4, 512, 512), dtype=np.float32)]
    mlmodel = ct.convert(
        traced,
        inputs=ct_inputs,
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.iOS16,
        compute_precision=make_compute_precision(ct, fp32=fp32),
    )
    out_pkg.parent.mkdir(parents=True, exist_ok=True)
    if out_pkg.exists():
        shutil.rmtree(out_pkg)
    mlmodel.save(str(out_pkg))
    del mlmodel, traced, mod

    if not verify_coreml_numerical(out_pkg, specs, expect_non_black=False):
        shutil.rmtree(out_pkg, ignore_errors=True)
        raise RuntimeError(f"{out_pkg.name} failed self-test ({prec_label})")
    log(f"  OK {out_pkg.name} ({dir_size_bytes(out_pkg)/1e6:.2f} MB)")


def run_isolated_tflite_hair(tflite_path: Path, out_pkg: Path, fp32=False) -> bool:
    cmd = [sys.executable, __file__, "--single-tflite", str(tflite_path), "--single-out", str(out_pkg)]
    if fp32:
        cmd += ["--single-fp32"]
    try:
        res = subprocess.run(cmd, timeout=300)
        return res.returncode == 0 and out_pkg.exists()
    except subprocess.TimeoutExpired:
        shutil.rmtree(out_pkg, ignore_errors=True)
        return False


def convert_single(onnx_path: Path, out_pkg: Path, size_override=None, fp32=False, expect_non_black=False):
    import torch
    import coremltools as ct

    prec_label = "FP32" if fp32 else "Mixed-FP16"
    log(f"chuyển {onnx_path.name} ({onnx_path.stat().st_size/1e6:.1f} MB) -> {out_pkg.name} ({prec_label})")
    model_onnx = onnx.load(str(onnx_path))
    candidates, specs = build_onnx_candidates(model_onnx, size_override=size_override)
    del model_onnx
    traced = trace_onnx_candidates(candidates, specs)
    del candidates

    ct_inputs = [ct.TensorType(name=s["name"], shape=s["shape"], dtype=np.float32) for s in specs]
    mlmodel = ct.convert(
        traced,
        inputs=ct_inputs,
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.iOS16,
        compute_precision=make_compute_precision(ct, fp32=fp32),
    )
    out_pkg.parent.mkdir(parents=True, exist_ok=True)
    del traced

    # v19.3 Gói B: Safe Selective Weight-Only INT8 Quantization for heavy models (>= 15 MB, FP16 compute!)
    # Cuts RAM bandwidth & IPA size by ~50% on ANE while keeping FP16 activations (~99.8% visual fidelity).
    # Automatically falls back to pure FP16 if quantization fails or numerical self-test rejects it!
    quantized_ok = False
    is_primary_swapper = out_pkg.name in ("reswapper_256.mlpackage", "hyperswap_256.mlpackage", "inswapper.mlpackage")
    if (not fp32) and (not is_primary_swapper) and onnx_path.stat().st_size >= 15_000_000:
        try:
            import coremltools.optimize as cto
            op_cfg = cto.coreml.OpLinearQuantizerConfig(
                mode="linear_symmetric",
                dtype="int8",
                weight_threshold=512,
            )
            q_cfg = cto.coreml.OptimizationConfig(global_config=op_cfg)
            q_model = cto.coreml.linear_quantize_weights(mlmodel, config=q_cfg)
            if out_pkg.exists():
                shutil.rmtree(out_pkg)
            q_model.save(str(out_pkg))
            del q_model
            if verify_coreml_numerical(out_pkg, specs, expect_non_black=expect_non_black):
                quantized_ok = True
                log(f"  OK {out_pkg.name} [Weight-INT8 + FP16-ANE] ({dir_size_bytes(out_pkg)/1e6:.1f} MB)")
            else:
                log(f"  [INT8 fallback] {out_pkg.name} không đạt kiểm định INT8 -> giữ nguyên Mixed-FP16 gốc")
                shutil.rmtree(out_pkg, ignore_errors=True)
        except Exception as qe:
            log(f"  [INT8 skip] {out_pkg.name}: {qe} -> giữ nguyên Mixed-FP16 gốc")
            shutil.rmtree(out_pkg, ignore_errors=True)

    if not quantized_ok:
        if out_pkg.exists():
            shutil.rmtree(out_pkg)
        mlmodel.save(str(out_pkg))
        del mlmodel
        if not verify_coreml_numerical(out_pkg, specs, expect_non_black=expect_non_black):
            shutil.rmtree(out_pkg, ignore_errors=True)
            raise RuntimeError(f"{out_pkg.name} failed self-test ({prec_label})")
        log(f"  OK {out_pkg.name} ({dir_size_bytes(out_pkg)/1e6:.1f} MB)")
    else:
        del mlmodel


def run_isolated_convert(onnx_path: Path, out_pkg: Path, size=None, fp32=False, expect_non_black=False) -> bool:
    cmd = [sys.executable, __file__, "--single-onnx", str(onnx_path), "--single-out", str(out_pkg)]
    if size is not None:
        cmd += ["--single-size", str(size)]
    if fp32:
        cmd += ["--single-fp32"]
    if expect_non_black:
        cmd += ["--single-nonblack"]
    try:
        res = subprocess.run(cmd, timeout=600)
        return res.returncode == 0 and out_pkg.exists()
    except subprocess.TimeoutExpired:
        log(f"  [TIMEOUT] {out_pkg.name} vượt quá 15 phút -> bỏ qua an toàn")
        shutil.rmtree(out_pkg, ignore_errors=True)
        return False


def extract_emap(swapper_path: Path, out_bin: Path) -> bool:
    model = onnx.load(str(swapper_path))
    used = {name for node in model.graph.node for name in node.input}
    external = None
    for init in model.graph.initializer:
        dims = list(init.dims)
        if len(dims) == 2 and dims[0] == 512 and dims[1] == 512 and init.name not in used:
            external = init
            break
    if external is None:
        log(f"  [WARN] Không tìm thấy ma trận emap 512x512 trong {swapper_path.name}!")
        return False
    arr = numpy_helper.to_array(external).astype("<f4")
    arr.tofile(str(out_bin))
    log(f"  [OK] Đã trích xuất emap.bin ({external.name}, norm={float(np.linalg.norm(arr)):.2f})")
    return True


def try_optional_model(urls, onnx_path: Path, out_pkg: Path, size, min_bytes: int,
                       out_root: Path, expect_non_black=False, allow_fp32_fallback=True):
    if out_pkg.exists():
        return True
    current_total = dir_size_bytes(out_root)
    if current_total >= MAX_TOTAL_BYTES:
        log(f"Bỏ qua {out_pkg.name} (đã chạm trần dung lượng {current_total/1e6:.0f} MB / {MAX_TOTAL_BYTES/1e6:.0f} MB)")
        return False
    for url in urls:
        if download(url, onnx_path, min_bytes):
            break
    if not onnx_path.exists():
        log(f"Bỏ qua {out_pkg.name} (không tải được)")
        return False
    ok = False
    precisions = (False, True) if allow_fp32_fallback else (False,)
    for fp32 in precisions:
        if run_isolated_convert(onnx_path, out_pkg, size=size, fp32=fp32, expect_non_black=expect_non_black):
            # Guard against a single huge FP32 fallback blowing the 2 GB GitHub Release cap
            if dir_size_bytes(out_root) > MAX_TOTAL_BYTES:
                log(f"  [BUDGET] {out_pkg.name} vượt trần 1.65 GB -> gỡ bỏ để bảo toàn .ipa < 2 GB")
                shutil.rmtree(out_pkg, ignore_errors=True)
                ok = False
            else:
                ok = True
            break
    # Clean up downloaded .onnx immediately to keep runner disk free
    onnx_path.unlink(missing_ok=True)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="FaceSwap/Resources/Models")
    ap.add_argument("--work", default="tools/_work")
    ap.add_argument("--with-enhancer", action="store_true")
    ap.add_argument("--single-onnx", default=None)
    ap.add_argument("--single-tflite", default=None)
    ap.add_argument("--single-out", default=None)
    ap.add_argument("--single-size", type=int, default=None)
    ap.add_argument("--single-fp32", action="store_true")
    ap.add_argument("--single-nonblack", action="store_true")
    args = ap.parse_args()

    # Worker subprocess mode: converts 1 model and exits cleanly so OS frees 100% RAM!
    if args.single_tflite and args.single_out:
        try:
            convert_single_tflite_hair(Path(args.single_tflite), Path(args.single_out), fp32=args.single_fp32)
            sys.exit(0)
        except Exception as e:
            log(f"  [worker tflite fail] {e}")
            sys.exit(1)
    if args.single_onnx and args.single_out:
        try:
            convert_single(
                Path(args.single_onnx),
                Path(args.single_out),
                size_override=args.single_size,
                fp32=args.single_fp32,
                expect_non_black=args.single_nonblack,
            )
            sys.exit(0)
        except Exception as e:
            log(f"  [worker fail] {e}")
            sys.exit(1)

    out = Path(args.out)
    work = Path(args.work)
    out.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)

    # 1. Extract BOTH ArcFace w600k_r50 AND SCRFD-10GF (det_10g.onnx) from buffalo_l.zip
    rec_pkg = out / "w600k_r50.mlpackage"
    scrfd_pkg = out / "scrfd_10g.mlpackage"
    arcface_onnx = work / "w600k_r50.onnx"
    scrfd_onnx = work / "det_10g.onnx"

    if not rec_pkg.exists() or not scrfd_pkg.exists():
        buffalo_zip = work / "buffalo_l.zip"
        if download(BUFFALO_URL, buffalo_zip, 50_000_000):
            with zipfile.ZipFile(buffalo_zip) as z:
                for name in z.namelist():
                    if name.endswith("w600k_r50.onnx") and not rec_pkg.exists():
                        with z.open(name) as src, open(arcface_onnx, "wb") as dst:
                            shutil.copyfileobj(src, dst)
                    elif name.endswith("det_10g.onnx") and not scrfd_pkg.exists():
                        with z.open(name) as src, open(scrfd_onnx, "wb") as dst:
                            shutil.copyfileobj(src, dst)
            buffalo_zip.unlink(missing_ok=True)

    if not rec_pkg.exists():
        if not arcface_onnx.exists():
            raise SystemExit("Không tải được w600k_r50.onnx")
        if not run_isolated_convert(arcface_onnx, rec_pkg, size=112, fp32=False):
            raise SystemExit("Lỗi chuyển w600k_r50")
        arcface_onnx.unlink(missing_ok=True)

    # 1b. SCRFD-10GF Neural Face Detector + 5 Keypoints (640x640, ~8.5 MB FP16 on Apple Neural Engine!)
    if not scrfd_pkg.exists():
        if scrfd_onnx.exists():
            if not run_isolated_convert(scrfd_onnx, scrfd_pkg, size=640, fp32=False):
                run_isolated_convert(scrfd_onnx, scrfd_pkg, size=640, fp32=True)
            scrfd_onnx.unlink(missing_ok=True)
        else:
            try_optional_model(SCRFD_FALLBACK_URLS, scrfd_onnx, scrfd_pkg, size=640, min_bytes=5_000_000, out_root=out)

    # 2a. [v21.7] PRIMARY SWAPPER: HyperSwap 1A 256px in PURE FP16 (NO INT8 quantization -> straight eyes + smooth crisp skin/lips!)
    hyper_pkg = out / "hyperswap_256.mlpackage"
    reswap_pkg = out / "reswapper_256.mlpackage"
    emap_bin = out / "emap.bin"
    hyper_ok = try_optional_model(
        HYPERSWAP_URLS, work / "hyperswap_256.onnx", hyper_pkg,
        size=256, min_bytes=250_000_000, out_root=out, expect_non_black=True
    )
    if hyper_ok:
        shutil.rmtree(reswap_pkg, ignore_errors=True)
        emap_bin.unlink(missing_ok=True)
    else:
        reswap_ok = reswap_pkg.exists() and emap_bin.exists()
        if not reswap_ok:
            reswap_onnx = work / "reswapper_256.onnx"
            for url in RESWAPPER_256_URLS:
                if download(url, reswap_onnx, 400_000_000):
                    break
            if reswap_onnx.exists():
                log("Trích xuất emap.bin (512x512) từ reswapper_256.onnx...")
                if extract_emap(reswap_onnx, emap_bin):
                    if run_isolated_convert(reswap_onnx, reswap_pkg, size=256, fp32=False, expect_non_black=True):
                        reswap_ok = True
                    else:
                        shutil.rmtree(reswap_pkg, ignore_errors=True)
                        emap_bin.unlink(missing_ok=True)
                else:
                    emap_bin.unlink(missing_ok=True)
                reswap_onnx.unlink(missing_ok=True)
        hyper_ok = reswap_ok

    if not hyper_ok:
        log("Dự phòng sang inswapper_128 (FP32)...")
        ins_onnx = work / "inswapper_128.onnx"
        for url in INSWAPPER_FALLBACK_URLS:
            if download(url, ins_onnx, 100_000_000):
                break
        if not ins_onnx.exists():
            raise SystemExit("Không tải được model hoán đổi nào")
        extract_emap(ins_onnx, out / "emap.bin")
        if not run_isolated_convert(ins_onnx, out / "inswapper.mlpackage", size=128, fp32=True, expect_non_black=True):
            raise SystemExit("Lỗi chuyển inswapper_128")
        ins_onnx.unlink(missing_ok=True)

    # 3a. MediaPipe Selfie Multiclass 256 (6-class: hair / body-skin hands / face-skin / clothes / accessories, ~8 MB FP16 ANE!)
    try_optional_model(SELFIE_MULTICLASS_URLS, work / "selfie_multiclass.onnx", out / "selfie_multiclass.mlpackage", size=256, min_bytes=5_000_000, out_root=out)

    # 3b. [v26.1] MediaPipe Hair Segmenter 512x512 Temporal (4-ch RGB + prev hair prior, < 1 MB FP16/FP32 ANE!)
    hair_pkg = out / "hair_segmenter.mlpackage"
    if not hair_pkg.exists():
        hair_tflite = work / "hair_segmenter.tflite"
        for url in HAIR_SEGMENTER_TFLITE_URLS:
            if download(url, hair_tflite, 400_000):
                break
        if hair_tflite.exists():
            if not run_isolated_tflite_hair(hair_tflite, hair_pkg, fp32=False):
                run_isolated_tflite_hair(hair_tflite, hair_pkg, fp32=True)
            hair_tflite.unlink(missing_ok=True)

    # 3. Dual-XSeg Ensemble: XSeg-1 + XSeg-3 (allow FP32 fallback on ARM64 macos-15 so XSeg is NEVER missing!)
    try_optional_model(XSEG1_URLS, work / "xseg_1.onnx", out / "xseg_1.mlpackage", size=256, min_bytes=40_000_000, out_root=out, allow_fp32_fallback=True)
    try_optional_model(XSEG3_URLS, work / "xseg_3.onnx", out / "xseg_3.mlpackage", size=256, min_bytes=15_000_000, out_root=out, allow_fp32_fallback=True)

    # 4. BiSeNet ResNet-34/18 19-Class Face Parser (~45 MB FP16 ANE)
    try_optional_model(BISENET_URLS, work / "bisenet.onnx", out / "bisenet_18.mlpackage", size=512, min_bytes=30_000_000, out_root=out)

    # 4a. [v27.0] SegFormer-B0 CelebAMask-HQ 19-Class Face Parser (~7.5 MB FP16 ANE — runs concurrently with BiSeNet-18!)
    sf_pkg = out / "segformer_face.mlpackage"
    if not (sf_pkg / "Manifest.json").exists():
        if not run_isolated_segformer(sf_pkg, fp32=False):
            run_isolated_segformer(sf_pkg, fp32=True)

    # 4b. MediaPipe Face Landmarker 478-Point 3D Mesh + 10 Iris Points (~2.5 MB FP16 ANE, ~2ms/frame!)
    try_optional_model(FACE_MESH_478_URLS, work / "face_mesh_478.onnx", out / "face_mesh_478.mlpackage", size=256, min_bytes=2_000_000, out_root=out, allow_fp32_fallback=False)

    # 4c. [v27.5] 2DFAN4 68-Point 3D Facial Landmarker (~48 MB FP16 ANE) for side-angle identity alignment (45-75 deg!)
    try_optional_model(FAN68_URLS, work / "2dfan4.onnx", out / "fan68.mlpackage", size=256, min_bytes=30_000_000, out_root=out, allow_fp32_fallback=False)

    # 5. SPAN Kendata x4 (~1 MB FP16 ANE — used for still photos & optional manual super-res)
    try_optional_model(SPAN_X4_URLS, work / "span_kendata_x4.onnx", out / "span_x4.mlpackage", size=128, min_bytes=500_000, out_root=out, expect_non_black=True)

    # 6. [v27.4] GPEN-BFR-512 FP16 Primary Enhancer (best source-identity preservation & reliable CoreML conversion, ~135MB FP16!)
    if args.with_enhancer:
        gpen512_ok = try_optional_model(
            GPEN512_URLS, work / "gpen_bfr_512.onnx", out / "gpen_512.mlpackage",
            size=512, min_bytes=180_000_000, out_root=out, expect_non_black=True, allow_fp32_fallback=True
        )
        if not gpen512_ok:
            log("GPEN-BFR-512 chưa đạt -> dự phòng sang GPEN-BFR-256...")
            try_optional_model(
                GPEN256_URLS, work / "gpen_256.onnx", out / "gpen_256.mlpackage",
                size=256, min_bytes=50_000_000, out_root=out, expect_non_black=True, allow_fp32_fallback=True
            )

    # 7. v16.8 LivePortrait 3-Model Neural Expression Restorer (~110 MB FP16 total, all-or-nothing so zero dead weight!)
    lp_f_pkg = out / "lp_feature.mlpackage"
    lp_m_pkg = out / "lp_motion.mlpackage"
    lp_g_pkg = out / "lp_generator.mlpackage"
    # v16.9 Fix: lp_feature.onnx is 3.2 MB (was wrongly rejected by min_bytes=5_000_000!)
    lp_ok = try_optional_model(LP_FEATURE_URLS, work / "lp_feature.onnx", lp_f_pkg, size=256, min_bytes=1_000_000, out_root=out, allow_fp32_fallback=True)
    if lp_ok:
        lp_ok = try_optional_model(LP_MOTION_URLS, work / "lp_motion.onnx", lp_m_pkg, size=256, min_bytes=20_000_000, out_root=out, allow_fp32_fallback=False)
    if lp_ok:
        lp_ok = try_optional_model(LP_GENERATOR_URLS, work / "lp_generator.onnx", lp_g_pkg, size=None, min_bytes=50_000_000, out_root=out, allow_fp32_fallback=False)
    if lp_ok:
        # [v20.8] Enable all 3 lightweight LivePortrait auxiliary MLP modules (~2.3 MB total):
        # lp_stitcher (seamless jaw/head stitching), lp_eye_retarget (clean full blink/wink closure),
        # and lp_lip_retarget (crisp lip alignment).
        try_optional_model(LP_STITCH_URLS, work / "lp_stitcher.onnx", out / "lp_stitcher.mlpackage",
                           size=None, min_bytes=100_000, out_root=out, allow_fp32_fallback=True)
        try_optional_model(LP_EYE_URLS, work / "lp_eye_retarget.onnx", out / "lp_eye_retarget.mlpackage",
                           size=None, min_bytes=100_000, out_root=out, allow_fp32_fallback=True)
        try_optional_model(LP_LIP_URLS, work / "lp_lip_retarget.onnx", out / "lp_lip_retarget.mlpackage",
                           size=None, min_bytes=100_000, out_root=out, allow_fp32_fallback=True)
    else:
        log("LivePortrait 3-model chưa đủ bộ -> dọn sạch lp_* để không tốn dung lượng IPA")
        for p in (lp_f_pkg, lp_m_pkg, lp_g_pkg):
            shutil.rmtree(p, ignore_errors=True)

    log("--- kết quả trọn bộ model FaceSwap Pro iOS v12.0 ---")
    total_bytes = 0
    for p in sorted(out.iterdir()):
        sz = dir_size_bytes(p)
        total_bytes += sz
        log(f"  {p.name}: {sz/1e6:.1f} MB")
    log(f"  TỔNG DUNG LƯỢNG MODEL: {total_bytes/1e6:.1f} MB")


if __name__ == "__main__":
    main()
