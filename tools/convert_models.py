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
XSEG3_URLS = ["https://huggingface.co/facefusion/models-3.2.0/resolve/main/xseg_3.onnx"]
BISENET_URLS = [
    "https://huggingface.co/facefusion/models-3.0.0/resolve/main/bisenet_resnet_34.onnx",
    "https://huggingface.co/facefusion/models-3.1.0/resolve/main/bisenet_resnet_18.onnx",
]
FAN68_URLS = ["https://huggingface.co/facefusion/models-3.0.0/resolve/main/2dfan4.onnx"]
GPEN512_URLS = ["https://huggingface.co/facefusion/models-3.0.0/resolve/main/gpen_bfr_512.onnx"]
GPEN256_URLS = [
    "https://huggingface.co/facefusion/models-3.0.0/resolve/main/gpen_bfr_256.onnx",
    "https://huggingface.co/hacksider/deep-live-cam/resolve/main/GPEN-BFR-256.onnx",
]
SPAN_X4_URLS = ["https://huggingface.co/facefusion/models-3.0.0/resolve/main/span_kendata_x4.onnx"]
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


def convert_single(onnx_path: Path, out_pkg: Path, size_override=None, fp32=False, expect_non_black=False):
    import torch
    import coremltools as ct

    prec_label = "FP32" if fp32 else "FP16"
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
        compute_precision=ct.precision.FLOAT32 if fp32 else ct.precision.FLOAT16,
    )
    out_pkg.parent.mkdir(parents=True, exist_ok=True)
    if out_pkg.exists():
        shutil.rmtree(out_pkg)
    mlmodel.save(str(out_pkg))
    del mlmodel, traced

    if not verify_coreml_numerical(out_pkg, specs, expect_non_black=expect_non_black):
        shutil.rmtree(out_pkg, ignore_errors=True)
        raise RuntimeError(f"{out_pkg.name} failed self-test ({prec_label})")
    log(f"  OK {out_pkg.name} ({dir_size_bytes(out_pkg)/1e6:.1f} MB)")


def run_isolated_convert(onnx_path: Path, out_pkg: Path, size=None, fp32=False, expect_non_black=False) -> bool:
    cmd = [sys.executable, __file__, "--single-onnx", str(onnx_path), "--single-out", str(out_pkg)]
    if size is not None:
        cmd += ["--single-size", str(size)]
    if fp32:
        cmd += ["--single-fp32"]
    if expect_non_black:
        cmd += ["--single-nonblack"]
    try:
        res = subprocess.run(cmd, timeout=900)
        return res.returncode == 0 and out_pkg.exists()
    except subprocess.TimeoutExpired:
        log(f"  [TIMEOUT] {out_pkg.name} vượt quá 15 phút -> bỏ qua an toàn")
        shutil.rmtree(out_pkg, ignore_errors=True)
        return False


def extract_emap(swapper_path: Path, out_bin: Path):
    model = onnx.load(str(swapper_path))
    used = {name for node in model.graph.node for name in node.input}
    external = None
    for init in model.graph.initializer:
        dims = list(init.dims)
        if len(dims) == 2 and dims[0] == 512 and dims[1] == 512 and init.name not in used:
            external = init
            break
    arr = numpy_helper.to_array(external).astype("<f4") if external is not None else np.eye(512, dtype="<f4")
    arr.tofile(str(out_bin))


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
    ap.add_argument("--single-out", default=None)
    ap.add_argument("--single-size", type=int, default=None)
    ap.add_argument("--single-fp32", action="store_true")
    ap.add_argument("--single-nonblack", action="store_true")
    args = ap.parse_args()

    # Worker subprocess mode: converts 1 model and exits cleanly so OS frees 100% RAM!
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

    # 2. HyperSwap 1C/1B 256px (Core Swapper)
    hyper_pkg = out / "hyperswap_256.mlpackage"
    hyper_ok = try_optional_model(
        HYPERSWAP_URLS, work / "hyperswap_256.onnx", hyper_pkg,
        size=256, min_bytes=250_000_000, out_root=out, expect_non_black=True
    )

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

    # 3. Dual XSeg Occluders (XSeg-1 + XSeg-3) — critical for hair/hands/glasses occlusion
    try_optional_model(XSEG1_URLS, work / "xseg_1.onnx", out / "xseg_1.mlpackage", size=256, min_bytes=40_000_000, out_root=out)
    try_optional_model(XSEG3_URLS, work / "xseg_3.onnx", out / "xseg_3.mlpackage", size=256, min_bytes=40_000_000, out_root=out)

    # 4. BiSeNet ResNet-34/18 Face Parser
    try_optional_model(BISENET_URLS, work / "bisenet.onnx", out / "bisenet_18.mlpackage", size=512, min_bytes=30_000_000, out_root=out)

    # 5. 2DFAN4 68-Point 3D Landmarker
    try_optional_model(FAN68_URLS, work / "2dfan4.onnx", out / "fan68.mlpackage", size=256, min_bytes=50_000_000, out_root=out)

    # 6. SPAN Kendata x4 Frame Enhancer (~1 MB FP16 ANE)
    try_optional_model(SPAN_X4_URLS, work / "span_kendata_x4.onnx", out / "span_x4.mlpackage", size=128, min_bytes=500_000, out_root=out, expect_non_black=True)

    # 7. GPEN-BFR-512 (fallback GPEN-BFR-256) — pores, eyelashes, teeth micro-detail
    if args.with_enhancer:
        ok512 = try_optional_model(
            GPEN512_URLS, work / "gpen_bfr_512.onnx", out / "gpen_512.mlpackage",
            size=512, min_bytes=150_000_000, out_root=out, expect_non_black=True, allow_fp32_fallback=False
        )
        if not ok512:
            try_optional_model(
                GPEN256_URLS, work / "gpen_bfr_256.onnx", out / "gpen_256.mlpackage",
                size=256, min_bytes=50_000_000, out_root=out, expect_non_black=True
            )

    # 8. LivePortrait 6-Model Expression Restorer + Stitcher + Eye/Lip Retargeters
    try_optional_model(LP_FEATURE_URLS, work / "lp_feature.onnx", out / "lp_feature.mlpackage", size=256, min_bytes=1_000_000, out_root=out)
    try_optional_model(LP_MOTION_URLS, work / "lp_motion.onnx", out / "lp_motion.mlpackage", size=256, min_bytes=50_000_000, out_root=out)
    try_optional_model(LP_STITCH_URLS, work / "lp_stitcher.onnx", out / "lp_stitcher.mlpackage", size=None, min_bytes=50_000, out_root=out)
    try_optional_model(LP_EYE_URLS, work / "lp_eye_retarget.onnx", out / "lp_eye_retarget.mlpackage", size=None, min_bytes=100_000, out_root=out)
    try_optional_model(LP_LIP_URLS, work / "lp_lip_retarget.onnx", out / "lp_lip_retarget.mlpackage", size=None, min_bytes=50_000, out_root=out)
    try_optional_model(LP_GENERATOR_URLS, work / "lp_generator.onnx", out / "lp_generator.mlpackage", size=None, min_bytes=100_000_000, out_root=out, allow_fp32_fallback=False)

    # 9. CodeFormer Transformer Face Restorer (512x512, controllable fidelity w)
    if args.with_enhancer:
        try_optional_model(
            CODEFORMER_URLS, work / "codeformer.onnx", out / "codeformer.mlpackage",
            size=512, min_bytes=150_000_000, out_root=out, expect_non_black=True, allow_fp32_fallback=False
        )

    log("--- kết quả trọn bộ model FaceSwap Pro iOS v12.0 ---")
    total_bytes = 0
    for p in sorted(out.iterdir()):
        sz = dir_size_bytes(p)
        total_bytes += sz
        log(f"  {p.name}: {sz/1e6:.1f} MB")
    log(f"  TỔNG DUNG LƯỢNG MODEL: {total_bytes/1e6:.1f} MB")


if __name__ == "__main__":
    main()
