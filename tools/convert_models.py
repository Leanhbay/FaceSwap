#!/usr/bin/env python3
"""
Chuyển đổi trọn bộ model chuẩn FaceFusion (github.com/facefusion/facefusion) sang Core ML FP16 cho iOS:
  1. w600k_r50.mlpackage     (ArcFace 112x112 -> vector 512-d)
  2. hyperswap_256.mlpackage (FaceFusion HyperSwap 1B 256x256 -> mặt + mặt nạ AI)
  3. xseg_1.mlpackage        (FaceFusion XSeg Neural Occluder 256x256 -> tách tay/kính/tóc/khẩu trang)
  4. bisenet_18.mlpackage    (FaceFusion BiSeNet ResNet-18 512x512 -> phân vùng 19 bộ phận khuôn mặt)
  5. gpen_256.mlpackage      (FaceFusion GPEN-BFR-256 -> tăng nét mắt, răng, da)
"""

import argparse
import shutil
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import onnx

BUFFALO_URL = "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip"

HYPERSWAP_URLS = [
    "https://huggingface.co/facefusion/models-3.3.0/resolve/main/hyperswap_1c_256.onnx",
    "https://huggingface.co/facefusion/models-3.3.0/resolve/main/hyperswap_1b_256.onnx",
    "https://huggingface.co/facefusion/models-3.3.0/resolve/main/hyperswap_1a_256.onnx",
]

XSEG_URLS = [
    "https://huggingface.co/facefusion/models-3.2.0/resolve/main/xseg_3.onnx",
    "https://huggingface.co/facefusion/models-3.1.0/resolve/main/xseg_1.onnx",
]

BISENET_URLS = [
    "https://huggingface.co/facefusion/models-3.0.0/resolve/main/bisenet_resnet_34.onnx",
    "https://huggingface.co/facefusion/models-3.1.0/resolve/main/bisenet_resnet_18.onnx",
]

GPEN256_URLS = [
    "https://huggingface.co/facefusion/models-3.0.0/resolve/main/gpen_bfr_256.onnx",
    "https://huggingface.co/hacksider/deep-live-cam/resolve/main/GPEN-BFR-256.onnx",
]

LP_FEATURE_URLS = [
    "https://huggingface.co/facefusion/models-3.0.0/resolve/main/live_portrait_feature_extractor.onnx",
]

LP_MOTION_URLS = [
    "https://huggingface.co/facefusion/models-3.0.0/resolve/main/live_portrait_motion_extractor.onnx",
]

LP_GENERATOR_URLS = [
    "https://huggingface.co/facefusion/models-3.0.0/resolve/main/live_portrait_generator.onnx",
]

SPAN_X4_URLS = [
    "https://huggingface.co/facefusion/models-3.0.0/resolve/main/span_kendata_x4.onnx",
]

REALESRGAN_X2_URLS = [
    "https://huggingface.co/facefusion/models-3.0.0/resolve/main/real_esrgan_x2_fp16.onnx",
    "https://huggingface.co/facefusion/models-3.0.0/resolve/main/real_esrgan_x2.onnx",
]

INSWAPPER_FALLBACK_URLS = [
    "https://huggingface.co/datasets/Gourieff/ReActor/resolve/main/models/inswapper_128.onnx",
    "https://huggingface.co/ezioruan/inswapper_128.onnx/resolve/main/inswapper_128.onnx",
]


def log(msg):
    print(f"[facefusion-ios] {msg}", flush=True)


def download(url, dest: Path, min_bytes=1024):
    if dest.exists() and dest.stat().st_size > min_bytes:
        log(f"đã có {dest.name} ({dest.stat().st_size/1e6:.1f} MB)")
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    log(f"tải {url}")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "FaceFusion-iOS/7.0"})
        with urllib.request.urlopen(req, timeout=180) as r, open(tmp, "wb") as f:
            total = int(r.headers.get("Content-Length", 0))
            done = 0
            while True:
                chunk = r.read(1024 * 1024)
                if not chunk:
                    break
                f.write(chunk)
                done += len(chunk)
                if total and done % (50 * 1024 * 1024) < 1024 * 1024:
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


def infer_input_specs(model_onnx, size_override=None):
    specs = []
    for inp in model_onnx.graph.input:
        dims = []
        for d in inp.type.tensor_type.shape.dim:
            dims.append(d.dim_value if d.dim_value > 0 else 1)
        if len(dims) == 4 and size_override:
            if dims[1] == 3 or dims[1] == 1:
                dims = [1, 3, size_override, size_override]
            else:
                dims = [1, size_override, size_override, 3]
        elif len(dims) == 2 and (dims[1] == 512 or dims[1] == 1):
            dims = [1, 512]
        specs.append({"name": inp.name, "shape": tuple(dims)})
    return specs


def convert_onnx_to_coreml(onnx_path: Path, out_pkg: Path, size_override=None, convert_to="mlprogram"):
    import torch
    from onnx2torch import convert as onnx2torch
    import coremltools as ct

    log(f"chuyển {onnx_path.name} ({onnx_path.stat().st_size/1e6:.1f} MB) -> {out_pkg.name} ({convert_to})")
    model_onnx = onnx.load(str(onnx_path))
    specs = infer_input_specs(model_onnx, size_override=size_override)
    log(f"  ONNX inputs: {specs}")

    torch_model = onnx2torch(model_onnx)
    torch_model.eval()

    dummies = tuple(torch.randn(*s["shape"]) for s in specs)
    with torch.no_grad():
        traced = torch.jit.trace(torch_model, dummies, strict=False)

    ct_inputs = [ct.TensorType(name=s["name"], shape=s["shape"]) for s in specs]
    kwargs = dict(
        inputs=ct_inputs,
        convert_to=convert_to,
        minimum_deployment_target=ct.target.iOS16,
    )
    if convert_to == "mlprogram":
        kwargs["compute_precision"] = ct.precision.FLOAT16

    mlmodel = ct.convert(traced, **kwargs)
    out_pkg.parent.mkdir(parents=True, exist_ok=True)
    if out_pkg.exists():
        shutil.rmtree(out_pkg)
    mlmodel.save(str(out_pkg))

    m = ct.models.MLModel(str(out_pkg))
    spec = m.get_spec()
    ins = {i.name: list(i.type.multiArrayType.shape) for i in spec.description.input}
    outs = {o.name: list(o.type.multiArrayType.shape) for o in spec.description.output}
    log(f"  OK {out_pkg.name}: inputs={ins} outputs={outs}")


def extract_emap(swapper_path: Path, out_bin: Path):
    model = onnx.load(str(swapper_path))
    used = {name for node in model.graph.node for name in node.input}
    external = None
    for init in model.graph.initializer:
        dims = list(init.dims)
        if len(dims) == 2 and dims[0] == 512 and dims[1] == 512 and init.name not in used:
            external = init
            break
    arr = onnx.numpy_helper.to_array(external).astype("<f4") if external is not None else np.eye(512, dtype="<f4")
    arr.tofile(str(out_bin))


def try_optional_model(urls, onnx_path: Path, out_pkg: Path, size: int, min_bytes: int):
    if out_pkg.exists():
        return
    for url in urls:
        if download(url, onnx_path, min_bytes):
            break
    if not onnx_path.exists():
        log(f"Bỏ qua {out_pkg.name} (không tải được)")
        return
    for fmt in ("mlprogram", "neuralnetwork"):
        try:
            convert_onnx_to_coreml(onnx_path, out_pkg, size_override=size, convert_to=fmt)
            return
        except Exception as e:
            log(f"  {out_pkg.name} ({fmt}) lỗi: {e}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="FaceSwap/Resources/Models")
    ap.add_argument("--work", default="tools/_work")
    ap.add_argument("--with-enhancer", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    work = Path(args.work)
    out.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)

    # 1. ArcFace w600k_r50
    arcface_onnx = work / "w600k_r50.onnx"
    if not arcface_onnx.exists():
        buffalo_zip = work / "buffalo_l.zip"
        if download(BUFFALO_URL, buffalo_zip, 50_000_000):
            with zipfile.ZipFile(buffalo_zip) as z:
                for name in z.namelist():
                    if name.endswith("w600k_r50.onnx"):
                        with z.open(name) as src, open(arcface_onnx, "wb") as dst:
                            shutil.copyfileobj(src, dst)
                        break
            buffalo_zip.unlink(missing_ok=True)
    if not arcface_onnx.exists():
        raise SystemExit("Không tải được w600k_r50.onnx")

    rec_pkg = out / "w600k_r50.mlpackage"
    if not rec_pkg.exists():
        convert_onnx_to_coreml(arcface_onnx, rec_pkg, size_override=112)

    # 2. HyperSwap 1B 256px (FaceFusion 3.3)
    hyper_pkg = out / "hyperswap_256.mlpackage"
    hyper_ok = hyper_pkg.exists()
    if not hyper_ok:
        hyper_onnx = work / "hyperswap_1b_256.onnx"
        for url in HYPERSWAP_URLS:
            if download(url, hyper_onnx, 300_000_000):
                break
        if hyper_onnx.exists():
            for fmt in ("mlprogram", "neuralnetwork"):
                try:
                    convert_onnx_to_coreml(hyper_onnx, hyper_pkg, size_override=256, convert_to=fmt)
                    hyper_ok = True
                    break
                except Exception as e:
                    log(f"HyperSwap ({fmt}) lỗi: {e}")

    if not hyper_ok:
        log("Dự phòng sang inswapper_128...")
        ins_onnx = work / "inswapper_128.onnx"
        for url in INSWAPPER_FALLBACK_URLS:
            if download(url, ins_onnx, 100_000_000):
                break
        if not ins_onnx.exists():
            raise SystemExit("Không tải được model hoán đổi nào")
        extract_emap(ins_onnx, out / "emap.bin")
        convert_onnx_to_coreml(ins_onnx, out / "inswapper.mlpackage", size_override=128)

    # 3. FaceFusion XSeg Neural Occluder (256x256)
    try_optional_model(XSEG_URLS, work / "xseg_1.onnx", out / "xseg_1.mlpackage", size=256, min_bytes=40_000_000)

    # 4. FaceFusion BiSeNet ResNet-18 Neural Face Parser (512x512, 19 facial regions)
    try_optional_model(BISENET_URLS, work / "bisenet_resnet_18.onnx", out / "bisenet_18.mlpackage", size=512, min_bytes=30_000_000)

    # 5. FaceFusion GPEN-BFR-256 Detail Enhancer
    if args.with_enhancer:
        try_optional_model(GPEN256_URLS, work / "GPEN-BFR-256.onnx", out / "gpen_256.mlpackage", size=256, min_bytes=50_000_000)

    # 6. FaceFusion Expression Restorer (LivePortrait 3-model suite)
    try_optional_model(LP_FEATURE_URLS, work / "live_portrait_feature_extractor.onnx", out / "lp_feature.mlpackage", size=256, min_bytes=1_000_000)
    try_optional_model(LP_MOTION_URLS, work / "live_portrait_motion_extractor.onnx", out / "lp_motion.mlpackage", size=256, min_bytes=50_000_000)
    try_optional_model(LP_GENERATOR_URLS, work / "live_portrait_generator.onnx", out / "lp_generator.mlpackage", size=None, min_bytes=100_000_000)

    # 7. FaceFusion Frame Enhancer (SPAN Kendata x4 - default 1.6MB, fallback Real-ESRGAN x2)
    try_optional_model(SPAN_X4_URLS, work / "span_kendata_x4.onnx", out / "span_x4.mlpackage", size=128, min_bytes=500_000)
    if not (out / "span_x4.mlpackage").exists():
        try_optional_model(REALESRGAN_X2_URLS, work / "real_esrgan_x2_fp16.onnx", out / "realesrgan_x2.mlpackage", size=256, min_bytes=20_000_000)

    log("--- kết quả model FaceFusion iOS ---")
    for p in sorted(out.iterdir()):
        size = p.stat().st_size if p.is_file() else sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
        log(f"  {p.name}: {size/1e6:.1f} MB")


if __name__ == "__main__":
    main()
