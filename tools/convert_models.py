#!/usr/bin/env python3
"""
Chuyển đổi bộ model chuẩn của LiveFaceCam (huzaifa525/LiveFaceCam) sang Core ML (.mlpackage FP16) cho iOS:
  - w600k_r50.mlpackage     (ArcFace 112x112 -> vector 512-d)
  - hyperswap_256.mlpackage (FaceFusion HyperSwap 1B 256x256 -> mặt 256x256 + mặt nạ vật cản AI 256x256)
  - gpen_256.mlpackage      (GPEN-BFR-256 -> tăng nét mắt, răng, da ở 256x256)
  - Dự phòng tự động inswapper.mlpackage + emap.bin nếu môi trường không convert được HyperSwap.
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
    "https://huggingface.co/facefusion/models-3.3.0/resolve/main/hyperswap_1b_256.onnx",
    "https://huggingface.co/facefusion/models-3.3.0/resolve/main/hyperswap_1a_256.onnx",
]

GPEN256_URLS = [
    "https://huggingface.co/hacksider/deep-live-cam/resolve/main/GPEN-BFR-256.onnx",
    "https://github.com/harisreedhar/Face-Upscalers-ONNX/releases/download/GPEN-BFR/GPEN-BFR-256.onnx",
]

INSWAPPER_FALLBACK_URLS = [
    "https://huggingface.co/datasets/Gourieff/ReActor/resolve/main/models/inswapper_128.onnx",
    "https://huggingface.co/ezioruan/inswapper_128.onnx/resolve/main/inswapper_128.onnx",
]


def log(msg):
    print(f"[livefacecam-ios] {msg}", flush=True)


def download(url, dest: Path, min_bytes=1024):
    if dest.exists() and dest.stat().st_size > min_bytes:
        log(f"đã có {dest.name} ({dest.stat().st_size/1e6:.1f} MB)")
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    log(f"tải {url}")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "LiveFaceCam-iOS/6.0"})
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

    # 1. ArcFace w600k_r50 (112x112 -> 512-d embedding)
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

    # 2. LiveFaceCam Primary Swapper: HyperSwap 1B 256px (native 256x256 + AI occlusion mask!)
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
                    log(f"HyperSwap convert ({fmt}) lỗi: {e}")

    # Fallback to classic inswapper_128 ONLY if HyperSwap conversion failed
    if not hyper_ok:
        log("Chuyển sang dự phòng inswapper_128...")
        ins_onnx = work / "inswapper_128.onnx"
        for url in INSWAPPER_FALLBACK_URLS:
            if download(url, ins_onnx, 100_000_000):
                break
        if not ins_onnx.exists():
            raise SystemExit("Không tải được cả HyperSwap lẫn InSwapper")
        extract_emap(ins_onnx, out / "emap.bin")
        convert_onnx_to_coreml(ins_onnx, out / "inswapper.mlpackage", size_override=128)

    # 3. LiveFaceCam Detail Booster: GPEN-BFR-256 (crisp eyes, teeth, skin at 256x256)
    if args.with_enhancer:
        gpen_pkg = out / "gpen_256.mlpackage"
        if not gpen_pkg.exists():
            gpen_onnx = work / "GPEN-BFR-256.onnx"
            for url in GPEN256_URLS:
                if download(url, gpen_onnx, 50_000_000):
                    break
            if gpen_onnx.exists():
                for fmt in ("mlprogram", "neuralnetwork"):
                    try:
                        convert_onnx_to_coreml(gpen_onnx, gpen_pkg, size_override=256, convert_to=fmt)
                        break
                    except Exception as e:
                        log(f"GPEN-256 convert ({fmt}) bỏ qua: {e}")

    log("--- kết quả model LiveFaceCam iOS ---")
    for p in sorted(out.iterdir()):
        size = p.stat().st_size if p.is_file() else sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
        log(f"  {p.name}: {size/1e6:.1f} MB")


if __name__ == "__main__":
    main()
