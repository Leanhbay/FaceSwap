#!/usr/bin/env python3
"""
Tải model insightface rồi chuyển sang Core ML cho app iOS.

Kết quả trong thư mục --out:
    inswapper.mlpackage   (đổi mặt, 128x128)
    w600k_r50.mlpackage   (ArcFace, lấy vector 512 chiều của mặt nguồn)
    emap.bin              (ma trận 512x512 tách từ chính file inswapper)

Chạy trên macOS (GitHub Actions runner macos-*) hoặc máy Mac có Xcode.
KHÔNG chạy được trên Linux vì coremltools cần macOS để build mlpackage đầy đủ.

    python3 tools/convert_models.py --out FaceSwap/Resources/Models
"""

import argparse
import os
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import onnx

BUFFALO_URL = "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip"

# Thử lần lượt, cái nào sống thì dùng.
GFPGAN_URLS = [
    "https://huggingface.co/datasets/Gourieff/ReActor/resolve/main/models/facerestore_models/GFPGANv1.4.onnx",
    "https://huggingface.co/facefusion/models-3.0.0/resolve/main/gfpgan_1.4.onnx",
]

INSWAPPER_URLS = [
    "https://huggingface.co/datasets/Gourieff/ReActor/resolve/main/models/inswapper_128.onnx",
    "https://huggingface.co/ezioruan/inswapper_128.onnx/resolve/main/inswapper_128.onnx",
    "https://huggingface.co/netrunner-exe/Insight-Swap-models/resolve/main/inswapper_128.onnx",
    "https://huggingface.co/ashleykleynhans/models/resolve/main/inswapper_128.onnx",
]


def log(msg):
    print(f"[models] {msg}", flush=True)


def download(url, dest: Path, min_bytes=1024):
    if dest.exists() and dest.stat().st_size > min_bytes:
        log(f"đã có {dest.name} ({dest.stat().st_size/1e6:.0f} MB), bỏ qua tải")
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    log(f"tải {url}")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "faceswap-builder/1.0"})
        with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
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
        log(f"  lỗi: {e}")
        tmp.unlink(missing_ok=True)
        return False

    if tmp.stat().st_size < min_bytes:
        log("  file quá nhỏ, bỏ")
        tmp.unlink(missing_ok=True)
        return False
    tmp.rename(dest)
    log(f"  xong {dest.stat().st_size/1e6:.0f} MB")
    return True


def fetch_models(work: Path):
    buffalo_zip = work / "buffalo_l.zip"
    arcface = work / "w600k_r50.onnx"
    if not arcface.exists():
        if download(BUFFALO_URL, buffalo_zip, 50_000_000):
            log("giải nén buffalo_l.zip")
            with zipfile.ZipFile(buffalo_zip) as z:
                for name in z.namelist():
                    if name.endswith("w600k_r50.onnx"):
                        with z.open(name) as src, open(arcface, "wb") as dst:
                            shutil.copyfileobj(src, dst)
                        break
            buffalo_zip.unlink(missing_ok=True)
    if not arcface.exists():
        raise SystemExit("Không lấy được w600k_r50.onnx")

    swapper = work / "inswapper_128.onnx"
    if not swapper.exists():
        for url in INSWAPPER_URLS:
            if download(url, swapper, 100_000_000):
                break
    if not swapper.exists():
        raise SystemExit("Không lấy được inswapper_128.onnx (thử lại sau, hoặc tải tay đặt vào tools/_work/)")

    return arcface, swapper


def extract_emap(swapper_path: Path, out_bin: Path):
    """
    insightface dùng một ma trận 512x512 (emap) để biến embedding -> latent.

    Có 3 trường hợp:
      1. onnx chứa initializer 512x512 KHÔNG được node nào dùng  -> đúng bản chuẩn,
         phải nhân emap ở phía app (đây là trường hợp phổ biến).
      2. initializer 512x512 CÓ được node dùng                  -> emap đã nằm trong graph,
         app chỉ cần normalize embedding  -> ghi ma trận đơn vị.
      3. không có gì                                             -> như (2).
    """
    model = onnx.load(str(swapper_path))
    used = set()
    for node in model.graph.node:
        for name in node.input:
            used.add(name)

    external = None
    baked = False
    for init in model.graph.initializer:
        dims = list(init.dims)
        if len(dims) == 2 and dims[0] == 512 and dims[1] == 512:
            if init.name in used:
                baked = True
            elif external is None:
                external = init

    out_bin.parent.mkdir(parents=True, exist_ok=True)
    if external is not None:
        arr = onnx.numpy_helper.to_array(external).astype("<f4")
        arr.tofile(str(out_bin))
        log(f"emap -> {out_bin.name} (nhân ngoài, shape {arr.shape})")
    else:
        arr = np.eye(512, dtype="<f4")
        arr.tofile(str(out_bin))
        log("emap nằm sẵn trong graph" if baked else "không thấy emap")
        log(f"emap -> {out_bin.name} (ma trận đơn vị)")


def convert(onnx_path: Path, out_pkg: Path, input_specs, convert_to="mlprogram"):
    import torch
    from onnx2torch import convert as onnx2torch
    import coremltools as ct

    log(f"đọc {onnx_path.name} ({onnx_path.stat().st_size/1e6:.0f} MB)")
    model_onnx = onnx.load(str(onnx_path))
    torch_model = onnx2torch(model_onnx)
    torch_model.eval()

    dummies = tuple(torch.randn(*spec["shape"]) for spec in input_specs)
    log("trace torch…")
    with torch.no_grad():
        traced = torch.jit.trace(torch_model, dummies, strict=False)

    inputs = [ct.TensorType(name=spec["name"], shape=spec["shape"]) for spec in input_specs]
    kwargs = dict(
        inputs=inputs,
        convert_to=convert_to,
        minimum_deployment_target=ct.target.iOS16,
    )
    if convert_to == "mlprogram":
        kwargs["compute_precision"] = ct.precision.FLOAT16

    log(f"convert -> {convert_to}…")
    mlmodel = ct.convert(traced, **kwargs)

    out_pkg.parent.mkdir(parents=True, exist_ok=True)
    if out_pkg.exists():
        shutil.rmtree(out_pkg)
    mlmodel.save(str(out_pkg))
    log(f"  đã ghi {out_pkg.name}")


def verify(pkg: Path, input_specs):
    import coremltools as ct
    m = ct.models.MLModel(str(pkg))
    spec = m.get_spec()
    ins = {i.name: i.type.multiArrayType.shape for i in spec.description.input}
    log(f"verify {pkg.name}: inputs={ins}")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="FaceSwap/Resources/Models")
    ap.add_argument("--work", default="tools/_work")
    ap.add_argument("--skip-swapper", action="store_true")
    ap.add_argument("--with-enhancer", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    work = Path(args.work)
    out.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)

    arcface_onnx, swapper_onnx = fetch_models(work)

    emap_bin = out / "emap.bin"
    if not emap_bin.exists():
        extract_emap(swapper_onnx, emap_bin)

    rec_pkg = out / "w600k_r50.mlpackage"
    if not rec_pkg.exists():
        convert(
            arcface_onnx,
            rec_pkg,
            [{"name": "input", "shape": (1, 3, 112, 112)}],
        )
    verify(rec_pkg, None)

    if not args.skip_swapper:
        swp_pkg = out / "inswapper.mlpackage"
        if not swp_pkg.exists():
            try:
                convert(
                    swapper_onnx,
                    swp_pkg,
                    [
                        {"name": "target", "shape": (1, 3, 128, 128)},
                        {"name": "source", "shape": (1, 512)},
                    ],
                )
            except Exception as e:
                log(f"mlprogram thất bại ({e}); thử neuralnetwork (fp32, file to hơn)")
                convert(
                    swapper_onnx,
                    swp_pkg,
                    [
                        {"name": "target", "shape": (1, 3, 128, 128)},
                        {"name": "source", "shape": (1, 512)},
                    ],
                    convert_to="neuralnetwork",
                )
        verify(swp_pkg, None)

    if args.with_enhancer:
        gfp_onnx = work / "gfpgan_1.4.onnx"
        gfp_pkg = out / "gfpgan.mlpackage"
        if not gfp_pkg.exists():
            for url in GFPGAN_URLS:
                if download(url, gfp_onnx, 50_000_000):
                    break
            if gfp_onnx.exists():
                try:
                    convert(gfp_onnx, gfp_pkg, [{"name": "input", "shape": (1, 3, 512, 512)}])
                    verify(gfp_pkg, None)
                except Exception as e:
                    log(f"Bỏ qua GFPGAN Enhancer (không ảnh hưởng build chính): {e}")
            else:
                log("Không tải được GFPGANv1.4.onnx — tiếp tục build với Metal CAS Sharpen")

    log("--- kết quả ---")
    for p in sorted(out.iterdir()):
        size = p.stat().st_size if p.is_file() else sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
        log(f"{p.name}: {size/1e6:.1f} MB")


if __name__ == "__main__":
    main()
