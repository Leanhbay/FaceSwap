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
import tempfile
import numpy as np
import onnx
from onnx import helper, numpy_helper, shape_inference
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


def upsample_nearest3d_coreml(x: torch.Tensor, Do: int, Ho: int, Wo: int) -> torch.Tensor:
    """
    Core ML-native 5D nearest-neighbor 3D upsample staying strictly <= 4D intermediates
    (avoids unsupported aten::upsample_nearest3d in coremltools).
    """
    N, C, D, H, W = x.shape
    t = x

    if Wo != W:
        if Wo % W == 0:
            sw = Wo // W
            t = t.reshape(N * C * D * H, W, 1).expand(N * C * D * H, W, sw).reshape(N, C, D, H, Wo)
        else:
            idx_w = torch.floor(torch.arange(Wo, device=x.device, dtype=torch.float32) * (float(W) / float(Wo))).clamp(0, W - 1).to(torch.int64)
            t = torch.index_select(t, 4, idx_w)

    if Ho != H:
        if Ho % H == 0:
            sh = Ho // H
            t = t.reshape(N * C * D, H, 1, Wo).expand(N * C * D, H, sh, Wo).reshape(N, C, D, Ho, Wo)
        else:
            idx_h = torch.floor(torch.arange(Ho, device=x.device, dtype=torch.float32) * (float(H) / float(Ho))).clamp(0, H - 1).to(torch.int64)
            t = torch.index_select(t, 3, idx_h)

    if Do != D:
        if Do % D == 0:
            sd = Do // D
            t = t.reshape(N * C, D, 1, Ho * Wo).expand(N * C, D, sd, Ho * Wo).reshape(N, C, Do, Ho, Wo)
        else:
            idx_d = torch.floor(torch.arange(Do, device=x.device, dtype=torch.float32) * (float(D) / float(Do))).clamp(0, D - 1).to(torch.int64)
            t = torch.index_select(t, 2, idx_d)

    return t


def patch_5d_interpolate():
    """Replace 5D F.interpolate (upsample_nearest3d / trilinear) with Core ML-native ops before tracing."""
    orig_interpolate = F.interpolate

    def wrapped_interpolate(
        input,
        size=None,
        scale_factor=None,
        mode="nearest",
        align_corners=None,
        recompute_scale_factor=None,
        antialias=False,
    ):
        if input.ndim == 5:
            _, _, D, H, W = input.shape
            if size is not None:
                if isinstance(size, int):
                    Do, Ho, Wo = size, size, size
                else:
                    Do, Ho, Wo = int(size[0]), int(size[1]), int(size[2])
            elif scale_factor is not None:
                if isinstance(scale_factor, (int, float)):
                    sf = (float(scale_factor), float(scale_factor), float(scale_factor))
                else:
                    sf = (float(scale_factor[0]), float(scale_factor[1]), float(scale_factor[2]))
                Do = int(D * sf[0])
                Ho = int(H * sf[1])
                Wo = int(W * sf[2])
            else:
                Do, Ho, Wo = D, H, W

            if mode in ("nearest", "nearest-exact"):
                return upsample_nearest3d_coreml(input, Do, Ho, Wo)
            if mode == "trilinear":
                ac = bool(align_corners) if align_corners is not None else False
                if ac:
                    zs = torch.linspace(-1.0, 1.0, Do, device=input.device, dtype=input.dtype)
                    ys = torch.linspace(-1.0, 1.0, Ho, device=input.device, dtype=input.dtype)
                    xs = torch.linspace(-1.0, 1.0, Wo, device=input.device, dtype=input.dtype)
                else:
                    zs = (torch.arange(Do, device=input.device, dtype=input.dtype) + 0.5) * (2.0 / Do) - 1.0
                    ys = (torch.arange(Ho, device=input.device, dtype=input.dtype) + 0.5) * (2.0 / Ho) - 1.0
                    xs = (torch.arange(Wo, device=input.device, dtype=input.dtype) + 0.5) * (2.0 / Wo) - 1.0
                gz = zs.view(1, Do, 1, 1).expand(input.shape[0], Do, Ho, Wo)
                gy = ys.view(1, 1, Ho, 1).expand(input.shape[0], Do, Ho, Wo)
                gx = xs.view(1, 1, 1, Wo).expand(input.shape[0], Do, Ho, Wo)
                grid = torch.stack([gx, gy, gz], dim=-1)
                return trilinear_grid_sample_coreml(input, grid, align_corners=ac, padding_mode="border")

        return orig_interpolate(
            input,
            size=size,
            scale_factor=scale_factor,
            mode=mode,
            align_corners=align_corners,
            recompute_scale_factor=recompute_scale_factor,
            antialias=antialias,
        )

    F.interpolate = wrapped_interpolate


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


def squeeze_high_rank_onnx(onnx_path: str, sample_inputs) -> str:
    """
    Core ML strictly requires tensor rank <= 5.
    LivePortrait's warping_spade.onnx creates temporary rank-6 [1, 22, ...] and rank-7
    [1, 22, 1, 4, 16, 64, 64] tensors inside dense_motion_network.
    This pass fixes static input shapes, folds shapes via onnxsim, and iteratively drops
    one singleton (size=1) axis per connected high-rank component until EVERY tensor has rank <= 5.
    """
    model = onnx.load(onnx_path)
    g = model.graph

    # 1) Fix static batch=1 input shapes
    input_shape_dict = {}
    for inp, sample in zip(g.input, sample_inputs):
        dims = inp.type.tensor_type.shape.dim
        del dims[:]
        sh = [int(d) for d in sample.shape]
        input_shape_dict[inp.name] = sh
        for d in sh:
            dim = dims.add()
            dim.dim_value = d

    # Fold Shape->Gather->Concat chains into static constants via onnxsim
    try:
        import onnxsim
        model, check = onnxsim.simplify(model, overwrite_input_shapes=input_shape_dict)
        print(f"    [Rank>5->5] onnxsim simplified (ok={check})", flush=True)
    except Exception as e:
        print(f"    [Rank>5->5] onnxsim skipped ({e}), using pure onnx shape_inference", flush=True)

    model = shape_inference.infer_shapes(model)

    def extract_shapes_and_ranks(graph):
        smap = {}
        rmap = {}
        for vi in list(graph.input) + list(graph.value_info) + list(graph.output):
            if vi.type.HasField("tensor_type") and vi.type.tensor_type.HasField("shape"):
                dims = vi.type.tensor_type.shape.dim
                rmap[vi.name] = len(dims)
                vals = []
                ok = True
                for d in dims:
                    if d.HasField("dim_value") and d.dim_value > 0:
                        vals.append(int(d.dim_value))
                    else:
                        ok = False
                        break
                if ok:
                    smap[vi.name] = tuple(vals)
        for init in graph.initializer:
            smap[init.name] = tuple(int(x) for x in init.dims)
            rmap[init.name] = len(init.dims)
        return smap, rmap

    def get_attr(node, name, default=None):
        for a in node.attribute:
            if a.name == name:
                if a.type == onnx.AttributeProto.INT:
                    return int(a.i)
                if a.type == onnx.AttributeProto.INTS:
                    return [int(x) for x in a.ints]
        return default

    def set_int_attr(node, name, val):
        for a in node.attribute:
            if a.name == name:
                a.i = int(val)
                return
        node.attribute.append(helper.make_attribute(name, int(val)))

    def set_ints_attr(node, name, vals):
        for a in node.attribute:
            if a.name == name:
                del a.ints[:]
                a.ints.extend([int(x) for x in vals])
                return
        node.attribute.append(helper.make_attribute(name, [int(x) for x in vals]))

    opset_ver = max((imp.version for imp in model.opset_import if imp.domain in ("", "ai.onnx")), default=16)
    counter = [0]
    modified = False

    for iteration in range(1, 6):
        g = model.graph
        shapes, ranks = extract_shapes_and_ranks(g)
        high_rank = {name for name, r in ranks.items() if r > 5}
        if not high_rank:
            break

        modified = True

        # Group connected high-rank tensors via union-find so each component drops a consistent singleton axis
        parent = {t: t for t in high_rank}

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a, b):
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[ra] = rb

        for node in g.node:
            out0 = node.output[0] if node.output else ""
            if out0 in high_rank:
                for inp in node.input:
                    if inp in high_rank:
                        union(inp, out0)

        comps = {}
        for t in high_rank:
            comps.setdefault(find(t), []).append(t)

        # Pick the first valid singleton axis (size == 1 across all tensors in the component)
        drop_ax = {}
        for root, members in comps.items():
            known_shapes = [shapes[t] for t in members if t in shapes]
            chosen = 0
            if known_shapes:
                min_len = min(len(sh) for sh in known_shapes)
                # Check Transpose perms inside this component so perm[ax] == ax holds
                member_set = set(members)
                perms = []
                for node in g.node:
                    if node.op_type == "Transpose" and node.output and node.output[0] in member_set:
                        p = get_attr(node, "perm")
                        if p is not None:
                            perms.append(p)
                for ax in range(min_len):
                    if all(sh[ax] == 1 for sh in known_shapes) and all(ax < len(p) and p[ax] == ax for p in perms):
                        chosen = ax
                        break
            for t in members:
                drop_ax[t] = chosen

        print(
            f"    [Rank>5->5] Pass {iteration}: squeezing {len(high_rank)} tensors (max_rank={max(ranks[t] for t in high_rank)}) in {os.path.basename(onnx_path)}",
            flush=True,
        )

        const_vals = {}
        for init in g.initializer:
            const_vals[init.name] = numpy_helper.to_array(init)
        for n in g.node:
            if n.op_type == "Constant":
                for a in n.attribute:
                    if a.name == "value":
                        const_vals[n.output[0]] = numpy_helper.to_array(a.t)

        # Squeeze any high-rank initializers directly
        for init in list(g.initializer):
            if init.name in high_rank:
                d = drop_ax[init.name]
                arr = np.squeeze(numpy_helper.to_array(init), axis=d)
                new_init = numpy_helper.from_array(arr, name=init.name)
                g.initializer.remove(init)
                g.initializer.append(new_init)

        def add_int64_init(vals, prefix):
            counter[0] += 1
            name = f"__r5_{prefix}_{counter[0]}"
            arr = np.array(vals, dtype=np.int64)
            g.initializer.append(numpy_helper.from_array(arr, name=name))
            return name

        def slice_shape_vec_drop(shape_tensor_name, d, rank, prefix):
            """Returns a 1D tensor dropping element d from a rank-element shape/repeats vector."""
            if shape_tensor_name in const_vals:
                v = [int(x) for x in np.atleast_1d(const_vals[shape_tensor_name])]
                if len(v) > d:
                    return add_int64_init(v[:d] + v[d + 1:], prefix), []
            counter[0] += 1
            if d == 0:
                out_s = f"__r5_{prefix}_s_{counter[0]}"
                starts = add_int64_init([1], f"{prefix}_st")
                ends = add_int64_init([rank], f"{prefix}_en")
                sl_node = helper.make_node("Slice", [shape_tensor_name, starts, ends], [out_s])
                return out_s, [sl_node]
            out_l = f"__r5_{prefix}_sl_{counter[0]}"
            out_r = f"__r5_{prefix}_sr_{counter[0]}"
            out_c = f"__r5_{prefix}_sc_{counter[0]}"
            s1 = add_int64_init([0], f"{prefix}_st1")
            e1 = add_int64_init([d], f"{prefix}_en1")
            s2 = add_int64_init([d + 1], f"{prefix}_st2")
            e2 = add_int64_init([rank], f"{prefix}_en2")
            n1 = helper.make_node("Slice", [shape_tensor_name, s1, e1], [out_l])
            n2 = helper.make_node("Slice", [shape_tensor_name, s2, e2], [out_r])
            nc = helper.make_node("Concat", [out_l, out_r], [out_c], axis=0)
            return out_c, [n1, n2, nc]

        new_nodes = []
        for node in g.node:
            op = node.op_type
            out0 = node.output[0] if node.output else ""
            out_is_hr = out0 in high_rank
            in_is_hr = [x in high_rank for x in node.input]
            any_in_hr = any(in_is_hr)

            if not out_is_hr and not any_in_hr:
                new_nodes.append(node)
                continue

            # --- Entering or staying in rank > 5 ---
            if out_is_hr:
                d = drop_ax[out0]
                r_out = ranks[out0]
                target_red = (list(shapes[out0][:d]) + list(shapes[out0][d + 1:])) if out0 in shapes else None

                if op == "Constant":
                    arr = np.squeeze(const_vals[out0], axis=d)
                    new_nodes.append(helper.make_node("Constant", [], [out0], value=numpy_helper.from_array(arr)))
                    continue

                if op in ("Reshape", "Expand"):
                    if target_red is not None:
                        sh_name = add_int64_init(target_red, op.lower())
                        new_nodes.append(helper.make_node(op, [node.input[0], sh_name], [out0], name=node.name))
                    else:
                        sh_name, extra = slice_shape_vec_drop(node.input[1], d, r_out, op.lower())
                        new_nodes.extend(extra)
                        new_nodes.append(helper.make_node(op, [node.input[0], sh_name], [out0], name=node.name))
                    continue

                if op == "Unsqueeze":
                    if target_red is not None:
                        sh_name = add_int64_init(target_red, "unsq_reshape")
                        new_nodes.append(helper.make_node("Reshape", [node.input[0], sh_name], [out0], name=node.name))
                    else:
                        axes = get_attr(node, "axes")
                        if axes is None and len(node.input) >= 2 and node.input[1] in const_vals:
                            axes = [int(x) for x in np.atleast_1d(const_vals[node.input[1]])]
                        norm_axes = sorted([a + r_out if a < 0 else a for a in (axes or [0])])
                        if in_is_hr[0]:
                            # Input already dropped axis d; shift unsqueeze axes > d
                            shifted = [a - 1 if a > d else a for a in norm_axes]
                            if opset_ver >= 13:
                                ax_new = add_int64_init(shifted, "unsq_hr")
                                new_nodes.append(helper.make_node("Unsqueeze", [node.input[0], ax_new], [out0], name=node.name))
                            else:
                                new_nodes.append(helper.make_node("Unsqueeze", [node.input[0]], [out0], axes=shifted, name=node.name))
                        elif d in norm_axes:
                            rem = [a - 1 if a > d else a for a in norm_axes if a != d]
                            if not rem:
                                new_nodes.append(helper.make_node("Identity", [node.input[0]], [out0], name=node.name))
                            elif opset_ver >= 13:
                                ax_new = add_int64_init(rem, "unsq_rem")
                                new_nodes.append(helper.make_node("Unsqueeze", [node.input[0], ax_new], [out0], name=node.name))
                            else:
                                new_nodes.append(helper.make_node("Unsqueeze", [node.input[0]], [out0], axes=rem, name=node.name))
                        else:
                            d_in = d - sum(1 for a in norm_axes if a < d)
                            shifted = [a - 1 if a > d else a for a in norm_axes]
                            counter[0] += 1
                            tmp_sq = f"__r5_sq_{counter[0]}"
                            if opset_ver >= 13:
                                ax_sq = add_int64_init([d_in], "sq_in")
                                new_nodes.append(helper.make_node("Squeeze", [node.input[0], ax_sq], [tmp_sq]))
                                ax_new = add_int64_init(shifted, "unsq_new")
                                new_nodes.append(helper.make_node("Unsqueeze", [tmp_sq, ax_new], [out0], name=node.name))
                            else:
                                new_nodes.append(helper.make_node("Squeeze", [node.input[0]], [tmp_sq], axes=[d_in]))
                                new_nodes.append(helper.make_node("Unsqueeze", [tmp_sq], [out0], axes=shifted, name=node.name))
                    continue

                if op == "Tile":
                    r_name, extra = slice_shape_vec_drop(node.input[1], d, r_out, "tile_rep")
                    new_nodes.extend(extra)
                    new_nodes.append(helper.make_node("Tile", [node.input[0], r_name], [out0], name=node.name))
                    continue

                if op == "Concat":
                    axis = get_attr(node, "axis", 0)
                    norm = axis + r_out if axis < 0 else axis
                    new_ax = norm - 1 if norm > d else norm
                    set_int_attr(node, "axis", new_ax)
                    new_nodes.append(node)
                    continue

                if op == "Transpose":
                    perm = get_attr(node, "perm")
                    if perm is not None and len(perm) == r_out and perm[d] == d:
                        new_perm = [p - 1 if p > d else p for i, p in enumerate(perm) if i != d]
                        set_ints_attr(node, "perm", new_perm)
                    new_nodes.append(node)
                    continue

                if op == "Softmax":
                    axis = get_attr(node, "axis", -1)
                    norm = axis + r_out if axis < 0 else axis
                    new_ax = norm - 1 if norm > d else norm
                    set_int_attr(node, "axis", new_ax)
                    new_nodes.append(node)
                    continue

                if op == "Slice":
                    if len(node.input) >= 4 and node.input[3] in const_vals:
                        raw_axes = [int(a) for a in np.atleast_1d(const_vals[node.input[3]])]
                        axes = []
                        for a in raw_axes:
                            norm = a + r_out if a < 0 else a
                            axes.append(norm - 1 if norm > d else norm)
                        node.input[3] = add_int64_init(axes, "slice_axes")
                    new_nodes.append(node)
                    continue

                # Elementwise ops (Add, Sub, Mul, Div, Pow, Exp, Neg, Cast, Identity, etc.)
                new_nodes.append(node)
                continue

            # --- Exiting rank > 5 (input is squeezed, output is <= 5D) ---
            if op == "Reshape":
                if out0 in shapes:
                    sh_name = add_int64_init(list(shapes[out0]), "exit_reshape")
                    new_nodes.append(helper.make_node("Reshape", [node.input[0], sh_name], [out0], name=node.name))
                else:
                    new_nodes.append(node)
                continue

            if op in ("ReduceSum", "ReduceMean", "ReduceMax"):
                hr_in = next(x for x in node.input if x in high_rank)
                d = drop_ax[hr_in]
                r_in = ranks[hr_in]
                keepdims = get_attr(node, "keepdims", 1)
                axes = get_attr(node, "axes")
                axes_from_input = False
                if axes is None and len(node.input) >= 2 and node.input[1] in const_vals:
                    axes = [int(x) for x in np.atleast_1d(const_vals[node.input[1]])]
                    axes_from_input = True
                if axes is not None:
                    shifted = []
                    for a in axes:
                        norm = a + r_in if a < 0 else a
                        shifted.append(norm - 1 if norm > d else norm)
                    out_sh = shapes.get(out0)
                    if keepdims == 0 and out_sh is not None and len(out_sh) == r_in - 1 and d == 0 and out_sh[0] == 1 and shifted == [0]:
                        new_keepdims = 1
                        need_reshape = False
                    else:
                        new_keepdims = keepdims
                        need_reshape = (out_sh is not None)

                    tmp_out = f"{out0}__r5_red" if need_reshape else out0
                    if axes_from_input:
                        ax_name = add_int64_init(shifted, "red_axes")
                        new_nodes.append(helper.make_node(op, [node.input[0], ax_name], [tmp_out], keepdims=new_keepdims, name=node.name))
                    else:
                        new_nodes.append(helper.make_node(op, [node.input[0]], [tmp_out], axes=shifted, keepdims=new_keepdims, name=node.name))
                    if need_reshape:
                        sh_name = add_int64_init(list(out_sh), "red_post_reshape")
                        new_nodes.append(helper.make_node("Reshape", [tmp_out, sh_name], [out0]))
                    continue

            if op == "Squeeze":
                if out0 in shapes:
                    sh_name = add_int64_init(list(shapes[out0]), "sq_reshape")
                    new_nodes.append(helper.make_node("Reshape", [node.input[0], sh_name], [out0], name=node.name))
                else:
                    new_nodes.append(node)
                continue

            new_nodes.append(node)

        del g.node[:]
        g.node.extend(new_nodes)
        del g.value_info[:]
        model = shape_inference.infer_shapes(model)

    if not modified:
        return onnx_path

    final_shapes, final_ranks = extract_shapes_and_ranks(model.graph)
    remaining_hr = [(k, r, final_shapes.get(k)) for k, r in final_ranks.items() if r > 5]
    if remaining_hr:
        print(f"    [WARN] Remaining rank>5 tensors: {remaining_hr[:10]}", flush=True)
    else:
        print("    [Rank>5->5] Verified 0 tensors with rank > 5!", flush=True)

    tmp_path = os.path.join(tempfile.gettempdir(), f"r5_{os.path.basename(onnx_path)}")
    onnx.save(model, tmp_path)
    return tmp_path


def convert_onnx_to_coreml_fp16(onnx_path: str, out_mlpackage: str, sample_inputs, input_specs, compute_units):
    import onnx2torch
    clean_onnx = squeeze_high_rank_onnx(onnx_path, sample_inputs)

    print(f"[1/3] Loading ONNX -> PyTorch: {os.path.basename(clean_onnx)}", flush=True)
    torch_model = onnx2torch.convert(clean_onnx).eval()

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
    patch_5d_interpolate()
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
