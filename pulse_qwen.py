# SPDX-License-Identifier: Apache-2.0
"""Serve D3 on the Jeffan FP8 decoder by subtracting the fitted Jeffan-minus-D3 correction.

The file describes the original direction of extraction. Swapping the sign
at load time changes neither the stored factors nor the Jeffan projections.
D3 retains its embedding, gate, norms, readout, template and attention policy.
"""

import hashlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file


def pin_fla():
    """Match the upstream Jeffan l2norm kernel before the first shared forward."""
    from engine.backends.qwen35 import _pplx_engine_module

    module = _pplx_engine_module()
    return module.pin_fla_autotune("16,4")


class AddFactors:
    """Shared projection and an independent low-rank update per output slice."""

    def __init__(self, base, updates):
        self.base = base
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.mode = base.mode
        if sum(b.shape[0] for a, b in updates) != self.out_features:
            raise ValueError("Output widths do not match")
        for a, b in updates:
            if a.shape[1] != self.in_features or a.shape[0] != b.shape[1] or a.dtype != b.dtype:
                raise ValueError("Invalid factor pair")
        self.b = tuple(b for a, b in updates)
        self.ranks = tuple(a.shape[0] for a, b in updates)
        self.a = torch.cat([a for a, b in updates], dim=0) if len(updates) > 1 else updates[0][0]
        self.widths = tuple(b.shape[0] for b in self.b)

    def __call__(self, x, q=None, out=None):
        # The reviewer disables the base's fused quantizing epilogues. It needs
        # the unquantized input for the BF16 residual path at each projection.
        if q is not None or x is None:
            raise RuntimeError("Unexpected pre-quantized reviewer input")
        y = self.base(x, out=out)
        u = F.linear(x, self.a)
        if len(self.b) == 1:
            y.add_(F.linear(u, self.b[0]))
        else:
            # These are 2-D packed token rows. Avoid an output-sized cat.
            offset = 0
            for z, b, width in zip(u.split(self.ranks, -1), self.b, self.widths, strict=True):
                y[..., offset : offset + width].add_(F.linear(z, b))
                offset += width
        return y


def check_files(folder, manifest_sha, pins):
    path = Path(folder) / "reviewer.json"
    if hashlib.sha256(path.read_bytes()).hexdigest() != manifest_sha:
        raise ValueError("Reviewer manifest checksum mismatch")
    meta = json.loads(path.read_bytes())
    if (
        meta["format"] != "decitron-qwen-review/1"
        or meta["base_sha"] != pins["d3_alt"]["revision"]
        or meta["reviewer_sha"] != pins["jeffan"]["revision"]
    ):
        raise ValueError("Incorrect sources for the shared decoder")
    if meta["direction"] != "Jeffan-27B-1211 minus d3-ultra" or meta["overrides"]:
        raise ValueError("Unexpected factor direction or rank overrides")
    tag = "delta.safetensors"
    n, sha = meta["files"][tag]
    f = Path(folder) / tag
    if f.stat().st_size != n:
        raise ValueError("Delta file size")
    with f.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != sha:
            raise ValueError("Delta file digest")
    return meta


def projection_names(layer):
    """Map each fused REAX operator to its original, independently fitted delta blocks."""
    layout = {"gu": ("mlp.gate_proj", "mlp.up_proj"), "down": ("mlp.down_proj",)}
    if layer["type"] == "linear_attention":
        layout["in_qkvz"] = ("linear_attn.in_proj_qkv", "linear_attn.in_proj_z")
        layout["out"] = ("linear_attn.out_proj",)
    elif layer["type"] == "full_attention":
        if "q_only" in layer:
            layout["q_only"] = ("self_attn.q_proj",)
            layout["kv_only"] = ("self_attn.k_proj", "self_attn.v_proj")
        if "qkv" in layer:
            layout["qkv"] = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj")
        layout["o"] = ("self_attn.o_proj",)
    else:
        raise ValueError(layer["type"])
    return layout


def detach_d3(d3):
    """Discard the 400 D3 projections before loading Jeffan. Keep the D3-specific small tensors."""
    backend = d3.backend
    net = backend.engine
    if (
        backend.family != "d3u"
        or net.linear_mode != "fp8"
        or not backend.prefix_bidir
        or not backend.shared
        or len(net.layers) != 64
    ):
        raise RuntimeError("Unexpected D3 backend")
    # D3 needs the original BF16 activation as input to the branch. Disable the quantizing epilogues.
    for option in ("gu_tensorwise", "fused_quant", "triton_arq", "nv_fuse", "nv_fuse_gn"):
        setattr(net, option, False)
    count = 0
    for layer in net.layers:
        for op in projection_names(layer):
            if layer[op].mode != "fp8":
                raise RuntimeError("Incompatible projection mode")
            layer[op] = None
            count += 1
    if count != 257:
        raise RuntimeError("Unexpected projection layout")


def bind_layers(d3, jeffan, factors, rank):
    if d3 is jeffan or len(d3.layers) != 64 or len(jeffan.layers) != 64:
        raise ValueError("Expected two distinct native 64-layer paths")
    seen = set()
    count = 0
    for i, (dest, src) in enumerate(zip(d3.layers, jeffan.layers, strict=True)):
        if dest["type"] != src["type"] or dest.keys() != src.keys():
            raise ValueError("Incompatible native layers")
        for name, units in projection_names(src).items():
            if dest[name] is not None or src[name].mode != "fp8":
                raise RuntimeError("Expected released D3 storage and a fresh Jeffan projection")
            pieces = []
            for unit in units:
                key = f"layers.{i}.{unit}.weight"
                if key in seen:
                    raise ValueError("Reused factor")
                seen.add(key)
                a = factors[key + ".A"]
                b = factors[key + ".B"]
                if a.shape[0] != rank or b.shape[1] != rank:
                    raise ValueError("Wrong factor rank")
                # Jeffan - (Jeffan - D3) approximates D3. Do not modify either source tensor.
                pieces.append((a, -b))
            dest[name] = AddFactors(src[name], pieces)
            count += 1
    if count != 257 or len(seen) != 400 or len(factors) != 2 * len(seen):
        raise RuntimeError("Incomplete reverse map")
    return count, len(seen)


@torch.inference_mode()
def bind_reverse(d3, jeffan, folder, pins, spec):
    meta = check_files(folder, spec["manifest_sha256"], pins)
    if (
        spec["base"] != "jeffan"
        or spec["reader"] != "d3u"
        or spec["application"] != "subtract"
        or spec["extraction_direction"] != meta["direction"]
        or spec["factor_file"] != "delta.safetensors"
        or spec["method"] != meta["extraction"]["method"]
        or spec["rank"] != meta["rank"]
        or spec["correction"] != "bf16"
        or d3.max_pack_tokens != spec["max_pack_tokens"]
        or d3.max_item_tokens != spec["max_item_tokens"]
        or jeffan.max_item_tokens != 32768
        or jeffan.backend.family != "jeffan27"
        or jeffan.backend.prefix_bidir
        or jeffan.backend.shared
    ):
        raise ValueError("Incompatible reviewer configuration")
    d = d3.backend.engine
    j = jeffan.backend.engine
    # Jeffan has additional metadata. Every field of the D3 text architecture must agree.
    if any(j.cfg.get(k) != v for k, v in d.cfg.items()) or d.device != j.device or j.linear_mode != "fp8":
        raise ValueError("Different text architecture or device")
    factors = load_file(Path(folder) / spec["factor_file"], device=str(d.device))
    if (
        any(x.dtype != torch.bfloat16 for x in factors.values())
        or sum(x.numel() for x in factors.values()) != meta["factors"]
    ):
        raise ValueError("Factor parameter mismatch")
    operations, projections = bind_layers(d, j, factors, meta["rank"])
    return {
        "base": "tattrongvu/Jeffan-27B-1211",
        "reader": "vllm-sr/d3-ultra",
        "base_revision": meta["reviewer_sha"],
        "reader_revision": meta["base_sha"],
        "decoder": "shared Jeffan FP8 minus BF16 low-rank correction",
        "default_rank": meta["rank"],
        "factors": meta["factors"],
        "projection_count": projections,
        "fused_operations": operations,
        "manifest_sha256": spec["manifest_sha256"],
        "factor_sha256": meta["files"][spec["factor_file"]][1],
    }
