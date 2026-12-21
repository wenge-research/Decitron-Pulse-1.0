# SPDX-License-Identifier: Apache-2.0
"""Optional CPU rebuild of the Qwen reviewer from the two pinned BF16 checkpoints.

No corpus or score files are needed. All 32 synthetic examples are below.
Numeric results can depend on CPU, BLAS and eigensolver versions. Use the
published adapter for an exact rerun. A rebuild never overwrites that adapter.
"""

import argparse
import hashlib
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch.nn import functional as F
from transformers import AutoTokenizer
from transformers.models.qwen3_5 import modeling_qwen3_5 as q35

ROOT = Path(__file__).resolve().parents[1]


def dumps(r):
    return json.dumps(r, separators=(",", ":"), allow_nan=False)


class Weights:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.idx = json.loads((self.folder / "model.safetensors.index.json").read_bytes())["weight_map"]
        self.names = {k.split("language_model.")[-1]: k for k in self.idx if "language_model." in k}
        assert len(self.names) == len(set(self.names.values())) and len(self.names) > 512

    def get(self, key):
        name = self.names[key]
        with safe_open(self.folder / self.idx[name], framework="pt", device="cpu") as f:
            return f.get_tensor(name)


def large(key, x):
    return key.startswith("layers.") and x.ndim == 2 and min(x.shape) >= 512


def norm2(mat):
    return float(torch.linalg.vector_norm(mat, dtype=torch.float64).square())


def errors(delta, col, row, test_ranks):
    """Exact Frobenius residuals for the exported factors without forming each product."""
    a, b = row.float(), col.float()
    x = delta @ a.T
    c = (b.double() * x.double()).sum(0).cumsum(0)
    m = ((a @ a.T).double() * (b.T @ b).double()).cumsum(0).cumsum(1).diag()
    d = norm2(delta)
    results = {}
    for r in test_ranks:
        err = float(d - 2 * c[r - 1] + m[r - 1])
        if err < -d * 1.0e-5:
            raise ArithmeticError("negative squared residual")
        results[str(r)] = max(err, 0.0)
    return d, results


def layout(rows, embed, rope, budget):
    out = []
    off = 0
    while off < len(rows):
        part = [rows[off]]
        off += 1
        while (
            off < len(rows)
            and (len(part) + 1) * rows[off][0] <= budget
            and rows[off][0] <= part[0][0] * 1.125
        ):
            part.append(rows[off])
            off += 1
        n = len(part)
        t = part[-1][0]
        ids = torch.zeros(n, t, dtype=torch.long)
        length = torch.tensor([x[0] for x in part], dtype=torch.long)
        for p, r in zip(ids, part):
            p[: r[0]] = torch.tensor(r[-1], dtype=torch.long)
        x = F.embedding(ids, embed).float()
        positions = torch.arange(t)[None, :].expand(n, -1)
        mask = torch.zeros(n, 1, 1, t)
        mask.masked_fill_((positions >= length[:, None])[:, None, None, :], torch.finfo(mask.dtype).min)
        rot = rope(x, positions[None, ...].expand(3, -1, -1))
        out.append(
            {"h": x, "pos": positions, "rope": rot, "mask": mask, "length": length, "rows": part}
        )
    return out


def get_layer(cfg, layer_idx, reviewer):
    prefix = f"layers.{layer_idx}."
    with torch.device("meta"):
        layer = q35.Qwen3_5DecoderLayer(cfg, layer_idx)
    weights = {k: reviewer.get(prefix + k).float() for k in layer.state_dict()}
    layer.load_state_dict(weights, strict=True, assign=True)
    layer.eval()
    return layer


def calibration():
    items = [
        (
            "The printing station near room {room} is waiting for cyan toner. It still accepts black and white jobs.",
            "Where should the facilities ticket be filed?",
            ["printing", "doors", "lighting", "cafeteria"],
        ),
        (
            "Mira entered the library at {hour}:05. The weekend book meeting begins at {hour}:30 and ends an hour later.",
            "Did she arrive before the meeting began?",
            None,
        ),
        (
            "Parcel {code} left the sorting center on Monday. A note says to hold packages at the desk until Friday.",
            "Which action is consistent with the note?",
            ["leave on the street", "keep at desk", "return immediately"],
        ),
        (
            "For the blue membership, a guest ticket costs {tickets} points. New members receive {points} points. There are three seats.",
            "How many guests can a new member invite without buying points?",
            ["none", "one", "two", "three"],
        ),
        (
            "Lark wrote: 'The keyboard feels good, though the case has two scratches. The display is easy to read.' Order {code}.",
            "What did the writer dislike?",
            ["keyboard", "case", "display", "delivery", "no issue"],
        ),
        (
            "The schedule lists stop {room} as closed. The rider wants a direct service. The next two departures are local services with no transfers.",
            "Does a direct route necessarily use the closed stop?",
            None,
        ),
        (
            "Three teams share the park. Team {letter} uses the east field. Practice moves indoors only when lightning is reported. Today's report says clear.",
            "Which location should the organizer announce?",
            ["west field", "east field", "gym"],
        ),
        (
            "Sofia said she would send a draft after lunch. At {hour}:40 she asked for the photographs. They were still on the editor's laptop.",
            "What does the last sentence refer to?",
            ["the editors", "the photographs", "the drafts", "the plates"],
        ),
        (
            "Inventory: {points} cases of oranges and {tickets} crates of apples. Each crate has 12 boxes. The shipment is marked {code}.",
            "Pick the unit used for apples.",
            ["case", "pallet", "crate", "bag", "container"],
        ),
        (
            "The advance sale for train {code} opens next week. No bookings have been accepted. The line goes to the coast.",
            "Can the text confirm a passenger has booked this train?",
            None,
        ),
        (
            "Enterprises on level {room} may reserve a conference room for 45 minutes. Visits that last longer need a second slot.",
            "Select the booking tool.",
            ["calendar.reserve", "files.search", "weather.local", "contacts.erase"],
        ),
        (
            "After a 3 km walk, team {letter} watched the water level climb. Rain was forecast to continue into the evening.",
            "Which event occurred earlier?",
            ["watching the water", "finishing the walk", "the evening meeting"],
        ),
        (
            "The memo for request {code} reads: Please deliver the sample on Wednesday instead of Tuesday. Keep the reference number.",
            "Which change does the memo request?",
            ["address", "quantity", "date", "contact", "material"],
        ),
        (
            "Two candidates can edit German copy. One also reads Japanese and is free before {hour}:00. The other is available all day.",
            "Are both candidates known to read Japanese?",
            None,
        ),
        (
            "A recording contains a repeated chorus, a single intro and {tickets} verses. The listener asks to jump to the first chorus.",
            "Choose the requested action.",
            ["play from start", "seek to chorus", "skip a track", "repeat the intro"],
        ),
        (
            "The garden log says {points} seedlings sprouted on Friday. A later count records fewer plants after a storm, but gives no total.",
            "What is the number of surviving seedlings according to the log?",
            ["unknown", "zero", "two", "twelve"],
        ),
    ]
    rows = []
    for rep in range(2):
        for i, (text, instructions, choices) in enumerate(items):
            kw = {
                "code": f"Z{146 + 37 * i + rep}",
                "room": 30 + i + rep,
                "hour": 8 + i % 5,
                "tickets": 3 + i % 4,
                "points": 12 + i % 8 + rep,
                "letter": chr(65 + (i + rep) % 15),
            }
            s = text.format(**kw)
            if rep:
                s = {
                    "record": s,
                    "details": {
                        "reference": kw["code"],
                        "office": "South building",
                        "last_update": f"2025-0{i % 8 + 1}-17",
                        "notes": ["record verified", "check availability before confirming"],
                    },
                }
            q = {"type": "choice" if choices else "noul", "instructions": instructions}
            if choices:
                if rep:
                    choices = choices[1:] + choices[:1]
                q["criteria"] = {chr(65 + idx): v for idx, v in enumerate(choices)}
            rows.append((s, q))
    return rows


def weighted(delta, x, key, rank, ridge, steps):
    # We seek U minimizing ||(I-UU') delta C^(1/2)||_F. Here C=X'X+reg I.
    # A=U' delta and B=U are sufficient. Applying C implicitly avoids storing
    # a separate 17408 by 17408 covariance for each MLP down projection.
    m, n = delta.shape
    eps = float(x.float().square().sum().item()) / n * ridge
    seed = int(hashlib.sha256(("weighted-D3-J-" + key).encode()).hexdigest()[:14], 16)
    gen = torch.Generator().manual_seed(seed)
    h = min(rank + 32, n, m)
    rand = lambda k: torch.randn(k, h, generator=gen)
    initial = x.T @ rand(len(x)) + math.sqrt(eps) * rand(n)

    def orth(t):
        return torch.linalg.qr(t, mode="reduced").Q

    q = orth(delta @ initial)
    for _ in range(steps):
        p = delta.T @ q
        temp = x.T @ (x @ p) + eps * p
        q = orth(delta @ temp)
    raw = delta.T @ q
    v = x @ raw
    moment = (v.T @ v + eps * (raw.T @ raw)).double()
    values, vectors = torch.linalg.eigh(moment)
    ix = torch.argsort(values, descending=True)[:rank]
    rot = vectors[:, ix].float()
    col = q @ rot
    row = (raw @ rot).T
    scale = row.norm(dim=1).clamp_min(1.0e-12).sqrt()
    signs = col[col.abs().argmax(dim=0), torch.arange(rank)].sign()
    signs = torch.where(signs == 0, torch.ones_like(signs), signs)
    scale = scale * signs
    col = (col * scale).bfloat16().contiguous()
    row = (row / scale[:, None]).bfloat16().contiguous()
    return col, row, values[ix].tolist(), eps


def captures(layer):
    if layer.block_type == "linear_attention":
        attn = {
            "linear_attn.in_proj_qkv": "linear_input",
            "linear_attn.in_proj_z": "linear_input",
            "linear_attn.out_proj": "attn_output",
        }
    else:
        attn = {
            **{f"self_attn.{name}_proj": "linear_input" for name in "qkv"},
            "self_attn.o_proj": "attn_output",
        }
    return {
        **attn,
        "mlp.gate_proj": "mlp_input",
        "mlp.up_proj": "mlp_input",
        "mlp.down_proj": "mlp_inner",
    }


def reference_kernel():
    import inspect

    target = inspect.unwrap(q35.torch_chunk_gated_delta_rule)
    if target.__module__ != q35.__name__:
        raise RuntimeError("Reference kernel required")
    accepted = set(inspect.signature(target).parameters)

    def run(*args, **kwargs):
        return target(*args, **{k: v for k, v in kwargs.items() if k in accepted})

    q35.torch_chunk_gated_delta_rule = run


def fit(o):
    from engine.qwen_natives import Jeffan27Template, jeffan27_check

    d, j = [Weights(o.hub / m) for m in ("part-d3u", "part-jeffan")]
    jeffan27_check(j.folder)
    reference_kernel()
    tok = AutoTokenizer.from_pretrained(str(j.folder), local_files_only=True)
    render = Jeffan27Template(tok)
    cfg = q35.Qwen3_5TextConfig.from_dict(json.loads((j.folder / "config.json").read_bytes()))
    cfg._attn_implementation = "eager"
    cfg.use_cache = False
    rope = q35.Qwen3_5TextRotaryEmbedding(config=cfg, device="cpu").eval()
    samples = calibration()
    sample_sha = hashlib.sha256(dumps(samples).encode()).hexdigest()
    if sample_sha != o.calibration_hash:
        raise RuntimeError("Unexpected synthetic calibration set")
    rows = []
    for i, (s, q) in enumerate(samples):
        ids, _ = render.encode(s, q)
        rows.append((len(ids), i, "x", render.options(q), ids))
    batches = layout(sorted(rows), j.get("embed_tokens.weight"), rope, 2048)
    n = sum(r[0] for r in rows)
    ranks = [r for r in [8, 16, 32, 48, 64, 80, 96, 128, 160, 192, 224, 256] if r <= o.rank]
    print(
        "CALIBRATION",
        sample_sha,
        len(samples),
        n,
        "batches",
        len(batches),
        "threads",
        torch.get_num_threads(),
        flush=True,
    )
    t = time.perf_counter()
    count = 0
    root = o.out
    root.mkdir(exist_ok=True, parents=True)
    for i in range(o.layers):
        file = root / f"block-{i:02}.safetensors"
        report = file.with_suffix(".json")
        layer = get_layer(cfg, i, j)
        groups = captures(layer)
        store, handles = {}, []
        active = [None]

        def callback(tag, store=store, active=active):
            def hook(module, args):
                length = active[0]
                x = args[0]
                if x.ndim == 2:
                    x = x.reshape(len(length), -1, x.shape[-1])
                assert x.ndim == 3 and x.shape[0] == len(length)
                store[tag].extend(x[b, :q].float().clone() for b, q in enumerate(length.tolist()))

            return hook

        for key, tag in groups.items():
            if tag in store:
                continue
            store[tag] = []
            handles.append(layer.get_submodule(key).register_forward_pre_hook(callback(tag)))
        for batch in batches:
            mask = batch["mask"] if layer.block_type == "full_attention" else None
            active[0] = batch["length"]
            batch["h"] = layer(
                batch["h"],
                position_embeddings=batch["rope"],
                attention_mask=mask,
                position_ids=batch["pos"],
                use_cache=False,
            )
        for handle in handles:
            handle.remove()
        del handles, layer
        if report.exists() and file.exists():
            old = json.loads(report.read_bytes())
            assert (
                old["calibration_sha256"] == sample_sha
                and old["ridge"] == o.ridge
                and old["steps"] == o.steps
            )
            assert (
                old["max_rank"] == o.rank
                and old["sha256"] == hashlib.sha256(file.read_bytes()).hexdigest()
            )
            count += len(old["tensors"])
            continue
        data = {k: torch.cat(v, dim=0) for k, v in store.items()}
        del store
        saved = {}
        records = []
        for path, tag in groups.items():
            k = f"layers.{i}.{path}.weight"
            x = data[tag]
            y = j.get(k)
            assert large(k, y) and x.shape == (n, y.shape[1]) and torch.isfinite(x).all()
            delta = y.float().sub_(d.get(k))
            col, row, energy, eps = weighted(delta, x, k, o.rank, o.ridge, o.steps)
            dn, result = errors(delta, col, row, ranks)
            if not torch.isfinite(col).all() or not torch.isfinite(row).all():
                raise ArithmeticError(k)
            # Estimate output-relative importance on regularly spaced calibration tokens.
            probe = x[:: max(1, n // 256)][:256]
            target = probe @ y.float().T
            true = probe @ delta.T
            projected = probe @ row.float().T
            err = {str(r): norm2(true - projected[:, :r] @ col[:, :r].float().T) for r in ranks}
            summary = {
                "key": k,
                "shape": list(y.shape),
                "target2": norm2(y),
                "delta2": dn,
                "residual2": result,
                "activation_residual2": err,
                "activation_delta2": norm2(true),
                "activation_target2": norm2(target),
                "ridge_sum": eps,
                "sum_weighted_eigenvalues": sum(energy),
            }
            saved[k + ".A"] = row
            saved[k + ".B"] = col
            records.append(summary)
            count += 1
            del x, y, delta, col, row
        del data
        save_file(
            saved,
            str(file) + ".partial",
            metadata={"direction": "Jeffan-27B-1211 minus d3-ultra", "rank": str(o.rank)},
        )
        Path(str(file) + ".partial").replace(file)
        digest = hashlib.sha256(file.read_bytes()).hexdigest()
        rec = {
            "block": i,
            "max_rank": o.rank,
            "steps": o.steps,
            "tensors": records,
            "sha256": digest,
            "ridge": o.ridge,
            "calibration_sha256": sample_sha,
            "n_tokens": n,
            "requests": len(samples),
        }
        report.write_bytes((dumps(rec) + "\n").encode())
        print(
            "weighted",
            i,
            count,
            "t",
            round(time.perf_counter() - t, 1),
            "eps",
            round(eps, 6),
            flush=True,
        )
    if o.layers == 64:
        assert count == 400
    print("Processed projections", count, flush=True)


def digest(p, method="sha256"):
    if method == "sha256":
        h = hashlib.sha256()
    elif method in {"git", "sha1", "git-sha1", "git_blob"}:
        h = hashlib.sha1(f"blob {p.stat().st_size}\0".encode())
    else:
        raise ValueError(method)
    with p.open("rb") as f:
        while block := f.read(8 << 20):
            h.update(block)
    return h.hexdigest()


def export(o):
    from engine.qwen_natives import Jeffan27Template, jeffan27_check

    pins = json.loads(o.pins.read_bytes())
    j = Weights(o.hub / "part-jeffan")
    jeffan27_check(j.folder)
    out = o.out
    out.mkdir(parents=True, exist_ok=True)
    if (out / "reviewer.json").exists():
        raise FileExistsError(out)
    # Tokenization must follow the reviewer, including its ordered code tokens.
    meta_files = []
    for filename, (size, method, h) in pins["jeffan"]["files"].items():
        if "safetensors" in filename:
            continue
        path = j.folder / filename
        if path.stat().st_size != size or digest(path, method) != h:
            raise ValueError(filename)
        shutil.copyfile(path, out / filename)
        meta_files.append(filename)
    tok = AutoTokenizer.from_pretrained(str(out), local_files_only=True)
    renderer = Jeffan27Template(tok)
    ids = list(renderer.head()["slot_ids"])
    if len(ids) != 255 or len(set(ids)) != 255:
        raise ValueError("review codebook")
    fixed = {}
    all_keys = set()
    rankmap = {}

    updates = {}
    params = 0
    for i in range(64):
        file = o.factors / f"block-{i:02d}.safetensors"
        rec = json.loads(file.with_suffix(".json").read_bytes())
        if digest(file) != rec["sha256"] or rec["block"] != i:
            raise ValueError(f"Block checksum {i}")
        weights = load_file(file)
        for item in rec["tensors"]:
            k = item["key"]
            if k not in j.names or k in all_keys:
                raise ValueError(k)
            a, b = weights[k + ".A"], weights[k + ".B"]
            rank = int(rankmap.get(k, o.rank))
            if rank < 1 or rank > rec["max_rank"] or rank % 8:
                raise ValueError(f"invalid rank for {k}")
            if [b.shape[0], a.shape[1]] != item["shape"] or a.shape[0] != b.shape[1]:
                raise ValueError(k)
            all_keys.add(k)
            updates[k + ".A"] = a[:rank].contiguous().clone()
            updates[k + ".B"] = b[:, :rank].contiguous().clone()
            params += rank * sum(item["shape"])
    if len(all_keys) != 400 or not set(rankmap).issubset(all_keys):
        raise ValueError("projection manifest")
    for k in sorted(set(j.names) - all_keys):
        t = j.get(k)
        if k != "embed_tokens.weight" and t.numel() >= 1_000_000:
            raise ValueError(f"Unexpected dense weight {k}")
        fixed[k] = t.contiguous()
    with safe_open(j.folder / j.idx["lm_head.weight"], framework="pt", device="cpu") as f:
        fixed["code_rows"] = f.get_tensor("lm_head.weight")[torch.tensor(ids)].contiguous()
    if len(fixed) != 451:
        raise ValueError("Unexpected auxiliary layout")
    meta = {"base": pins["d3_alt"]["revision"], "reviewer": pins["jeffan"]["revision"]}
    save_file(fixed, out / "auxiliary.safetensors", metadata=meta)
    canonical_header(out / "auxiliary.safetensors", o.expected)
    save_file(updates, out / "delta.safetensors", metadata=meta)
    canonical_header(out / "delta.safetensors", o.expected)
    files = {
        k: [(out / k).stat().st_size, digest(out / k)]
        for k in sorted(meta_files + ["auxiliary.safetensors", "delta.safetensors"])
    }
    man = {
        "format": "decitron-qwen-review/1",
        "direction": "Jeffan-27B-1211 minus d3-ultra",
        "base": pins["d3_alt"]["repo"],
        "base_sha": meta["base"],
        "reviewer": pins["jeffan"]["repo"],
        "reviewer_sha": meta["reviewer"],
        "labels": ids,
        "rank": o.rank,
        "overrides": rankmap,
        "factors": params,
        "auxiliary_params": sum(t.numel() for t in fixed.values()),
        "files": files,
    }
    if "calibration_sha256" in rec:
        fit = {
            "method": "activation-weighted randomized SVD",
            "power_steps": rec["steps"],
            "calibration_sha256": rec["calibration_sha256"],
            "ridge": rec["ridge"],
            "synthetic_requests": rec["requests"],
            "tokens": rec["n_tokens"],
            "max_rank": rec["max_rank"],
        }
        for idx in range(64):
            part = json.loads((o.factors / f"block-{idx:02d}.json").read_bytes())
            for key in ["calibration_sha256", "n_tokens", "requests", "steps", "ridge", "max_rank"]:
                if part[key] != rec[key]:
                    raise RuntimeError("Mixed extraction conditions")
        man["extraction"] = fit
    (out / "reviewer.json").write_bytes((json.dumps(man, sort_keys=True, indent=2) + "\n").encode())
    print(
        "PACKED_REVIEWER",
        len(all_keys),
        params,
        man["auxiliary_params"],
        sum(v[0] for v in files.values()),
        digest(out / "reviewer.json"),
        flush=True,
    )


def canonical_header(path, expected):
    """Some safetensors releases use either order for the two metadata entries.

    Prefer a byte-identical representation when the ONLY difference is key order.
    Do not alter any tensor data. Leave a nonidentical rebuild as a separate artifact.
    """
    goal = expected["files"][path.name][1]
    if digest(path) == goal:
        return
    with path.open("rb") as f:
        prefix = f.read(8)
        original = f.read(int.from_bytes(prefix, "little"))
        header = json.loads(original)
        header["__metadata__"] = dict(reversed(list(header["__metadata__"].items())))
        data = json.dumps(header, separators=(",", ":")).encode().ljust(len(original), b" ")
        if len(data) != len(original):
            return
        h = hashlib.sha256(prefix + data)
        while chunk := f.read(8 * 1024 * 1024):
            h.update(chunk)
    if h.hexdigest() == goal:
        with path.open("r+b") as f:
            f.seek(8)
            f.write(data)
        if digest(path) != goal:
            raise RuntimeError("Header normalization failed")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--root", type=Path, default=ROOT, help="model package with models.json and snapshots.py"
    )
    p.add_argument(
        "--models", type=Path, required=True, help="contains original part-jeffan and part-d3u"
    )
    p.add_argument("--engine", type=Path, default=ROOT / "runtime/reax", help="pinned REAX engine root")
    p.add_argument(
        "--work",
        type=Path,
        required=True,
        help="fresh rebuild directory or interrupted work on the same setup",
    )
    p.add_argument(
        "--layers", type=int, default=64, help="use 1 for a small extraction test, 64 for export"
    )
    args = p.parse_args()
    if not __debug__ or not 1 <= args.layers <= 64:
        raise ValueError("Enable Python checks and use 1 through 64 layers")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError('Run the extractor with CUDA_VISIBLE_DEVICES=""')
    root = args.root.resolve()
    sys.path[:0] = [str(root), str(args.engine.resolve())]
    from snapshots import verify

    meta = root / "reviewer.json"
    expected = json.loads(meta.read_bytes())
    cfg = json.loads((root / "pulse.json").read_bytes())["qwen_review"]
    if digest(meta) != cfg["manifest_sha256"]:
        raise RuntimeError("Unexpected reviewer manifest")
    work = args.work.resolve()
    models = args.models.resolve()
    output = work / "reconstructed"
    if work == models or models in work.parents or output.exists():
        raise ValueError("Use a separate output directory")
    work.mkdir(exist_ok=True, parents=True)
    owner = work / "extract-pin"
    if owner.exists():
        if owner.read_text().strip() != digest(meta):
            raise RuntimeError("Attempted to mix extraction settings")
    elif any(work.iterdir()):
        raise ValueError("Use an empty work directory")
    else:
        owner.write_text(digest(meta) + "\n")
    for k in ["d3_alt", "jeffan"]:
        verify(k, models)
    torch.set_num_interop_threads(1)
    torch.set_num_threads(8)
    method = expected["extraction"]
    if method["method"] != "activation-weighted randomized SVD" or expected["overrides"]:
        raise ValueError("This recipe is for the fixed-rank activation-weighted adapter")
    common = {"hub": models, "pins": root / "models.json", "expected": expected}
    options = SimpleNamespace(
        **common,
        out=work / "blocks",
        rank=method["max_rank"],
        steps=method["power_steps"],
        ridge=method["ridge"],
        layers=args.layers,
        calibration_hash=method["calibration_sha256"],
    )
    with torch.inference_mode():
        fit(options)
        if args.layers != 64:
            print("Partial extraction only. No adapter was exported.")
            return
        destination = SimpleNamespace(**common, out=output, factors=options.out, rank=expected["rank"])
        export(destination)
    rebuilt = output / "reviewer.json"
    actual = json.loads(rebuilt.read_bytes())
    differences = [n for n, entry in expected["files"].items() if actual["files"][n] != entry]
    print("Manifest byte match", digest(rebuilt) == digest(meta), "different files", differences)
    if digest(rebuilt) != digest(meta):
        print("Use the original model package for the pinned inference run.")
        raise SystemExit(3)


if __name__ == "__main__":
    main()
