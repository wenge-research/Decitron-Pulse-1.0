# SPDX-License-Identifier: Apache-2.0
"""Download immutable upstream files or validate a pre-staged, offline model directory."""

from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
PINS = json.loads((HERE / "models.json").read_bytes())
INFERENCE = ("karpo", "duumvir", "knowline", "d3_alt", "jeffan")


def validate_file(p, rec):
    size, how, checksum = rec
    if not p.is_file() or p.stat().st_size != size:
        raise ValueError(f"Absent or incomplete checkpoint file {p}")
    dig = hashlib.sha256() if how == "sha256" else hashlib.sha1(f"blob {size}\0".encode())
    with p.open("rb") as f:
        while data := f.read(8 * 1024 * 1024):
            dig.update(data)
    if dig.hexdigest() != checksum:
        raise ValueError(f"Checksum mismatch {p}")
    return size


def verify(key, root):
    record = PINS[key]
    folder = Path(root) / record["dir"]

    def check(item):
        name, entry = item
        return validate_file(folder / name, entry)

    with ThreadPoolExecutor(3) as pool:
        length = sum(pool.map(check, record["files"].items()))
    print("Verified", record["repo"], record["revision"], length, flush=True)
    return folder


def download(key, root):
    from time import sleep

    from huggingface_hub import snapshot_download

    rec = PINS[key]
    folder = Path(root) / rec["dir"]
    folder.mkdir(parents=True, exist_ok=True)
    for step in range(4):
        try:
            print("Staging", rec["repo"], rec["revision"], flush=True)
            snapshot_download(
                rec["repo"],
                revision=rec["revision"],
                local_dir=folder,
                allow_patterns=list(rec["files"]),
                token=False,
                max_workers=3,
            )
            return verify(key, root)
        except Exception as exc:
            print("Download failed", type(exc).__name__, flush=True)
            if step == 3:
                raise
            sleep(3 * 2**step)


def verify_reviewer(root):
    """The prepared adapter ships with this package under models/part-qreview."""
    cfg = json.loads((HERE / "pulse.json").read_bytes())["qwen_review"]
    dst = Path(root) / cfg["dir"]
    data = (dst / "reviewer.json").read_bytes()
    if hashlib.sha256(data).hexdigest() != cfg["manifest_sha256"]:
        raise ValueError("Wrong reviewer manifest")
    meta = json.loads(data)
    if (
        meta["base_sha"] != PINS["d3_alt"]["revision"]
        or meta["reviewer_sha"] != PINS["jeffan"]["revision"]
        or meta["rank"] != cfg["rank"]
    ):
        raise ValueError("Reviewer metadata mismatch")
    # Only the delta is needed for deployment. Auxiliary digests are extraction provenance.
    name = "delta.safetensors"
    length, digest = meta["files"][name]
    validate_file(dst / name, (length, "sha256", digest))
    print("Verified shared review adapter", cfg["manifest_sha256"], flush=True)
    return dst


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("keys", nargs="*", help="Optional subset of the inference checkpoints.")
    opt = parser.parse_args()
    if not opt.keys or "reviewer" in opt.keys:
        verify_reviewer(opt.root)
    for k in opt.keys or INFERENCE:
        if k == "reviewer":
            continue
        (verify if opt.verify_only else download)(k, opt.root)
