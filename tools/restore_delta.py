# SPDX-License-Identifier: Apache-2.0
"""Reassemble the original reviewer adapter from verified GitHub release assets."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "models/part-qreview/delta.safetensors"
REPO = "wenge-research/Decitron-Pulse-1.0"
TAG = "v1.0"
BLOCK = 8 * 1024 * 1024


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as src:
        for data in iter(lambda: src.read(BLOCK), b""):
            h.update(data)
    return h.hexdigest()


def download(name, folder):
    if not shutil.which("gh"):
        raise SystemExit("Install and sign in to GitHub CLI or use --parts-dir with local files.")
    print(f"Downloading {name}", flush=True)
    with tempfile.TemporaryDirectory(dir=folder) as staging:
        subprocess.run(
            ["gh", "release", "download", TAG, "--repo", REPO, "--pattern", name,
             "--dir", staging], check=True,
        )
        (Path(staging) / name).rename(folder / name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parts-dir", type=Path, help="Read previously downloaded files offline")
    args = parser.parse_args()
    meta = json.loads(TARGET.with_name("reviewer.json").read_bytes())
    size, expected = meta["files"][TARGET.name]
    if TARGET.exists():
        if TARGET.stat().st_size != size or digest(TARGET) != expected:
            raise SystemExit(f"Existing file differs from the release. Move it aside first: {TARGET}")
        print(f"Verified {TARGET}  {expected}")
        return

    folder = args.parts_dir or (ROOT / ".delta-parts")
    if args.parts_dir is None:
        folder.mkdir(exist_ok=True)
    checksums = Path(__file__).with_name("delta.sha256").read_text().splitlines()
    parts = []
    for index, line in enumerate(checksums, 1):
        checksum, name = line.split()
        if name != f"delta.safetensors.part-{index:02d}":
            raise SystemExit("Unexpected name or order in delta.sha256")
        path = folder / name
        if not path.exists() and args.parts_dir is None:
            download(name, folder)
        if not path.is_file() or digest(path) != checksum:
            raise SystemExit(f"Missing or corrupt part. Replace it and retry: {path}")
        parts.append(path)

    with tempfile.TemporaryDirectory(dir=TARGET.parent, prefix=".delta-") as tmp:
        assembled = Path(tmp) / TARGET.name
        with assembled.open("xb") as out:
            for path in parts:
                with path.open("rb") as src:
                    shutil.copyfileobj(src, out, BLOCK)
        if assembled.stat().st_size != size or digest(assembled) != expected:
            raise SystemExit("Reconstructed file did not match reviewer.json")
        os.link(assembled, TARGET)
    print(f"Verified {TARGET}  {expected}")
    if args.parts_dir is None:
        print(f"You can now remove the downloaded parts in {folder}")


if __name__ == "__main__":
    main()
