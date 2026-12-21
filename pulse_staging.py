# SPDX-License-Identifier: Apache-2.0
"""Optional one-checkpoint-at-a-time loading on small, temporary disks."""

import contextlib
import gc
import os
import subprocess
import sys
from pathlib import Path

from snapshots import PINS, verify


@contextlib.contextmanager
def stage(key, root):
    # Staged mode is optional. Never remove files from a user's checkpoint tree.
    staging = Path(os.environ["PULSE_STAGE_DIR"]).absolute()
    if staging.is_symlink() or staging.resolve() != staging or root.resolve() == staging:
        raise RuntimeError("Staging needs a dedicated, non-symlink directory")
    marker = staging / ".decitron-ephemeral"
    if not marker.is_file() or marker.read_text().strip() != "decitron-pulse-20261216":
        raise RuntimeError("Unmarked scratch directory")
    rec = PINS[key]
    folder = staging / rec["dir"]
    if folder.is_symlink() or folder.resolve().parent != staging:
        raise RuntimeError("Invalid staging directory")
    if any(not (folder / file).is_file() for file in rec["files"]):
        env = {
            **os.environ,
            "CUDA_VISIBLE_DEVICES": "",
            "HF_HUB_OFFLINE": "0",
            "TRANSFORMERS_OFFLINE": "0",
            "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
            "HF_HUB_DISABLE_PROGRESS_BARS": "1",
            "HF_XET_CHUNK_CACHE_SIZE_BYTES": "0",
        }
        env.pop("PYTHONPATH", None)
        py = os.environ.get("PULSE_DOWNLOAD_PYTHON", sys.executable)
        subprocess.run(
            [py, str(Path(__file__).with_name("snapshots.py")), "--root", str(staging), key],
            env=env,
            check=True,
        )
    else:
        verify(key, staging)
    yield staging
    gc.collect()
    # Only this run's verified temporary weight shards are evicted after successful loading.
    for name, recfile in rec["files"].items():
        if not name.endswith(".safetensors"):
            continue
        p = folder / name
        if (
            p.is_symlink()
            or p.parent.resolve() != folder
            or p.resolve().parent != folder
            or not p.is_file()
            or p.stat().st_size != recfile[0]
        ):
            raise RuntimeError("Unverified temp file")
        p.unlink()
    print("Released temporary checkpoint after loading", key, flush=True)
