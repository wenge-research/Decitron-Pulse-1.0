# SPDX-License-Identifier: Apache-2.0
"""Check a text-only runtime against the observed package versions."""

import argparse
import json
import sys
from importlib import metadata
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cuda", action="store_true")
    args = parser.parse_args()
    expected = json.loads(Path(__file__).with_name("runtime_versions.json").read_bytes())
    bad = {}
    for name, version in expected.items():
        try:
            current = metadata.version(name)
        except metadata.PackageNotFoundError:
            current = None
        if current != version:
            bad[name] = (version, current)
    if sys.version_info[:3] != (3, 12, 9):
        bad["python"] = ("3.12.9", sys.version.split()[0])
    if bad:
        raise RuntimeError(f"Runtime differs from the measured version, expected/observed {bad}")
    print("Dependency versions match", len(expected))
    if args.cuda:
        import torch

        if torch.cuda.device_count() != 1:
            raise RuntimeError("Expose one CUDA device")
        print(torch.cuda.get_device_name(), torch.version.cuda, torch.cuda.get_device_capability())
        import reax14_core
        from pulse_engine import PulseEngine

        cfg = json.loads((Path(__file__).resolve().parents[1] / "pulse.json").read_bytes())
        reax14_core.validate_config(cfg)
        print("Entry point", PulseEngine.name)


if __name__ == "__main__":
    main()
