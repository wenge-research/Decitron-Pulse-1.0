# SPDX-License-Identifier: Apache-2.0
"""Checkout the pinned public runtimes or verify existing local trees, without modifying them."""

import argparse
import hashlib
import json
import os
import re
import subprocess
import tarfile
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PINS = json.loads((ROOT / "runtime_pins.json").read_bytes())


def check_tree(kind, folder):
    expected = PINS[kind]["sha256"]
    missing = []
    for name, value in expected.items():
        path = folder / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != value:
            missing.append(name)
    if missing:
        raise ValueError(f"{kind} mismatch in {len(missing)} files, starting with {missing[:5]}")
    print(f"Verified {len(expected)} {kind} files")


def git(folder, *args):
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
    result = subprocess.run(
        ["git", "-C", str(folder), *args], check=True, text=True, stdout=subprocess.PIPE, env=env
    )
    return result.stdout.strip()


def checkout(kind, root):
    pin = PINS[kind]
    revision = pin["revision"]
    repo = pin["repo"]
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", repo) or not re.fullmatch("[0-9a-f]{40}", revision):
        raise ValueError(kind)
    path = root / kind
    if not path.exists():
        path.mkdir(parents=True)
    if not any(path.iterdir()):
        git(path, "init", "--quiet")
        git(path, "config", "core.autocrlf", "false")
        git(path, "remote", "add", "origin", f"https://github.com/{repo}.git")
    if not (path / ".git").is_dir() or path.is_symlink():
        raise ValueError(f"Use an empty folder or a matching pinned checkout for {path}")
    if git(path, "remote", "get-url", "origin") != f"https://github.com/{repo}.git":
        raise ValueError(f"Unexpected origin at {path}")
    refs = git(path, "for-each-ref", "--format=%(refname)")
    if not refs and not (path / ".git" / "index").exists():
        git(path, "fetch", "--depth", "1", "--no-tags", "origin", revision)
        git(path, "checkout", "--detach", revision)
    if git(path, "rev-parse", "HEAD") != revision or git(
        path, "status", "--porcelain", "--untracked-files=no"
    ):
        raise ValueError(f"Expected a clean checkout at {revision} in {path}")
    print(f"{kind} {revision}")
    return path


def pinned_archive(kind, root):
    """Read only the files required for inference. No checkout or archive extraction."""
    pin = PINS[kind]
    prefix = "decision_index/" if kind == "kit" else ""
    hashes = {prefix + k: v for k, v in pin["sha256"].items()}
    folder = root / kind
    if folder.exists() and any(folder.iterdir()):
        check_tree(kind, folder / prefix)
        return folder
    url = "https://codeload.github.com/{}/tar.gz/{}".format(pin["repo"], pin["revision"])
    request = urllib.request.Request(url, headers={"User-Agent": "decitron-pulse/source-installer"})
    root.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        staged = Path(tmp) / kind
        staged.mkdir()
        with (
            urllib.request.urlopen(request, timeout=120) as stream,
            tarfile.open(fileobj=stream, mode="r|gz") as archive,
        ):
            for job in archive:
                name = job.name.partition("/")[2]
                if name not in hashes:
                    continue
                file = staged / name
                if not job.isfile() or staged not in file.resolve().parents or file.exists():
                    raise ValueError(name)
                data = archive.extractfile(job).read()
                if hashlib.sha256(data).hexdigest() != hashes[name]:
                    raise ValueError(name)
                file.parent.mkdir(exist_ok=True, parents=True)
                file.write_bytes(data)
        check_tree(kind, staged / prefix)
        if folder.is_dir() and not any(folder.iterdir()):
            folder.rmdir()
        staged.rename(folder)
    return folder


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT / "runtime")
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument(
        "--archive",
        action="store_true",
        help="Fetch pinned kit/REAX runtime files only. Install karpo-decision separately.",
    )
    parser.add_argument("--kit", type=Path)
    parser.add_argument("--reax", type=Path)
    args = parser.parse_args()
    if args.archive and args.verify_only:
        parser.error("Choose --archive or --verify-only.")
    if args.archive:
        for name in ["kit", "reax"]:
            pinned_archive(name, args.root)
        return
    if args.verify_only:
        kit = args.kit or args.root / "kit"
        reax = args.reax or args.root / "reax"
    else:
        if args.kit or args.reax:
            parser.error("--kit and --reax are for --verify-only")
        kit = checkout("kit", args.root)
        reax = checkout("reax", args.root)
        checkout("karpo_runtime", args.root)
    check_tree("kit", kit / "decision_index")
    check_tree("reax", reax)


if __name__ == "__main__":
    main()
