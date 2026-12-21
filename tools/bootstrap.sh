#!/usr/bin/env bash
set -euo pipefail
# Linux x86_64. Run in a private directory with a current CUDA 12.9-compatible driver.
root=$(cd "$(dirname "$0")/.." && pwd -P)
cd "$root"
venv="$root/.venv"
if [[ ! -x "$venv/bin/python" ]]; then
    uv venv --python 3.12.9 "$venv"
fi
py="$venv/bin/python"
"$py" tools/prepare_sources.py --archive --root "$root/runtime"
uv --no-config pip install --python "$py" --no-build --no-deps --no-index \
    --require-hashes -r "$root/requirements.lock"
uv pip install --python "$py" --no-deps \
    "git+https://github.com/machinepulse-ai/karpo-decision.git@c52d3507a254d3ad8423726c6bc6568c99113e7d"
"$py" tools/check_runtime.py
"$py" -m unittest discover -s tests
