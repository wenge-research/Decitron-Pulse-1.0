#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd -P)
cd "$root"
if [[ $# -ne 3 ]]; then
    echo "Usage: bash tools/run.sh SUITE_DIRECTORY MODEL_DIRECTORY RUN_DIRECTORY" >&2
    exit 2
fi
suite=$(realpath "$1")
model=$(realpath "$2")
out=$(realpath -m "$3")
runtime="$root/runtime"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$root:$root/tools/text_only:$runtime/reax/reax14:$runtime/reax:$runtime/kit"
export CUDA_VISIBLE_DEVICES=0
export TOKENIZERS_PARALLELISM=false PYTORCH_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=2 REAX_PROFILE=reference
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export PYTHONUNBUFFERED=1
export TRITON_CACHE_DIR="$root/.cache/triton"
export TORCHINDUCTOR_CACHE_DIR="$root/.cache/inductor"
export PATH="$root/.venv/bin:$PATH"
python tools/prepare_sources.py --verify-only --root "$runtime"
python tools/check_runtime.py --cuda
python -m decision_index pipeline --edition 0.3 --suite-dir "$suite" \
    --engine pulse_engine:PulseEngine --option "config=$root/pulse.json" \
    --option "model=$model" --compact --out "$out"
