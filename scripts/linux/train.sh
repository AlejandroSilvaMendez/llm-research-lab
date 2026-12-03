#!/usr/bin/env bash
# Run the training CLI with the validated ROCm environment. Usage: train.sh <command> [options]
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)"
export PATH="/opt/rocm-7.2.1/bin:$PATH"
export LD_LIBRARY_PATH="/opt/rocm-7.2.1/lib:/opt/rocm/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export HSA_ENABLE_DXG_DETECTION=1
export PYTHONPATH="$root/src"
cd "$root"
if [[ ${1:-} == script ]]; then
    # Training tools under scripts/train, with the same interpreter and ROCm environment.
    shift
    exec "$root/.venv/bin/python" "$@"
fi
if [[ ${1:-} == prepare ]]; then
    # Cache preparation needs PyArrow and Tokenizers, which live in the data environment.
    exec "$root/artifacts/.venv-data/bin/python" -m llm_lab.train "$@"
fi
exec "$root/.venv/bin/python" -m llm_lab.train "$@"
