#!/usr/bin/env bash
# Run inference or FASE 07 evaluation. Usage: infer.sh [inference|evaluation] <command> [options]
# The data interpreter provides tokenizers and PyArrow; PyTorch and NumPy come from the HIP
# environment. No packages are installed.
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)"
export PATH="/opt/rocm-7.2.1/bin:$PATH"
export LD_LIBRARY_PATH="/opt/rocm-7.2.1/lib:/opt/rocm/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export HSA_ENABLE_DXG_DETECTION=1
export PYTHONPATH="$root/src:$root/.venv/lib/python3.12/site-packages"
export TOKENIZERS_PARALLELISM=false
cd "$root"
module=inference
if [[ ${1:-} == inference || ${1:-} == evaluation ]]; then
    module=$1
    shift
fi
exec "$root/artifacts/.venv-data/bin/python" -m "llm_lab.$module" "$@"
