#!/usr/bin/env bash
set -euo pipefail

runtime_only=false
if [[ $# -eq 1 && $1 == --runtime-only ]]; then
    runtime_only=true
elif [[ $# -ne 0 ]]; then
    printf 'Usage: %s [--runtime-only]\n' "$0" >&2
    exit 2
fi

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)"
gpu_name="${LLM_LAB_GPU_NAME:-Radeon RX 9060 XT}"
export PATH="/opt/rocm-7.2.1/bin:$PATH"
export LD_LIBRARY_PATH="/opt/rocm-7.2.1/lib:/opt/rocm/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export HSA_ENABLE_DXG_DETECTION=1

fail() { printf 'FAIL %s\n' "$*" >&2; exit 1; }
grep -qi 'microsoft.*wsl2' /proc/sys/kernel/osrelease || fail 'Expected WSL 2 kernel'
[[ -c /dev/dxg ]] || fail '/dev/dxg is missing'
[[ -r /usr/lib/wsl/lib/libdxcore.so ]] || fail 'DXCore library is missing'
[[ -r /opt/rocm/lib/librocdxg.so ]] || fail 'ROCDXG library is missing'
command -v rocminfo >/dev/null || fail 'rocminfo not found'
if ! agents="$(timeout 20s rocminfo 2>&1)"; then
    printf '%s\n' "$agents" >&2
    fail 'rocminfo could not enumerate agents'
fi
printf '%s\n' "$agents"
printf '%s\n' "$agents" | awk -v name="$gpu_name" '
    function matched() { return amd && gpu && model }
    /^Agent[[:space:]]+[0-9]+/ {
        if (matched()) found = 1
        amd = gpu = model = 0
    }
    /Vendor Name:/ && /AMD/ { amd = 1 }
    /Device Type:/ && /GPU/ { gpu = 1 }
    /Marketing Name:/ && index(tolower($0), tolower(name)) { model = 1 }
    END { exit !(found || matched()) }
' || fail "rocminfo did not identify an AMD GPU matching $gpu_name"
printf 'PASS ROCm GPU agent matches %s\n' "$gpu_name"
if command -v hipconfig >/dev/null; then
    timeout 10s hipconfig --version || fail 'hipconfig could not report a version'
else
    printf 'NOT_RUN hipconfig (development utility unavailable)\n'
fi
if "$runtime_only"; then
    printf 'NOT_RUN PyTorch verification (runtime-only mode)\n'
else
    python="${LLM_LAB_PYTHON:-$root/.venv/bin/python}"
    [[ -x "$python" ]] || fail 'Expected the laboratory virtual environment'
    exec "$python" "$root/scripts/diagnostics/verify_pytorch.py" --gpu-name "$gpu_name"
fi
