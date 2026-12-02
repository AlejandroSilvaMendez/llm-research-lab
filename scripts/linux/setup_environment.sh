#!/usr/bin/env bash
set -euo pipefail

usage() { printf 'Usage: %s [--with-rocm-wheel]\n' "$0"; }
with_rocm=false
if [[ $# -eq 1 && $1 == --with-rocm-wheel ]]; then
    with_rocm=true
elif [[ $# -eq 1 && $1 == --help ]]; then
    usage
    exit 0
elif [[ $# -ne 0 ]]; then
    usage >&2
    exit 2
fi

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)"
. /etc/os-release
if [[ "$ID" != ubuntu || "$VERSION_ID" != 24.04 || "$(uname -m)" != x86_64 ]] ||
    ! grep -qi 'microsoft.*wsl2' /proc/sys/kernel/osrelease; then
    printf 'FAIL expected Ubuntu 24.04 x86_64 under WSL 2\n' >&2
    exit 1
fi
case "$(stat -f -c %T "$root")" in
    9p|drvfs|ntfs|fuseblk)
        printf 'FAIL clone the repository into the Linux filesystem first\n' >&2
        exit 1 ;;
esac
if [[ $(id -u) == 0 ]]; then
    printf 'FAIL run the virtual-environment setup as a regular user\n' >&2
    exit 1
fi
if [[ $(df -PB1 "$root" | awk 'NR==2 {print $4}') -lt $((20 * 1024 ** 3)) ]]; then
    printf 'FAIL less than 20 GiB free in the Linux filesystem\n' >&2
    exit 1
fi

environment="$root/.venv"
if [[ ! -e "$environment" ]]; then
    python3.12 -m venv "$environment"
fi
python="$environment/bin/python"
"$python" -c 'import sys; assert sys.prefix != sys.base_prefix and sys.version_info[:2] == (3,12)'
export PIP_REQUIRE_VIRTUALENV=true
"$python" -m pip --disable-pip-version-check install --no-cache-dir --index-url https://pypi.org/simple \
    --requirement "$root/configs/environment/base-wsl.in"
if "$with_rocm"; then
    "$root/scripts/linux/verify_rocm.sh" --runtime-only
    "$python" -m pip --disable-pip-version-check install --no-cache-dir --index-url https://pypi.org/simple \
        --requirement "$root/configs/environment/pytorch-rocm.in"
else
    printf 'NOT_RUN AMD wheel installation (enable with --with-rocm-wheel)\n'
fi
"$python" -m pip check
printf 'PASS virtual environment at %s\n' "$environment"
