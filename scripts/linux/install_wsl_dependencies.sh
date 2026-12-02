#!/usr/bin/env bash
set -euo pipefail
export LC_ALL=C DEBIAN_FRONTEND=noninteractive

if [[ $# -ne 1 ]] || [[ $1 != base && $1 != rocm ]]; then
    printf 'Usage: %s base|rocm\n' "$0" >&2
    exit 2
fi

. /etc/os-release
if [[ $EUID -ne 0 || $ID != ubuntu || $VERSION_ID != 24.04 || $(uname -m) != x86_64 ]] ||
   ! grep -qi 'microsoft.*wsl2' /proc/sys/kernel/osrelease; then
    printf 'Expected root on Ubuntu 24.04 x86_64 under WSL 2\n' >&2
    exit 1
fi

apt_install() {
    local plan
    plan="$(apt-get -s --no-remove install "$@")"
    printf '%s\n' "$plan"
    if grep -Eq '^(Remv|Purg) |^Inst (amdgpu(-pro)?-dkms|linux-(image|headers|modules))' <<<"$plan"; then
        printf 'APT plan includes removals or kernel components\n' >&2
        return 1
    fi
    apt-get -y --no-remove install "$@"
}

set -x
if [[ $1 == base ]]; then
    apt-get update
    apt_install git python3.12 python3.12-venv python3-pip curl wget \
        build-essential pkg-config ca-certificates
    exit 0
fi

test -c /dev/dxg
test -r /usr/lib/wsl/lib/libdxcore.so
registration='amdgpu-install_7.2.1.70201-1_all.deb'
bridge='rocdxg-roct_1.2.0_amd64.deb'
stage=/var/cache/llm-research-lab/rocm-7.2.1
install -d -m 0755 "$stage"
cd "$stage"
curl --fail --location --retry 2 --connect-timeout 15 --max-time 180 \
    --output "$registration" \
    "https://repo.radeon.com/amdgpu-install/7.2.1/ubuntu/noble/$registration"
curl --fail --location --retry 2 --connect-timeout 15 --max-time 180 \
    --output "$bridge" \
    "https://github.com/ROCm/librocdxg/releases/download/v1.2.0/$bridge"
printf '%s  %s\n' 3ed9526719290cd8f590150dad8ea0f234fa779bea6a4c9a8449d7ae6b8cfb6e \
    "$bridge" | sha256sum -c -
apt_install "$stage/$registration"
apt-get update
packages=(rocm-hip-runtime rocminfo miopen-hip hipblas hipblaslt hipfft hiprand
          hipsolver hipsparse hipsparselt rccl rocblas rocsolver roctracer)
versions=()
apt-cache policy "${packages[@]}"
for package in "${packages[@]}"; do
    version="$(apt-cache madison "$package" | awk -F '|' '
        $3 ~ /https:\/\/repo\.radeon\.com\/rocm\/apt\/7\.2\.1 / && !found {
            gsub(/^[ \t]+|[ \t]+$/, "", $2)
            print $2
            found = 1
        }
        END { exit !found }
    ')"
    versions+=("$package=$version")
done
apt_install "${versions[@]}" "$stage/$bridge"
ldconfig
