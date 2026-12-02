#!/usr/bin/env bash
set -u

failure=0
check() {
    local name=$1
    shift
    printf '\n[%s]\n' "$name"
    if "$@"; then
        printf 'PASS %s\n' "$name"
    else
        printf 'FAIL %s\n' "$name" >&2
        failure=1
    fi
}

ubuntu_noble() {
    . /etc/os-release
    [[ "$ID" == ubuntu && "$VERSION_ID" == 24.04 ]]
}
wsl_kernel() { grep -qi 'microsoft.*wsl2' /proc/sys/kernel/osrelease; }
python_version() { python3.12 -c 'import sys; assert sys.version_info[:2] == (3, 12)'; }
required_tools() {
    local tool missing=0
    for tool in git curl wget apt-get gcc g++ make pkg-config timeout; do
        command -v "$tool" || { printf 'Missing: %s\n' "$tool" >&2; missing=1; }
    done
    return "$missing"
}

check ubuntu_24_04 ubuntu_noble
check wsl2_kernel wsl_kernel
check tools required_tools
check python python_version
check venv python3.12 -c 'import ensurepip, venv'
check package_manager apt-cache policy
check internet curl -fsSI --connect-timeout 5 --max-time 15 https://archive.ubuntu.com/ubuntu/
check windows_interop cmd.exe /d /c ver
check gpu_bridge test -c /dev/dxg
check dxcore test -r /usr/lib/wsl/lib/libdxcore.so
if ! command -v cmake >/dev/null; then
    printf 'NOT_RUN cmake (optional for builds from source)\n'
fi
exit "$failure"
