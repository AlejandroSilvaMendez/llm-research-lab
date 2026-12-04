#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")/../.." && pwd)"
exec "$root/artifacts/.venv-data/bin/python" "$root/scripts/data/g12_flex.py" "$@"
