#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$root"
exec "$root/artifacts/.venv-data/bin/python" "$root/scripts/data/g12_engine.py" "$@"
