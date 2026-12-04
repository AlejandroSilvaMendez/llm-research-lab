#!/usr/bin/env bash
# Manage the local DATASET-0003 worker without modifying pending manifests.
set -euo pipefail
repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)"
lab="$HOME/src/llm-research-lab"
work="$lab/datasets/data-engine-v2/DATASET-0003-work"
python="$lab/artifacts/.venv-data/bin/python"
case "${1:-status}" in
  status)
    "$python" - "$work" <<'PY'
import fcntl
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
status = root / "status.json"
if not status.exists():
    print('{"state":"not_started","worker_active":false}')
    sys.exit()
with (root / "worker.lock").open("rb") as lock:
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        active = True
    else:
        active = False
    info = json.loads(status.read_text())
info["worker_active"] = active
if not active:
    if info.get("pid") is not None:
        info["last_worker_pid"] = info.pop("pid")
    if info["state"] in {
        "reusing_verified_train", "acquiring", "downloading", "processing", "source_unavailable"
    }:
        info["state"] = "interrupted_checkpoint_available"
print(json.dumps(info, ensure_ascii=False, indent=2))
PY
    ;;
  stop)
    test -f "$work/worker.lock"
    touch -- "$work/stop.request"
    ;;
  resume|foreground)
    if [[ $# == 1 ]]; then
      read -r plan digest < <("$python" - "$work/catalog.sqlite" "$repo/configs/data" <<'PY'
import hashlib, json, sqlite3, sys
from pathlib import Path

with sqlite3.connect(f"file:{sys.argv[1]}?mode=ro", uri=True) as db:
    value, = db.execute("SELECT value FROM meta WHERE key='active_manifest'").fetchone()
digest = json.loads(value)["digest"]
for path in Path(sys.argv[2]).glob("gen02-intake*.json"):
    if hashlib.sha256(path.read_bytes()).hexdigest() == digest:
        print(path, digest)
        break
else:
    sys.exit("The registered manifest was not found in this checkout")
PY
)
    elif [[ $# == 3 ]]; then
      plan="$2"
      digest="$3"
    else
      printf '%s\n' 'Usage: data-gen02.sh {resume|foreground} [reviewed-manifest exact-approved-sha256]' >&2
      exit 2
    fi
    args=("$repo/scripts/data/gen02_intake.py" "$plan" --execute-approved-sha256 "$digest" --resume)
    if [[ "$1" == foreground ]]; then
      umask 077
      mkdir -p -- "$work"
      exec "$python" "${args[@]}" >>"$work/worker.log" 2>&1
    fi
    exec "$python" "${args[@]}" --detach
    ;;
  *)
    printf '%s\n' 'Usage: data-gen02.sh {status|stop|resume|foreground}' >&2
    exit 2
    ;;
esac
