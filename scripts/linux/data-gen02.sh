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

root=Path(sys.argv[1])
status=root/"status.json"
if not status.exists():
    print('{"state":"not_started","worker_active":false}')
    sys.exit()
info=json.loads(status.read_text())
with (root/"worker.lock").open("rb") as lock:
    try:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        info["worker_active"]=True
    else:
        info["worker_active"]=False
if not info["worker_active"] and info["state"] in {
    "reusing_verified_train","acquiring","downloading","processing","source_unavailable"
}:
    info["state"]="interrupted_checkpoint_available"
print(json.dumps(info,ensure_ascii=False,indent=2))
PY
    ;;
  stop)
    test -f "$work/worker.lock"
    touch -- "$work/stop.request"
    ;;
  resume)
    if [[ $# == 1 ]]; then
      plan="$repo/configs/data/gen02-intake.json"
      digest="$("$python" - "$work/catalog.sqlite" <<'PY'
import json,sqlite3,sys
with sqlite3.connect(f"file:{sys.argv[1]}?mode=ro",uri=True) as db:
    value,=db.execute("SELECT value FROM meta WHERE key='active_manifest'").fetchone()
print(json.loads(value)["digest"])
PY
)"
    elif [[ $# == 3 ]]; then
      plan="$2"
      digest="$3"
    else
      printf '%s\n' 'Usage: data-gen02.sh resume [reviewed-manifest exact-approved-sha256]' >&2
      exit 2
    fi
    exec "$python" "$repo/scripts/data/gen02_intake.py" "$plan" \
      --execute-approved-sha256 "$digest" --resume --detach
    ;;
  *)
    printf '%s\n' 'Usage: data-gen02.sh {status|stop|resume}' >&2
    exit 2
    ;;
esac
