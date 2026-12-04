"""Take a verified SQLite and ledger backup after the approved tranche ends naturally."""

import argparse
import fcntl
import json
import os
import shutil
import sqlite3
import time
from contextlib import closing
from pathlib import Path

from llm_lab.data.v2.g11_transfer import save_json
from llm_lab.data.v2.g12_catalog import disk_guard
from llm_lab.data.v2.gen02_intake import ROOT, sha
from llm_lab.data.v2.gen02_sources import physical_disk

FINAL_STATES = {"manifest_exhausted", "inventory_milestone_pending_quality_review"}
ACTIVE_STATES = {
    "reusing_verified_train",
    "acquiring",
    "downloading",
    "processing",
    "source_unavailable",
}


def capture(output, digest, status):
    # This is an immutable backup. The active catalog and existing corpus blobs are untouched.
    catalog = ROOT / "catalog.sqlite"
    transfer = ROOT / "transfer" / "transfer.json"
    with closing(sqlite3.connect(f"{catalog.resolve().as_uri()}?mode=ro", uri=True)) as source:
        (row,) = source.execute("SELECT value FROM meta WHERE key = 'active_manifest'").fetchone()
        manifest = json.loads(row)
        if manifest["digest"] != digest or status.get("plan_sha256") != digest:
            raise ValueError("Natural closure belongs to a different manifest")
        budget = manifest["plan"]["budget"]
        footprint = disk_guard(
            ROOT, {"min_free": budget["free_floor_bytes"], "working_bytes": budget["working_bytes"]}
        )
        staged_size = catalog.stat().st_size + transfer.stat().st_size + 64 * 1024**2
        available = min(footprint["free_bytes"], physical_disk())
        if (
            available - staged_size < budget["free_floor_bytes"]
            or footprint["work_logical_bytes"] + staged_size > budget["working_bytes"]
        ):
            raise ValueError("The verified backup would exceed the disk envelope")
        staging = output / "catalog.partial.sqlite"
        with closing(sqlite3.connect(staging)) as copy:
            source.backup(copy)
            if copy.execute("PRAGMA quick_check").fetchall() != [("ok",)]:
                raise ValueError("SQLite backup failed quick_check")
            cursors = copy.execute(
                "SELECT key, value FROM meta WHERE key LIKE 'cursor:%' OR key LIKE 'done:%'"
                " ORDER BY key"
            ).fetchall()
        staging.replace(output / "catalog.sqlite")
    shutil.copyfile(transfer, output / "transfer.json")
    save_json(
        output / "receipt.json",
        {
            "state": "verified_backup",
            "manifest_sha256": digest,
            "catalog_sha256": sha(output / "catalog.sqlite"),
            "ledger_sha256": sha(output / "transfer.json"),
            "cursors": cursors,
            "closure": status["state"],
            "source_status_utc": status["updated_utc"],
        },
    )


def wait(output, digest):
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    save_json(output / "state.json", {"state": "waiting_for_natural_closure"})
    try:
        while True:
            with (ROOT / "worker.lock").open("rb") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    pass
                else:
                    status = json.loads((ROOT / "status.json").read_text())
                    if status["state"] not in FINAL_STATES:
                        why = (
                            "interrupted_without_final_status"
                            if status["state"] in ACTIVE_STATES
                            else status["state"]
                        )
                        raise ValueError(f"Worker did not close naturally: {why}")
                    capture(output, digest, status)
                    save_json(output / "state.json", {"state": "verified_backup"})
                    return
            time.sleep(30)
    except Exception as error:
        save_json(output / "state.json", {"state": "blocked", "reason": str(error)})
        raise


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--manifest-sha256", required=True)
    args = cli.parse_args()
    wait(args.output, args.manifest_sha256)
