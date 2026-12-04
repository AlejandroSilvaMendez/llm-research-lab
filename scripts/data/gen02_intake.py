"""Bounded, resumable intake of reviewed GEN-02 text shards into a fresh local catalog."""

import argparse
import fcntl
import gzip
import hashlib
import json
import os
import re
import shutil
import signal
from pathlib import Path
from urllib.parse import urlsplit

from g11_transfer import Ledger, save_json
from g12_catalog import Catalog, canonical, disk_guard, frozen_exclusions
from tokenizers import Tokenizer

POLICY_ROOT = Path(__file__).resolve().parents[2]
LAB = Path.home() / "src/llm-research-lab"
ROOT = LAB / "datasets/data-engine-v2/DATASET-0003-work"
LEGACY = ROOT.parent / "DATASET-0002-work/recovery/catalog.sqlite"
HEX = re.compile(r"[a-f0-9]{64}")
SPDX = {"CC0-1.0", "CC-BY-3.0", "CC-BY-4.0", "CC-BY-SA-3.0", "CC-BY-SA-4.0"}
MAX_BODY = 256 * 1024**2
MAX_LINE = 512 * 1024


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def https(value):
    u = urlsplit(value)
    if (
        u.scheme != "https"
        or not u.hostname
        or u.username
        or u.password
        or u.port not in (None, 443)
    ):
        raise ValueError("Expected reviewed HTTPS origin")
    return u.hostname


def preflight(plan):
    if plan["dataset"] != "DATASET-0003" or plan["target"] != 1_000_000_000:
        raise ValueError("Unexpected GEN-02 dataset or target")
    if plan["milestone"] != 500_000_000 or plan["languages"] != ["en", "es"]:
        raise ValueError("Unexpected milestone or language policy")
    if not plan["shards"]:
        return "blocked_pending_manifest_and_budget"
    b = plan["budget"]
    for k in ("transfer_bytes", "working_bytes", "free_floor_bytes"):
        if type(b.get(k)) is not int or b[k] <= 0:
            raise ValueError(f"Missing positive {k}")
    if not all(HEX.fullmatch(plan[k]) for k in ("legacy_sha256", "tokenizer_sha256")):
        raise ValueError("Missing frozen prior catalog or measurement tokenizer")
    seen = set()
    for s in plan["shards"]:
        https(s["url"])
        https(s["rights_evidence"])
        if (
            s["locale"] not in plan["languages"]
            or s["license"] not in SPDX
            or not HEX.fullmatch(s["sha256"])
            or s["sha256"] in seen
            or not s["revision"]
            or not s["reviewed_by"]
            or not s["origin_hosts"]
            or not 0 < s["size"] <= MAX_BODY
            or s["max_expanded_bytes"] < s["size"]
            or s["max_expanded_bytes"] > 4 * MAX_BODY
        ):
            raise ValueError("Unreviewed, repeated or unbounded shard")
        seen.add(s["sha256"])
    if sum(s["size"] * 2 + 131072 for s in plan["shards"]) > b["transfer_bytes"]:
        raise ValueError("Manifest exceeds the cumulative transfer cap")
    return "ready_for_authorization"


def seed_protected(catalog, expected):
    if catalog.meta("previous_protected") is not None:
        if catalog.meta("previous_protected") != expected:
            raise ValueError("Prior isolation identity changed")
        return
    if sha(LEGACY) != expected:
        raise ValueError("Previous catalog fingerprint mismatch")
    frozen_exclusions(catalog, LAB)
    catalog.db.execute("ATTACH DATABASE ? AS old", (f"file:{LEGACY}?mode=ro",))
    try:
        with catalog.db:
            # Preserve fingerprints and near-duplicate sketches only. Shadow rows
            # are quarantined and cannot be counted or materialized as corpus text.
            catalog.db.execute("INSERT OR IGNORE INTO groups SELECT * FROM old.groups")
            catalog.db.execute("""
                INSERT INTO documents SELECT id,fingerprint,group_id,source,language,domain,
                    NULL,NULL,NULL,NULL,'{}',shingles,0,content_hash,'quarantined',NULL
                FROM old.documents WHERE split IN ('validation','blind','quarantined')
                """)
            catalog.db.execute("""
                INSERT OR IGNORE INTO excluded SELECT a.key FROM old.aliases a
                JOIN documents d ON d.group_id=a.group_id WHERE d.split='quarantined'
                """)
            catalog.db.execute("""
                INSERT OR IGNORE INTO bands SELECT b.* FROM old.bands b
                JOIN documents d ON d.id=b.document_id WHERE d.split='quarantined'
                """)
            catalog.set_meta("previous_protected", expected)
    finally:
        catalog.db.execute("DETACH DATABASE old")


def docs(path, shard):
    expanded = 0
    with gzip.open(path, "rb") as f:
        while raw := f.readline(MAX_LINE + 1):
            expanded += len(raw)
            if len(raw) > MAX_LINE or expanded > shard["max_expanded_bytes"]:
                raise ValueError("Compressed dataset exceeds expansion limits")
            d = json.loads(raw)
            if (
                https(d["url"]) not in shard["origin_hosts"]
                or d["license"] != shard["license"]
                or d["language"] != shard["locale"]
                or not d.get("attribution")
                or not d.get("proof")
                or not isinstance(d["proof"], list)
                or not d.get("aliases")
                or not isinstance(d["aliases"], list)
                or not all(isinstance(a, str) and a.strip() for a in d["aliases"])
                or not d.get("text")
            ):
                raise ValueError("Document provenance or license differs from reviewed shard")
            for proof in d["proof"]:
                https(proof)
            yield {
                **d,
                "source": shard["source"],
                "revision": shard["revision"],
                "proof": [*d["proof"], shard["rights_evidence"]],
                "aliases": sorted(set(d["aliases"]) | {canonical(d["url"])}),
            }


def write_status(root, catalog, ledger, state):
    rows = catalog.db.execute("""
        SELECT language,domain,count(*) AS documents,sum(tokens) AS reference_tokens
        FROM documents WHERE split='train' GROUP BY language,domain
        """)
    save_json(
        root / "status.json",
        {
            "state": state,
            "charge_metered_bytes": ledger.charged(ledger.load()),
            "train": [dict(row) for row in rows],
            "rejections": [dict(row) for row in catalog.db.execute("SELECT * FROM rejects")],
        },
    )


def work(plan, digest, root):
    b = plan["budget"]
    policy = json.loads((POLICY_ROOT / "configs/data/gen01-g12-policy.json").read_text())
    policy.update(seed="DATASET-0003/group-assignment/v1", dataset="DATASET-0003")
    tokenizer = LAB / "artifacts/train/GEN01-NIGHT/tokenizer/tokenizer.json"
    if sha(tokenizer) != plan["tokenizer_sha256"]:
        raise ValueError("Measurement tokenizer differs")
    tokenizer = Tokenizer.from_file(str(tokenizer))
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (root / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (root / "stop.request").exists():
            raise ValueError("Clear the stop request deliberately before resuming")
        if shutil.disk_usage(root).free < b["free_floor_bytes"] + b["working_bytes"]:
            raise ValueError("Insufficient free space for approved working envelope")
        catalog = Catalog(root)
        seed_protected(catalog, plan["legacy_sha256"])
        ledger = Ledger(root / "transfer", limit=b["transfer_bytes"], reserve=0)
        if catalog.meta("intake_plan") not in (None, digest):
            raise ValueError("Cannot change an active intake plan")
        catalog.set_meta("intake_plan", digest)
        footprint = disk_guard(
            root, {"min_free": b["free_floor_bytes"], "working_bytes": b["working_bytes"]}
        )
        origin_free = footprint["free_bytes"]
        working_at_start = footprint["work_logical_bytes"]
        catalog.db.commit()

        def stop():
            if (root / "stop.request").exists():
                raise InterruptedError("Stop requested")
            free = shutil.disk_usage(root).free
            if (
                free < b["free_floor_bytes"]
                or working_at_start + max(0, origin_free - free) > b["working_bytes"]
            ):
                raise OSError("Working storage envelope exhausted")

        for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            signal.signal(sig, lambda *_: (root / "stop.request").touch())
        try:
            write_status(root, catalog, ledger, "acquiring")
            pending = [s for s in plan["shards"] if catalog.meta("done:" + s["sha256"]) is None]
            while pending:
                stop()
                counts = dict(
                    catalog.db.execute(
                        "SELECT language,coalesce(sum(tokens),0) FROM documents "
                        "WHERE split='train' GROUP BY language"
                    ).fetchall()
                )
                if min(counts.get(lang, 0) for lang in plan["languages"]) >= plan["milestone"] // 2:
                    write_status(
                        root, catalog, ledger, "inventory_milestone_pending_quality_review"
                    )
                    return
                s = min(pending, key=lambda x: (counts.get(x["locale"], 0), x["size"], x["sha256"]))
                pending.remove(s)
                key = "done:" + s["sha256"]
                path = ledger.fetch(s["url"], s["size"], as_path=True, stop=stop)
                if path is None or path.stat().st_size != s["size"] or sha(path) != s["sha256"]:
                    raise ValueError("Pinned shard integrity failed")
                cursor_key = "cursor:" + s["sha256"]
                cursor = catalog.meta(cursor_key, 0)
                for i, doc in enumerate(docs(path, s), 1):
                    if i <= cursor:
                        continue
                    stop()
                    with catalog.db:
                        catalog.ingest(doc, policy)
                        catalog.set_meta(cursor_key, i)
                # Existing grouping logic resolves aliases, removes benchmark/PII,
                # quarantines conflicts, and tokenizes TRAIN only.
                catalog.split_groups(policy, tokenizer)
                with catalog.db:
                    catalog.set_meta(key, True)
                write_status(root, catalog, ledger, "acquiring")
            write_status(root, catalog, ledger, "manifest_exhausted")
        except InterruptedError:
            write_status(root, catalog, ledger, "stopped")
        except Exception:
            write_status(root, catalog, ledger, "failed")
            raise


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("plan", type=Path)
    p.add_argument("--execute-approved-sha256")
    args = p.parse_args()
    plan = json.loads(args.plan.read_text())
    state = preflight(plan)
    digest = sha(args.plan)
    print(json.dumps({"state": state, "plan_sha256": digest}, indent=2), flush=True)
    if args.execute_approved_sha256:
        if state != "ready_for_authorization" or args.execute_approved_sha256 != digest:
            raise ValueError("Exact approved manifest is required")
        work(plan, digest, ROOT)


if __name__ == "__main__":
    main()
