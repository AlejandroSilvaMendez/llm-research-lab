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
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

from tokenizers import Tokenizer

from .g11_extract import clean
from .g11_transfer import BudgetError, Ledger, cache_key, save_json, utc
from .g12_catalog import Catalog, canonical, disk_guard, frozen_exclusions, token_words
from .g12_flex_bulk import BulkRedirect
from .g12_sources import WIKI_RIGHTS
from .gen02_sources import (
    ELTEC_NAME,
    ELTEC_RECORD,
    arxiv_papers,
    eltec_novels,
    physical_disk,
    reuse_train,
    wikibooks_dump,
    wikimedia,
)

POLICY_ROOT = Path(__file__).resolve().parents[4]
LAB = Path.home() / "src/llm-research-lab"
ROOT = LAB / "datasets/data-engine-v2/DATASET-0003-work"
LEGACY = ROOT.parent / "DATASET-0002-work/recovery/catalog.sqlite"
HEX = re.compile(r"[a-f0-9]{64}")
SPDX = {"CC0-1.0", "CC-BY-3.0", "CC-BY-4.0", "CC-BY-SA-3.0", "CC-BY-SA-4.0"}
MAX_BODY = 768 * 1024**2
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


def shard_key(shard):
    if shard.get("format") == "wikibooks-xml-bz2":
        return "wikibooks-sha1:" + shard["sha1"]
    return shard["sha256"]


def reviewed_wikibooks(shard):
    lang = shard["locale"]
    project = f"{lang}wikibooks"
    revision = shard["revision"]
    directory = f"https://dumps.wikimedia.org/{project}/{revision}/"
    filename = f"{project}-{revision}-pages-articles.xml.bz2"
    return (
        re.fullmatch(r"[0-9]{8}", revision)
        and shard["source"] == "wikibooks-dump"
        and shard["url"] == directory + filename
        and shard["origin_path"] == filename
        and shard["archive_evidence"] == directory + "dumpstatus.json"
        and shard["origin_hosts"] == [f"{lang}.wikibooks.org"]
        and shard["license"] == "CC-BY-SA-4.0"
        and shard["rights_evidence"] == WIKI_RIGHTS
        and re.fullmatch(r"[a-f0-9]{40}", shard["sha1"])
        and re.fullmatch(r"[a-f0-9]{32}", shard["md5"])
        and shard["size"] <= shard["max_expanded_bytes"] <= 4 * MAX_BODY
    )


ARXIV_REPO = "https://huggingface.co/datasets/common-pile/arxiv_papers_filtered"
ARXIV_RIGHTS = "https://info.arxiv.org/help/license/index.html"


def reviewed_arxiv(shard):
    revision = shard["revision"]
    name = shard["origin_path"]
    return (
        re.fullmatch(r"[a-f0-9]{40}", revision)
        and re.fullmatch(r"arxiv-papers-[0-9]{4}\.json\.gz", name)
        and shard["source"] == "common-pile-arxiv"
        and shard["url"] == f"{ARXIV_REPO}/resolve/{revision}/{name}"
        and shard["locale"] == "en"
        and shard["origin_hosts"] == ["arxiv.org"]
        and shard["license"] == "CC-BY-4.0"
        and shard["rights_evidence"] == ARXIV_RIGHTS
        and shard["size"] <= shard["max_expanded_bytes"] <= 4 * MAX_BODY
    )


def verify_archive(path, shard):
    if path.stat().st_size != shard["size"]:
        raise ValueError("Pinned shard size differs")
    if shard.get("format") == "wikibooks-xml-bz2":
        with path.open("rb") as stream:
            sha1 = hashlib.file_digest(stream, "sha1").hexdigest()
            stream.seek(0)
            md5 = hashlib.file_digest(
                stream, lambda: hashlib.md5(usedforsecurity=False)
            ).hexdigest()
        if sha1 != shard["sha1"] or md5 != shard["md5"]:
            raise ValueError("Wikimedia publisher checksums differ")
    elif sha(path) != shard["sha256"]:
        raise ValueError("Pinned shard SHA-256 differs")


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
            or shard_key(s) in seen
            or not s["revision"]
            or not s["reviewed_by"]
            or not s["origin_hosts"]
            or not 0 < s["size"] <= MAX_BODY
            or s.get("format", "jsonl-gzip")
            not in {
                "jsonl-gzip",
                "wikimedia-parquet",
                "wikibooks-xml-bz2",
                "arxiv-jsonl-gzip",
                "eltec-tei-zip",
            }
            or (
                not reviewed_wikibooks(s)
                if s.get("format") == "wikibooks-xml-bz2"
                else not HEX.fullmatch(s["sha256"])
            )
            or (s.get("format") == "arxiv-jsonl-gzip" and not reviewed_arxiv(s))
            or (
                s.get("format") == "eltec-tei-zip"
                and not (
                    s["url"] == f"{ELTEC_RECORD}/files/{ELTEC_NAME}?download=1"
                    and s["source"] == "eltec-spa"
                    and s["locale"] == "es"
                    and s["origin_hosts"] == ["github.com"]
                    and s["license"] == "CC-BY-4.0"
                    and s["rights_evidence"] == ELTEC_RECORD
                    and s["revision"] == "v0.9.1"
                    and s["origin_path"] == ELTEC_NAME
                    and s["size"] <= s["max_expanded_bytes"] <= 128 * 1024**2
                )
            )
            or (
                s.get("format", "jsonl-gzip") == "jsonl-gzip"
                and not s["size"] <= s["max_expanded_bytes"] <= 4 * MAX_BODY
            )
            or (
                s.get("format") == "wikimedia-parquet"
                and (
                    https(s["url"]) != "huggingface.co"
                    or s["license"] != "CC-BY-SA-3.0"
                    or not s["url"].startswith(
                        "https://huggingface.co/datasets/wikimedia/wikipedia/resolve/"
                    )
                )
            )
        ):
            raise ValueError("Unreviewed, repeated or unbounded shard")
        seen.add(shard_key(s))
    if (
        type(plan.get("metadata_reserve_bytes")) is not int
        or not 0 <= plan["metadata_reserve_bytes"] <= b["transfer_bytes"]
    ):
        raise ValueError("Invalid metadata reserve")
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


def gzip_rows(path, shard):
    expanded = 0
    with gzip.open(path, "rb") as f:
        while raw := f.readline(MAX_LINE + 1):
            expanded += len(raw)
            if len(raw) > MAX_LINE or expanded > shard["max_expanded_bytes"]:
                raise ValueError("Compressed dataset exceeds expansion limits")
            yield json.loads(raw)


def docs(path, shard):
    for d in gzip_rows(path, shard):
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


def authorize_extension(catalog, root, plan, digest):
    prior = catalog.meta("active_manifest")
    if prior and prior["digest"] != digest:
        old = prior["plan"]
        if (
            plan.get("predecessor") != prior["digest"]
            or plan["shards"][: len(old["shards"])] != old["shards"]
            or len(plan["shards"]) <= len(old["shards"])
            or any(
                plan[k] != old[k]
                for k in (
                    "dataset",
                    "target",
                    "milestone",
                    "legacy_sha256",
                    "tokenizer_sha256",
                    "reuse",
                    "metadata_reserve_bytes",
                    "languages",
                )
            )
            or any(plan["budget"][k] < old["budget"][k] for k in old["budget"])
        ):
            raise ValueError("Tranche must append reviewed sources and preserve prior identities")
        path = root / "transfer/transfer.json"
        if path.exists():
            old_limit = old["budget"]["transfer_bytes"]
            new_limit = plan["budget"]["transfer_bytes"]
            with (root / "transfer/transfer.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                meter = json.loads(path.read_text())
                if meter["limit"] not in {old_limit, new_limit}:
                    raise ValueError("Transfer journal contradicts predecessor")
                if meter["limit"] != new_limit:
                    save_json(root / f"ledger-before-{digest[:12]}.json", meter)
                    meter["limit"] = new_limit
                    save_json(path, meter)
    with catalog.db:
        catalog.set_meta("active_manifest", {"digest": digest, "plan": plan})


def totals(catalog):
    rows = catalog.db.execute("""SELECT language,domain,count(*) documents,
       sum(tokens) reference_tokens FROM documents WHERE split='train'
       GROUP BY language,domain""").fetchall()
    counts = {
        lang: sum(x["reference_tokens"] for x in rows if x["language"] == lang)
        for lang in ("en", "es")
    }
    wiki = {
        lang: sum(
            x["reference_tokens"]
            for x in rows
            if x["language"] == lang and x["domain"] == "encyclopedia"
        )
        for lang in counts
    }
    # Largest theoretical per-language inventory at <=60% Wikipedia.
    # This capacity is an upper bound, not a selected or certified corpus.
    eligible = {lang: min(counts[lang], (counts[lang] - wiki[lang]) * 5 // 2) for lang in counts}
    return rows, counts, eligible


def write_status(root, catalog, ledger, state, **extra):
    rows, counts, eligible = totals(catalog)
    used = ledger.charged(ledger.load())
    save_json(
        root / "status.json",
        {
            "state": state,
            "pid": os.getpid(),
            "updated_utc": utc(),
            "charge_metered_bytes": used,
            "transfer_remaining_bytes": ledger.limit - used,
            "train_tokens": counts,
            "capacity_at_wiki_cap": eligible,
            "balanced_capacity_upper_bound": 2 * min(eligible.values()),
            "train": [dict(x) for x in rows],
            "reused": catalog.meta("reuse_train"),
            "rejections": [dict(r) for r in catalog.db.execute("SELECT * FROM rejects")],
            **extra,
        },
    )


def work(plan, digest, root, *, pilot=False, resume=False):
    b = plan["budget"]
    policy = json.loads((POLICY_ROOT / "configs/data/gen01-g12-policy.json").read_text())
    policy.update(seed="DATASET-0003/group-assignment/v1", dataset="DATASET-0003")
    wiki_policy = {
        **policy,
        "blocked_hosts": [host for host in policy["blocked_hosts"] if host != "wikipedia.org"],
    }
    tokenizer = LAB / "artifacts/train/GEN01-NIGHT/tokenizer/tokenizer.json"
    if sha(tokenizer) != plan["tokenizer_sha256"]:
        raise ValueError("Measurement tokenizer differs")
    tokenizer = Tokenizer.from_file(str(tokenizer))
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (root / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if resume:
            (root / "stop.request").unlink(missing_ok=True)
        if (root / "stop.request").exists():
            raise ValueError("Stop flag present; resume explicitly")
        footprint = disk_guard(
            root, {"min_free": b["free_floor_bytes"], "working_bytes": b["working_bytes"]}
        )
        host_free = physical_disk()
        initial = min(host_free, footprint["free_bytes"])
        if initial < b["free_floor_bytes"] + b["working_bytes"] - footprint["work_logical_bytes"]:
            raise ValueError("Physical or virtual disk cannot support the work envelope")
        boot_id = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        last_host = time.monotonic()
        stage_started = time.monotonic()
        metrics = []
        last_progress = time.monotonic()
        catalog = Catalog(root)
        seed_protected(catalog, plan["legacy_sha256"])
        authorize_extension(catalog, root, plan, digest)
        ledger = Ledger(
            root / "transfer", limit=b["transfer_bytes"], reserve=plan["metadata_reserve_bytes"]
        )
        ledger.opener = urllib.request.build_opener(BulkRedirect())

        stop_signal = None

        def stop():
            nonlocal host_free, last_host
            if stop_signal is not None:
                raise InterruptedError(f"Received {stop_signal}")
            if (root / "stop.request").exists():
                raise InterruptedError("Stop requested")
            if time.monotonic() - last_host >= 15:
                host_free = physical_disk()
                last_host = time.monotonic()
            free = min(host_free, shutil.disk_usage(root).free)
            if (
                free < b["free_floor_bytes"]
                or footprint["work_logical_bytes"] + max(0, initial - free) > b["working_bytes"]
            ):
                raise OSError("Physical or virtual disk reserve violated")

        def publish(state, **extra):
            write_status(
                root,
                catalog,
                ledger,
                state,
                boot_id=boot_id,
                plan_sha256=digest,
                physical_free_bytes=host_free,
                working_bytes_estimate=footprint["work_logical_bytes"]
                + max(0, initial - min(host_free, shutil.disk_usage(root).free)),
                elapsed_seconds=round(time.monotonic() - stage_started, 3),
                **extra,
            )

        def request_signal_stop(signum, _frame):
            nonlocal stop_signal
            stop_signal = signal.Signals(signum).name

        for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            signal.signal(sig, request_signal_stop)
        print(
            json.dumps(
                {
                    "event": "worker_started",
                    "pid": os.getpid(),
                    "boot_id": boot_id,
                    "plan_sha256": digest,
                    "utc": utc(),
                }
            ),
            flush=True,
        )
        try:
            publish("reusing_verified_train")
            reuse_train(catalog, plan, LAB, LEGACY, stop)
            publish("acquiring")
            pending = [s for s in plan["shards"] if catalog.meta("done:" + shard_key(s)) is None]
            if pilot:
                previous_http = LEGACY.parent.parent / "transfer/http"
                fresh = [s for s in pending if not (previous_http / cache_key(s["url"])).exists()]
                possible = {s["locale"] for s in fresh}
                if not set(plan["languages"]) <= possible:
                    raise ValueError("Pilot requires a novel remaining shard per language")
                seen = {
                    lang: min((s for s in fresh if s["locale"] == lang), key=lambda s: s["size"])
                    for lang in plan["languages"]
                }
                pending = list(seen.values())
            while pending:
                stop()
                # Check actual logical usage at each shard boundary. Reused hard links
                # share physical blocks, but still count towards the workspace envelope.
                disk_guard(
                    root, {"min_free": b["free_floor_bytes"], "working_bytes": b["working_bytes"]}
                )
                _, counts, eligible = totals(catalog)
                if not pilot and min(eligible.values()) >= plan["milestone"] // 2:
                    publish("inventory_milestone_pending_quality_review")
                    return
                s = min(
                    pending,
                    key=lambda x: (
                        counts[x["locale"]]
                        if x.get("format") == "wikimedia-parquet"
                        else eligible[x["locale"]],
                        counts[x["locale"]],
                        x["size"],
                        shard_key(x),
                    ),
                )
                pending.remove(s)
                key = "done:" + shard_key(s)
                started = time.monotonic()
                old_charge = ledger.charged(ledger.load())
                publish("downloading", shard=s.get("origin_path", shard_key(s)))
                old_cache = LEGACY.parent.parent / "transfer/http" / cache_key(s["url"])
                if s.get("format") == "wikimedia-parquet" and old_cache.is_file():
                    # Immutable legacy cache, verified below against the same pinned object.
                    path = old_cache
                else:
                    path = ledger.fetch(
                        s["url"], s["size"], as_path=True, stop=stop, deadline_seconds=900
                    )
                download = time.monotonic() - started
                if path is None:
                    if pilot:
                        raise ValueError("Pilot download failed")
                    with catalog.db:
                        catalog.set_meta(key, "unavailable")
                    publish("source_unavailable")
                    continue
                verify_archive(path, s)
                cursor_key = "cursor:" + shard_key(s)
                cursor = catalog.meta(cursor_key, 0)
                scanned = admitted = 0
                exhausted = True
                format_name = s.get("format", "jsonl-gzip")
                adapter = {
                    "wikimedia-parquet": wikimedia,
                    "wikibooks-xml-bz2": wikibooks_dump,
                    "arxiv-jsonl-gzip": lambda p, shard: arxiv_papers(gzip_rows(p, shard), shard),
                    "eltec-tei-zip": eltec_novels,
                    "jsonl-gzip": docs,
                }[format_name]
                records = adapter(path, s)
                publish("processing", shard=s.get("origin_path", shard_key(s)))
                for i, doc in enumerate(records, 1):
                    if i <= cursor:
                        continue
                    stop()
                    with catalog.db:
                        ok = catalog.ingest(
                            doc, wiki_policy if s.get("format") == "wikimedia-parquet" else policy
                        )
                        if ok and format_name != "jsonl-gzip":
                            # The archives lack complete EN/ES equivalence metadata.
                            # Admit only in TRAIN; conflicts are quarantined below.
                            fingerprint = hashlib.sha256(
                                " ".join(token_words(clean(doc["text"]))).encode()
                            ).hexdigest()
                            catalog.db.execute(
                                "UPDATE documents SET split='train' WHERE fingerprint=?",
                                (fingerprint,),
                            )
                        catalog.set_meta(cursor_key, i)
                    admitted += int(ok)
                    scanned += 1
                    if time.monotonic() - last_progress > 30:
                        publish(
                            "processing",
                            shard=s.get("origin_path", shard_key(s)),
                            current_row=i,
                            admitted_current_shard=admitted,
                        )
                        last_progress = time.monotonic()
                    if pilot and scanned >= 1024:
                        exhausted = False
                        break
                catalog.split_groups(policy, tokenizer)
                with catalog.db:
                    if exhausted:
                        catalog.set_meta(key, True)
                _, after, _ = totals(catalog)
                metrics.append(
                    {
                        "locale": s["locale"],
                        "shard": s.get("origin_path", shard_key(s)),
                        "body_bytes": s["size"],
                        "download_seconds": round(download, 3),
                        "metered_delta": ledger.charged(ledger.load()) - old_charge,
                        "scanned": scanned,
                        "admitted_before_group_reconciliation": admitted,
                        "train_token_delta": after[s["locale"]] - counts[s["locale"]],
                        "total_seconds": round(time.monotonic() - started, 3),
                    }
                )
                publish("acquiring", recent=metrics[-1])
                save_json(
                    root / ("pilot.json" if pilot else "last-shards.json"),
                    metrics if pilot else metrics[-12:],
                )
            if pilot:
                if len(metrics) != 2 or any(m["train_token_delta"] < 10000 for m in metrics):
                    raise ValueError("Pilot did not add at least 10,000 TRAIN tokens per language")
                publish("pilot_passed", pilot=metrics)
            else:
                publish("manifest_exhausted")
        except InterruptedError as error:
            # Reconcile splits before publishing a clean stop.
            catalog.split_groups(policy, tokenizer)
            publish("stopped", reason=str(error))
            print(
                json.dumps(
                    {
                        "event": "worker_stopped",
                        "pid": os.getpid(),
                        "reason": str(error),
                        "utc": utc(),
                    }
                ),
                flush=True,
            )
        except BudgetError as error:
            publish("budget_exhausted", reason=str(error))
        except Exception as error:
            publish("failed", reason=str(error))
            raise


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("plan", type=Path)
    p.add_argument("--execute-approved-sha256")
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--detach", action="store_true")
    args = p.parse_args()
    plan = json.loads(args.plan.read_text())
    state = preflight(plan)
    digest = sha(args.plan)
    print(json.dumps({"state": state, "plan_sha256": digest}, indent=2), flush=True)
    if args.execute_approved_sha256:
        if state != "ready_for_authorization" or args.execute_approved_sha256 != digest:
            raise ValueError("Exact approved manifest is required")
        if args.detach:
            ROOT.mkdir(mode=0o700, parents=True, exist_ok=True)
            with (ROOT / "worker.log").open("ab") as log:
                child = subprocess.Popen(
                    [sys.executable, __file__, *(x for x in sys.argv[1:] if x != "--detach")],
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            print(json.dumps({"pid": child.pid}), flush=True)
            time.sleep(0.4)
            if child.poll() is not None:
                raise SystemExit(child.returncode)
        else:
            work(plan, digest, ROOT, pilot=args.pilot, resume=args.resume)


if __name__ == "__main__":
    main()
