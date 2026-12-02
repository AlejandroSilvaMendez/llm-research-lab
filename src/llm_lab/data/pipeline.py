"""Data Engine orchestration and restartable publication."""

import fcntl
import json
import logging
import os
import platform
import re
import resource
import shutil
import subprocess
import time
import uuid
from collections import Counter
from contextlib import closing, contextmanager
from datetime import UTC, datetime

import pyarrow

from .acquisition import (
    disk_used,
    fetch,
    guard_storage,
    read_json,
    registry,
    sha256,
    transfer_bytes,
    write_json,
)
from .catalog import dataset_totals, make_catalog, process_shard, stable_seed
from .document import VERSION, digest
from .storage import validate, write_card, write_corpus

LOG = logging.getLogger(__name__)


def utc_now():
    return datetime.now(UTC).isoformat()


def git(args):
    return subprocess.check_output(["git", *args], text=True).strip()


def load_config(path, pilot):
    config = read_json(path)
    if pilot:
        config["dataset_id"] = "EXP-DATA-002"
        config["target_bytes_per_language"] = 4_000_000
        config["minimum_bytes"] = 5_000_000
        seen = set()
        for source in config["sources"]:
            selected = []
            for shard in source["shards"]:
                if shard["language"] not in seen:
                    seen.add(shard["language"])
                    selected.append(shard)
            source["shards"] = selected
    check_config(config)
    return config


def check_config(config):
    if not re.fullmatch(r"[A-Z0-9][A-Z0-9-]{0,47}", config["dataset_id"]):
        raise ValueError("Invalid dataset identifier")
    ceilings = {
        "transfer_limit_bytes": 2_000_000_000,
        "storage_limit_bytes": 5_000_000_000,
        "target_bytes_per_language": 125_000_000,
        "batch_rows": 256,
        "output_shard_rows": 2000,
        "max_documents_per_shard": 1_000_000,
        "retries": 4,
    }
    for key, maximum in ceilings.items():
        if (
            type(config[key]) is not int
            or not (0 if key == "retries" else 1) <= config[key] <= maximum
        ):
            raise ValueError(f"Invalid configuration value for {key}")
    if not 0 < config["minimum_bytes"] <= config["target_bytes_per_language"] * 2:
        raise ValueError("Invalid minimum size")
    if config["weights"] != [90, 5, 5]:
        raise ValueError("Expected a 90/5/5 train/validation/test policy")
    filters = config["filters"]
    if not 0 < filters["min_bytes"] <= filters["max_bytes"] <= 131072:
        raise ValueError("Invalid document byte limits")
    if not 4 <= filters["near_sketch_size"] <= 64 or filters["min_language_hits"] < 1:
        raise ValueError("Invalid language/deduplication settings")
    for name in (
        "min_language_share",
        "min_letters_fraction",
        "max_repeated_line_share",
        "near_similarity",
        "near_length_ratio",
    ):
        if not 0 < filters[name] <= 1:
            raise ValueError(f"Invalid ratio: {name}")

    sources = list(registry(config))
    if {entry["language"] for entry in sources} != {"en", "es"}:
        raise ValueError("Both Spanish and English source shards are required")
    if len({entry["sha256"] for entry in sources}) != len(sources):
        raise ValueError("Source shard occurs more than once")
    if sum(item["size"] for item in sources) > config["transfer_limit_bytes"]:
        raise ValueError("Planned input files exceed the transfer limit")


@contextmanager
def engine_lock(root):
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".engine.lock").open("a", encoding="ascii") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def preflight(root, config):
    mount = shutil.disk_usage(root)
    if mount.free < config["storage_limit_bytes"]:
        raise ValueError("Insufficient Linux disk space for the configured storage budget")
    if os.path.ismount("/mnt/c") and shutil.disk_usage("/mnt/c").free < 50_000_000_000:
        raise ValueError("Windows host free space is below the 50 GB threshold")
    guard_storage(root, config["storage_limit_bytes"])


def notify_resource_limits():
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    if peak > 1_500_000_000:
        raise ValueError("Observed RSS exceeded the 1.5 GB processing limit")
    return peak


def build(root, config, *, resume=False):
    final = root / config["dataset_id"]
    work = root / "work" / config["dataset_id"]
    database = work / "staging.sqlite3"
    checkpoint = work / "run.json"
    with engine_lock(root):
        if final.exists():
            raise ValueError("Published dataset already exists")
        preflight(root, config)
        sources = sorted(
            registry(config),
            key=lambda item: stable_seed(config["seed"], item["sha256"]),
        )
        identity = digest(json.dumps(config, sort_keys=True))
        commit = git(["rev-parse", "HEAD"])
        dirty = bool(git(["status", "--porcelain", "--untracked-files=normal"]))
        if resume:
            state = read_json(checkpoint)
            if state["config_sha256"] != identity or state["git_commit"] != commit:
                raise ValueError("Cannot resume with a changed configuration or Git commit")
            if state["working_tree_dirty"] or dirty:
                raise ValueError("Resume requires identical clean code")
        else:
            work.mkdir(parents=True, exist_ok=False)
            state = {
                "run_id": uuid.uuid4().hex,
                "started": utc_now(),
                "config_sha256": identity,
                "git_commit": commit,
                "working_tree_dirty": dirty,
                "transfer_at_start": transfer_bytes(root),
                "elapsed_seconds": 0.0,
            }
            write_json(checkpoint, state)
        started = time.monotonic()
        try:
            with closing(make_catalog(database)) as db:
                counts = Counter(source["language"] for source in sources)
                for source in sources:
                    notify_resource_limits()
                    path = fetch(root, source, config)
                    quota = config["target_bytes_per_language"] // counts[source["language"]]
                    retrieved = datetime.fromtimestamp(path.stat().st_mtime, UTC).isoformat()
                    process_shard(db, path, source, config, {"started": retrieved}, quota, root)
                    notify_resource_limits()
                by_language, progress = dataset_totals(db)
                if (
                    sum(item["clean_bytes"] for item in by_language.values())
                    < config["minimum_bytes"]
                ):
                    raise ValueError("Minimum corpus size not met; staging retained")
                target = work / "publication"
                target.mkdir(exist_ok=True)
                shards, logical, stats = write_corpus(db, target, by_language, config, root)
            acquisition = Counter()
            for entry in progress.values():
                acquisition.update(entry["rejected"])
            stats.update(
                {
                    "raw_bytes_processed": sum(entry["raw_bytes"] for entry in progress.values()),
                    "acquired_documents": sum(entry["acquired"] for entry in progress.values()),
                    "rejected_documents": sum(acquisition.values()),
                    "rejection_reasons": dict(acquisition),
                    "source_progress": progress,
                }
            )
            write_json(target / "statistics.json", stats)
            write_json(target / "sources.json", config["sources"])
            write_card(target / "dataset_card.md", config["dataset_id"], stats)
            manifest = {
                **state,
                "dataset_id": config["dataset_id"],
                "schema_version": 1,
                "processing_version": VERSION,
                "config": config,
                "seed": config["seed"],
                "python_version": platform.python_version(),
                "pyarrow_version": pyarrow.__version__,
                "sqlite_version": __import__("sqlite3").sqlite_version,
                "processing_order": [source["sha256"] for source in sources],
                "logical_sha256": logical,
                "shards": shards,
                "statistics_sha256": sha256(target / "statistics.json"),
                "sources_sha256": sha256(target / "sources.json"),
                "finished": utc_now(),
                "resources": {
                    "elapsed_seconds": round(
                        state["elapsed_seconds"] + time.monotonic() - started, 3
                    ),
                    "peak_rss_bytes": notify_resource_limits(),
                    "storage_bytes_with_staging": disk_used(root),
                    "response_body_bytes_this_run": transfer_bytes(root)
                    - state["transfer_at_start"],
                    "response_body_bytes_cumulative": transfer_bytes(root),
                    "largest_input_batch_rows": config["batch_rows"],
                },
            }
            write_json(target / "manifest.json", manifest)
            result = validate(target)
            target.rename(final)
            database.unlink()  # Only the now-redundant staging database owned by this run.
            LOG.info("Published %s", final)
            return result
        except BaseException:
            state["elapsed_seconds"] += time.monotonic() - started
            write_json(checkpoint, state)
            raise
