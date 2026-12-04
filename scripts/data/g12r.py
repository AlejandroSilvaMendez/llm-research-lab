"""Versioned G1.2r migration and CPU-only adaptive acquisition."""

import argparse
import errno
import fcntl
import json
import os
import re
import shutil
import signal
import sqlite3
import subprocess
import sys
import time
import urllib.parse
from collections import defaultdict
from pathlib import Path

from g11_extract import CC_BY_SA
from g11_measure import TOKENIZER, TOKENIZER_SHA, sha_file
from g11_transfer import BudgetError, Ledger, cache_key, digest, save_json, utc
from g12_catalog import Catalog, disk_guard, sync_directory
from g12_engine import (
    DOC_LEDGER,
    PLAN_FILE,
    POLICY_FILE,
    REPO,
    ROOT,
    StopRequested,
    Worker,
    read_json,
)
from g12r_select import evaluate, exhausted_cells, limited_journal_capacity, project_acquisition
from g12r_sources import page
from tokenizers import Tokenizer

SETTINGS = REPO / "configs/data/gen01-g12r.json"
ORIGINAL_REPORT = REPO / "docs/reports/data/g1.2-results.json"
CONTINUE = {"waiting", "acquiring", "assigning"}
EXTRA_HOSTS = frozenset(
    {
        "en.wikipedia.org",
        "es.wikipedia.org",
        "www.scielo.cl",
        "www.scielo.org.co",
    }
)
ARCHIVE_FILES = ("g12r.py", "g12r_select.py", "g12r_sources.py", "g12_catalog.py")


class RecoveryCatalog(Catalog):
    def split_groups(self, policy, tokenizer):
        super().split_groups(policy, tokenizer)
        for (identity,) in self.db.execute("SELECT id FROM documents WHERE split='blind'"):
            staged = self.blobs / identity
            sealed = self.sealed / identity
            if staged.exists():
                staged.rename(sealed)
            sealed.chmod(0o400)
        sync_directory(self.sealed)
        sync_directory(self.blobs)

    def validate_candidate(self, doc, policy):
        reason = super().validate_candidate(doc, policy)
        host = urllib.parse.urlsplit(doc["url"]).hostname
        if host in {"es.wikipedia.org", "en.wikipedia.org"} and (
            doc["source"] != "wikipedia"
            or doc["license"] != CC_BY_SA
            or not re.fullmatch(r"\d+", doc["revision"])
            or not doc.get("requested_origin_keys")
        ):
            return "wikipedia_proof_required"
        return reason


def inherited_policy(policy, settings):
    # Keep original quota, cap, exclusions and split ratios. Change only the approved fields.
    clone = dict(policy)
    clone["seed"] = settings["new_group_assignment_seed"]
    clone["blocked_hosts"] = [x for x in policy["blocked_hosts"] if x != "wikipedia.org"]
    clone["deferred_benchmarks"] = settings["external_benchmarks_deferred"]
    return clone


def migrate(base, inputs, new):
    settings, policy, original = inputs
    new.mkdir(exist_ok=True, parents=True, mode=0o700)
    backup = new / "original"
    backup.mkdir(exist_ok=True, mode=0o700)
    info_path = new / "migration.json"
    journal = base / "transfer" / "transfer.json"
    ledger = Ledger(
        base / "transfer",
        limit=policy["budgets"]["acquisition"],
        reserve=policy["budgets"]["documentation"],
    )
    if info_path.exists():
        info = read_json(info_path)
        expected = {
            "policy_sha256": sha_file(POLICY_FILE),
            "legacy_plan_sha256": sha_file(PLAN_FILE),
            "registry_sha256": sha_file(SETTINGS),
        }
        if any(info[name] != value for name, value in expected.items()):
            raise ValueError("Recovery policy/registry changed on resume")
        for key in ("catalog.sqlite", "transfer.json", "manifest.local.json"):
            if sha_file(backup / key) != info["backup_sha256"][key]:
                raise ValueError(f"Legacy migration backup checksum mismatch: {key}")
        archived = read_json(backup / "transfer.json")
        current = ledger.load()
        if current["attempts"][: len(archived["attempts"])] != archived["attempts"]:
            raise ValueError("Transfer history before migration is not an append-only prefix")
        if not (base / "recovery-active.json").is_file():
            save_json(base / "recovery-active.json", {"version": settings["schema"]})
        return info
    report = read_json(base / "report.json")
    legacy = base / "snapshots" / report["snapshot"]
    manifest = Catalog.verify_snapshot(legacy)
    if manifest["logical_sha256"] != settings["base_snapshot"]:
        raise ValueError("Unexpected G1.2 baseline snapshot")
    if manifest["logical_sha256"] != original["logical_sha256"]:
        raise ValueError("Local baseline differs from published G1.2 evidence")
    if Ledger.charged(ledger.load()) != settings["base_acquisition"]:
        raise ValueError("Unexpected G1.2 cumulative acquisition charge")
    for source, label in (
        (POLICY_FILE, "policy.json"),
        (PLAN_FILE, "plan.json"),
        (journal, "transfer.json"),
        (legacy / "manifest.local.json", "manifest.local.json"),
    ):
        shutil.copy2(source, backup / label)
    with sqlite3.connect(f"file:{base / 'catalog.sqlite'}?mode=ro", uri=True) as src:
        with sqlite3.connect(backup / "catalog.sqlite") as saved:
            src.backup(saved)
    with sqlite3.connect(backup / "catalog.sqlite") as saved:
        with sqlite3.connect(new / "catalog.sqlite") as target:
            saved.backup(target)
    catalog = RecoveryCatalog(new)
    for item in catalog.db.execute("SELECT id,split,content_hash FROM documents ORDER BY id"):
        slot = "sealed-blobs" if item["split"] == "blind" else "blobs"
        legacy_file = base / slot / item["id"]
        dest = new / slot / item["id"]
        if sha_file(legacy_file) != item["content_hash"]:
            raise ValueError("Baseline content checksum mismatch")
        if dest.exists():
            if sha_file(dest) != item["content_hash"]:
                raise ValueError("Interrupted migration encountered inconsistent existing content")
        else:
            os.link(legacy_file, dest)
    catalog.db.close()
    info = {
        "version": settings["schema"],
        "technical_decision": settings["technical_decision"],
        "authorization": settings["authorization"],
        "legacy_snapshot": manifest["logical_sha256"],
        "policy_sha256": sha_file(POLICY_FILE),
        "legacy_plan_sha256": sha_file(PLAN_FILE),
        "registry_sha256": sha_file(SETTINGS),
        "backup_sha256": {f.name: sha_file(f) for f in backup.iterdir() if f.is_file()},
        "legacy_documents": len(manifest["files"]),
        "first_assignment_policy": settings["new_group_assignment_seed"],
    }
    save_json(info_path, info)
    save_json(base / "recovery-active.json", {"version": settings["schema"]})
    return info


def route_queue(registry, state, demand):
    """Deficit-aware fair sweeps. A ready provider is never removed for transitory imbalance."""
    lanes = defaultdict(list)
    for lane in registry:
        row = state[lane["id"]]
        cell = lane["language"], lane["domain"]
        if cell in demand and not row["closed"]:
            lanes[cell].append(lane)
    ranked_cells = sorted(
        lanes, key=lambda cell: (-demand[cell] * (1.18 if cell[0] == "es" else 1), cell)
    )
    for cell in ranked_cells:
        choices = sorted(lanes[cell], key=lambda lane: (state[lane["id"]]["pages"], lane["id"]))
        # Explore Spanish science and education faster while keeping other cells in the sweep.
        width = {("es", "science"): 3, ("es", "education"): 2}.get(cell, 1)
        yield from choices[:width]


class Recovery(Worker):
    def __init__(
        self,
        base,
        settings,
        policy,
        prior,
        migration,
        *,
        repair=False,
        build_namespace="recovery_build",
    ):
        self.settings = settings
        self.base = base
        self.root = base / "recovery"
        self.policy = inherited_policy(policy, settings)
        self.budget = policy["budgets"]
        self.plan = settings["route_registry"]
        self.prior = prior
        self.ledger = Ledger(
            base / "transfer",
            limit=self.budget["acquisition"],
            reserve=self.budget["documentation"],
        )
        self.catalog = RecoveryCatalog(self.root)
        self.tokenizer = Tokenizer.from_file(str(TOKENIZER))
        self.active_cap = self.policy["milestones"][0]["cap"]
        self.stop_signal = None
        self.robots = {}
        self.host_next = {}
        self.pilot_cache = {
            a.get("cache_key", cache_key(a["url"])): a["sha256"]
            for a in prior["attempts"]
            if a["status"] == "ok"
        }
        self.initial = migration
        with sqlite3.connect(
            f"file:{self.root / 'original/catalog.sqlite'}?mode=ro", uri=True
        ) as old_catalog:
            self.original_train = {
                (lang, domain): tokens
                for lang, domain, tokens in old_catalog.execute(
                    "SELECT language,domain,sum(tokens) FROM documents"
                    " WHERE split='train' GROUP BY language,domain"
                )
            }
        self.layout = digest(json.dumps(migration, sort_keys=True).encode())
        self.catalog.db.executescript("""
          CREATE TABLE IF NOT EXISTS adaptive_routes (
            id TEXT PRIMARY KEY, value TEXT NOT NULL
          );
          CREATE TABLE IF NOT EXISTS acquired_origins (
            key TEXT PRIMARY KEY
          ) WITHOUT ROWID;
          CREATE TABLE IF NOT EXISTS adaptive_events (
            seq INTEGER PRIMARY KEY, route TEXT NOT NULL, outcome TEXT NOT NULL,
            admitted INTEGER NOT NULL, charged INTEGER NOT NULL, next_cursor_hash TEXT
          );
        """)
        with self.catalog.db:
            for lane in self.plan:
                self.catalog.db.execute(
                    "INSERT OR IGNORE INTO adaptive_routes VALUES (?,?)",
                    (
                        lane["id"],
                        json.dumps(
                            {"cursor": None, "pages": 0, "stale": 0, "closed": None, "accepted": 0}
                        ),
                    ),
                )
            if not self.catalog.meta("recovery_origin_indexed"):
                for row in self.catalog.db.execute("SELECT info FROM documents"):
                    doc = json.loads(row[0])
                    direct = [
                        k
                        for k in doc["aliases"]
                        if k.startswith(
                            (
                                "doi:",
                                "wiki-id:",
                                "scielo-pid:",
                                "law:",
                                "origin:",
                            )
                        )
                        or ("." in k.split("/")[0] and "://" not in k)
                    ]
                    self.catalog.db.executemany(
                        "INSERT OR IGNORE INTO acquired_origins VALUES (?)", ((x,) for x in direct)
                    )
                self.catalog.set_meta("recovery_origin_indexed", True)
        self.build_hashes = {x: sha_file(Path(__file__).with_name(x)) for x in ARCHIVE_FILES}
        old = self.catalog.meta(build_namespace)
        if old is not None and old != self.build_hashes:
            if not repair:
                raise ValueError("Recovery implementation hash changed after preflight")
            with self.catalog.db:
                log = self.catalog.meta("recovery_build_history", [])
                first = not log
                self.catalog.set_meta(
                    "recovery_build_history",
                    [
                        *log,
                        {
                            "previous": old,
                            "replacement": self.build_hashes,
                            "utc": utc(),
                            "reason": (
                                "Wikipedia catalog cursor repair"
                                if first
                                else {
                                    1: "normalized journal identities and infeasible-cell stop",
                                    2: "BOE raw-row pagination repair",
                                    3: "restore journal diversity and seal assigned blind files",
                                    4: "retain documented scientific author identity",
                                    5: "prioritize diverse Spanish science and education routes",
                                    6: "record repeated optimistic budget projections",
                                    7: "prove a binding journal concentration deficit",
                                }.get(len(log), "recorded implementation repair")
                            ),
                        },
                    ],
                )
                if first:
                    for lane in self.plan:
                        if lane["kind"] == "wiki":
                            previous = self.routes()[lane["id"]]
                            previous.update(cursor=None, closed=None, stale=0)
                            self.catalog.db.execute(
                                "UPDATE adaptive_routes SET value=? WHERE id=?",
                                (json.dumps(previous), lane["id"]),
                            )
                elif len(log) == 2:
                    previous = self.routes()["boe-es"]
                    if previous["closed"] == "catalog_exhausted" and previous["pages"] == 1:
                        previous.update(cursor=15, closed=None, stale=0)
                        self.catalog.db.execute(
                            "UPDATE adaptive_routes SET value=? WHERE id=?",
                            (json.dumps(previous), "boe-es"),
                        )
        self.catalog.set_meta(build_namespace, self.build_hashes)
        self.catalog.db.commit()

    def allowed(self, url):
        item = urllib.parse.urlsplit(url)
        if item.scheme != "https" or item.netloc != item.hostname:
            return False
        if item.hostname in EXTRA_HOSTS:
            return item.path in {"/w/api.php", "/scielo.php"}
        if item.hostname == "standardebooks.org" and item.path == "/ebooks":
            return True
        return super().allowed(url)

    def get(self, url, cap, *, accept=None):
        self.check_stop()
        if not self.allowed(url):
            return None
        if accept:
            return self.fetch_page(url, cap, accept=accept)
        if urllib.parse.urlsplit(url).hostname == "standardebooks.org":
            return super().get(url, cap)
        return self.fetch_page(url, cap)

    def request(self, url, cap):
        return self.fetch_page(url, cap)

    def fetch_page(self, url, cap, *, accept=None):
        self.check_stop()
        key = cache_key(url)
        if key in self.pilot_cache:
            # In regular operation the repo root is shared with G1.2.
            old = REPO / "artifacts/data-pilot/g1.1/http" / key
            if (
                not old.is_file()
                or old.stat().st_size > cap
                or sha_file(old) != self.pilot_cache[key]
            ):
                raise ValueError("Pilot response integrity")
            return old.read_bytes()
        file = self.ledger.root / "http" / key
        if file.is_file():
            return self.ledger.fetch(url, cap, ceiling=self.active_cap, accept=accept)
        previous = [a for a in self.ledger.load()["attempts"] if a["url"] == url]
        if previous:
            last = previous[-1]
            if (
                len(previous) >= 2
                or last.get("retry_after")
                or last.get("http_status", 0) in {301, 302, 307, 401, 403, 404, 429, 451, 501}
            ):
                return None
        space = disk_guard(self.base, self.budget)
        if (
            space["free_bytes"] - cap < self.budget["min_free"]
            or space["work_logical_bytes"] + cap > self.budget["working_bytes"]
        ):
            raise BudgetError("disk reserve for HTTP response")
        host = urllib.parse.urlsplit(url).hostname
        delay = self.settings["site_min_seconds"].get(host, 0.8)
        if host in self.robots:
            delay = max(delay, self.robots[host].crawl_delay("LLMResearchLab") or 0)
        wait = self.host_next.get(host, 0) - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        try:
            return self.ledger.fetch(url, cap, ceiling=self.active_cap, accept=accept)
        finally:
            self.host_next[host] = time.monotonic() + delay

    def get_plos_xml(self, url, cap):
        result = self.get(url, min(128_000, cap))
        if result is not None:
            return result
        try:
            result = self.latest(url)
        except KeyError:
            return None
        if result.get("http_status") not in {301, 302, 307, 308}:
            return None
        candidate = result.get("redirect_location") or ""
        part = urllib.parse.urlsplit(candidate)
        if (
            not self.allowed(candidate)
            or part.hostname
            != "corpus-prod.f505aadad1e46610c8f8563037eb3c4b.r2.cloudflarestorage.com"
            or not part.path.endswith(".xml")
        ):
            return None
        return self.get(candidate, min(cap, 1_750_000))

    def prior_origin(self, keys):
        return any(
            self.catalog.db.execute("SELECT 1 FROM acquired_origins WHERE key=?", (key,)).fetchone()
            for key in keys
            if key
        )

    def excluded(self, keys):
        return any(
            self.catalog.db.execute("SELECT 1 FROM excluded WHERE key=?", (key,)).fetchone()
            for key in keys
            if key
        )

    def routes(self):
        return {
            r[0]: json.loads(r[1])
            for r in self.catalog.db.execute("SELECT id,value FROM adaptive_routes ORDER BY id")
        }

    def page(self, lane, cursor):
        return page(self, lane, cursor)

    def acquire_page(self, lane, state):
        self.check_stop()
        start_charge = Ledger.charged(self.ledger.load())
        with self.catalog.db:
            docs, cursor, outcome = self.page(lane, state["cursor"])
            admitted = 0
            for doc in docs:
                self.check_stop()
                admitted += self.catalog.ingest(doc, self.policy)
                keys = doc.get("requested_origin_keys") or doc["aliases"]
                self.catalog.db.executemany(
                    "INSERT OR IGNORE INTO acquired_origins VALUES (?)",
                    ((key,) for key in keys if key),
                )
            updated = {
                "cursor": cursor,
                "pages": state["pages"] + 1,
                "stale": 0 if admitted else state["stale"] + 1,
                "closed": None,
                "accepted": state["accepted"] + admitted,
            }
            if cursor is None:
                updated["closed"] = outcome if outcome != "page" else "catalog_exhausted"
            elif cursor == state["cursor"]:
                updated["closed"] = "cursor_did_not_advance"
            elif updated["stale"] >= self.settings["empty_or_unproductive_limit"]:
                updated["closed"] = "consecutive_pages_without_admissions"
            self.catalog.db.execute(
                "UPDATE adaptive_routes SET value=? WHERE id=?", (json.dumps(updated), lane["id"])
            )
            cost = Ledger.charged(self.ledger.load()) - start_charge
            self.catalog.db.execute(
                "INSERT INTO adaptive_events(route,outcome,admitted,charged,next_cursor_hash) "
                "VALUES (?,?,?,?,?)",
                (
                    lane["id"],
                    updated["closed"] or outcome,
                    admitted,
                    cost,
                    digest(str(cursor).encode()) if cursor is not None else None,
                ),
            )
        return admitted

    def checkpoint(self, label, stage, report=None, reason=None):
        acquisition = Ledger.charged(self.ledger.load())
        status = {
            "state": label,
            "utc": utc(),
            "pid": os.getpid(),
            "milestone_percent": stage["percent"],
            "acquisition_charge": acquisition,
            "acquisition_added_in_recovery": acquisition - self.settings["base_acquisition"],
            "cap": stage["cap"],
            "pages": sum(x["pages"] for x in self.routes().values()),
            "documents": self.catalog.db.execute("SELECT COUNT(*) FROM documents").fetchone()[0],
        }
        if report:
            status.update(selected_train_bpe8192=report["selected_tokens"], gates=report["gates"])
        if reason:
            status["reason"] = reason
        save_json(self.root / "status.json", status)

    def project(self, stage, score, states):
        cell_map = {r["id"]: (r["language"], r["domain"]) for r in self.plan}
        unfitted = {
            (item["language"], item["domain"])
            for item in score["cells"]
            if item["stock_train_bpe8192"] * 894 // 1000 < item["target"]
        }
        if any(cell_map[lane] in unfitted and not state["pages"] for lane, state in states.items()):
            return False
        counts = defaultdict(lambda: [0, 0])
        for route, pages, charge in self.catalog.db.execute(
            "SELECT route,count(*),sum(CASE WHEN admitted>0 THEN charged ELSE 0 END)"
            " FROM adaptive_events GROUP BY route"
        ):
            stat = counts[cell_map[route]]
            stat[0] += pages
            stat[1] += charge
        window = self.settings["planning_window_rounds"]
        forecast = project_acquisition(score["cells"], self.original_train, counts, window)
        if forecast is None:
            return False
        key = f"projection:{stage['percent']}"
        history = self.catalog.meta(key, [])
        sequence = sum(x["pages"] for x in states.values())
        remaining = stage["cap"] - Ledger.charged(self.ledger.load())
        if not history or sequence > history[-1]["confirmed_pages"]:
            history = [
                *history[-(window - 1) :],
                {
                    "confirmed_pages": sequence,
                    "optimistic_additional_bytes": sum(forecast.values()),
                    "remaining_stage_bytes": remaining,
                    "optimistic_cell_bytes": forecast,
                },
            ]
            with self.catalog.db:
                self.catalog.set_meta(key, history)
        return len(history) == window and all(
            x["optimistic_additional_bytes"] > x["remaining_stage_bytes"] for x in history
        )

    def deliver(self, label, stage, report, reason=None):
        snapshot = self.catalog.snapshot(
            self.policy,
            label,
            self.layout,
            train_ids=report["selected"],
        )
        manifest = self.catalog.verify_snapshot(self.root / "snapshots" / snapshot)
        self.checkpoint(label, stage, report, reason)
        transfer = self.ledger.load()
        original = read_json(self.root / "original/transfer.json")
        charges = Ledger.charged(transfer)
        new_attempts = transfer["attempts"][len(original["attempts"]) :]
        if charges > stage["cap"]:
            raise ValueError("recovery exceeded frozen milestone cap")
        evidence = {
            **{k: v for k, v in report.items() if k not in {"selected", "demand"}},
            "state": label,
            "reason": reason,
            "milestone_percent": stage["percent"],
            "book": {
                "g12_previous": Ledger.charged(original),
                "g12r_increment": charges - Ledger.charged(original),
                "g12_plus_recovery": charges,
                "g12r_http_bodies": sum(a["body_bytes"] for a in new_attempts),
                "g12r_http_attempts": len(new_attempts),
                "g12r_http_non_success": sum(a["status"] != "ok" for a in new_attempts),
                "cumulative_with_pilot": charges + self.budget["prior"],
                "remaining_acquisition": self.budget["acquisition"] - charges,
                "untouched_evaluation": self.budget["evaluation"],
                "untouched_unallocated": self.budget["unallocated"],
                "stage_ceiling": stage["cap"],
            },
            "routes": {
                k: {f: v for f, v in r.items() if f != "cursor"} for k, r in self.routes().items()
            },
            "route_yield": [
                dict(r)
                for r in self.catalog.db.execute(
                    "SELECT route,count(*) pages,sum(admitted) documents,sum(charged) charge "
                    "FROM adaptive_events GROUP BY route ORDER BY route"
                )
            ],
            "rejects": [
                dict(r)
                for r in self.catalog.db.execute(
                    "SELECT source,reason,n FROM rejects ORDER BY source,reason"
                )
            ],
            "snapshot_name": snapshot,
            "logical_sha256": manifest["logical_sha256"],
            "snapshot_provenance_sha256": manifest["provenance_sha256"],
            "snapshot_group_counts": manifest["group_counts"],
            "migration": self.initial,
            "build_code_sha256": self.build_hashes,
            "build_repairs": self.catalog.meta("recovery_build_history", []),
            "budget_projections": self.catalog.meta(f"projection:{stage['percent']}", []),
            "external_benchmarks_deferred": self.settings["external_benchmarks_deferred"],
            "disk": disk_guard(self.base, self.budget),
            "gpu_seconds": 0,
            "paid_usd": 0,
        }
        save_json(self.root / "report.json", evidence)
        save_json(self.root / f"milestone-{stage['percent']}.json", evidence)

    def drive(self):
        self.ledger.reserve_external("g1.2r-documentation", self.settings["documentation_reserve"])
        final = self.catalog.meta("recovery_next_stage", 0)
        for index, stage in enumerate(self.policy["milestones"]):
            if index < final:
                continue
            self.active_cap = stage["cap"]
            while True:
                self.catalog.split_groups(self.policy, self.tokenizer)
                score = evaluate(self.catalog, self.policy, self.settings, stage)
                self.checkpoint("acquiring", stage, score)
                if not score["gates"]:
                    state = "target_met" if stage["percent"] == 100 else "milestone_met"
                    self.deliver(state, stage, score)
                    self.catalog.set_meta("recovery_next_stage", index + 1)
                    self.catalog.db.commit()
                    break
                states = self.routes()
                stuck = exhausted_cells(self.plan, states, score)
                if stuck:
                    self.deliver(
                        "required_cell_exhausted",
                        stage,
                        score,
                        "Required cell stock below quota and all registered routes closed: "
                        + ", ".join(stuck),
                    )
                    return
                shortage = limited_journal_capacity(
                    self.catalog,
                    self.plan,
                    states,
                    score["cells"],
                    self.policy["diversity"]["science_journal_per_language_max"],
                )
                if shortage:
                    score["journal_capacity_proof"] = shortage
                    self.deliver(
                        "journal_capacity_infeasible",
                        stage,
                        score,
                        "Eligible journals cannot cover the quota at the required concentration",
                    )
                    return
                if self.project(stage, score, states):
                    self.deliver(
                        "projected_infeasible",
                        stage,
                        score,
                        "Repeated optimistic acquisition projection exceeds remaining stage budget",
                    )
                    return
                schedule = list(route_queue(self.plan, states, score["demand"]))
                if not schedule:
                    self.deliver(
                        "eligible_routes_exhausted",
                        stage,
                        score,
                        "No further eligible catalog pages for remaining deficits",
                    )
                    return
                try:
                    for lane in schedule:
                        self.acquire_page(lane, states[lane["id"]])
                        self.checkpoint("acquiring", stage)
                except (StopRequested, BudgetError) as error:
                    self.catalog.split_groups(self.policy, self.tokenizer)
                    score = evaluate(self.catalog, self.policy, self.settings, stage)
                    self.deliver(
                        "stopped" if isinstance(error, StopRequested) else "budget_or_disk",
                        stage,
                        score,
                        str(error),
                    )
                    return


def worker_active(base):
    path = base / "worker.lock"
    if not path.exists():
        return False
    with path.open("r") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
    return False


def runtime(*, repair=False):
    base = ROOT
    settings = read_json(SETTINGS)
    policy = read_json(POLICY_FILE)
    prior_path = REPO / "artifacts/data-pilot/g1.1/transfer.json"
    prior = read_json(prior_path)
    if (
        sha_file(prior_path) != read_json(DOC_LEDGER)["current_ledger_sha256"]
        or Ledger.charged(prior) != policy["budgets"]["prior"]
    ):
        raise ValueError("Prior pilot ledger integrity")
    if sha_file(TOKENIZER) != TOKENIZER_SHA:
        raise ValueError("GEN-00 BPE is not the frozen artifact")
    root = base / "recovery"
    with (base / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (root / "flex/migration.json").exists():
            raise ValueError("Use the flexible acquisition profile for the migrated catalog")
        migration = migrate(base, (settings, policy, read_json(ORIGINAL_REPORT)), root)
        operator = Recovery(base, settings, policy, prior, migration, repair=repair)
        (root / "stop.request").unlink(missing_ok=True)

        def handle(chosen, _frame):
            operator.stop_signal = signal.Signals(chosen).name

        for selected in (signal.SIGHUP, signal.SIGINT, signal.SIGTERM):
            signal.signal(selected, handle)
        try:
            operator.drive()
        except Exception as e:
            save_json(
                root / "status.json", {"state": "error", "type": type(e).__name__, "utc": utc()}
            )
            raise


def main():
    os.chdir(REPO)
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["start", "resume", "status", "stop", "report", "verify"])
    parser.add_argument("--detach", action="store_true")
    parser.add_argument("--repair-build", action="store_true")
    value = parser.parse_args()
    root = ROOT / "recovery"
    if value.action == "status":
        path = root / "status.json"
        data = read_json(path) if path.is_file() else {"state": "not_started"}
        data["worker_active"] = worker_active(ROOT)
        if not data["worker_active"] and data["state"] in CONTINUE:
            data["state"] = "interrupted_checkpoint_available"
        print(json.dumps(data, ensure_ascii=False, indent=2))
    elif value.action == "stop":
        if not root.is_dir():
            raise FileNotFoundError(errno.ENOENT, "No acquisition")
        (root / "stop.request").touch()
    elif value.action == "report":
        print((root / "report.json").read_text(encoding="utf-8"))
    elif value.action == "verify":
        report = read_json(root / "report.json")
        result = Catalog.verify_snapshot(root / "snapshots" / report["snapshot_name"])
        print(json.dumps({k: result[k] for k in ("logical_sha256", "status", "group_counts")}))
    elif value.detach:
        root.mkdir(exist_ok=True, mode=0o700)
        with (root / "worker.log").open("ab") as log:
            sub = subprocess.Popen(
                [sys.executable, __file__, "resume"]
                + (["--repair-build"] if value.repair_build else []),
                cwd=REPO,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        print(json.dumps({"pid": sub.pid, "state": "launch_requested"}))
    else:
        runtime(repair=value.repair_build)


if __name__ == "__main__":
    main()
