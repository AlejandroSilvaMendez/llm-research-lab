"""Flexible, unattended continuation of the existing DATASET-0002 worker."""

import argparse
import fcntl
import json
import os
import shutil
import signal
import sqlite3
import subprocess
import sys
import urllib.parse
from collections import Counter

from g11_extract import MODEL_DISCLOSURE, RIGHTS_ALERT
from g11_measure import TOKENIZER, TOKENIZER_SHA, sha_file
from g11_transfer import BudgetError, Ledger, cache_key, digest, save_json, utc
from g11b_measure import Blocks
from g12_catalog import Catalog
from g12_engine import DOC_LEDGER, POLICY_FILE, REPO, ROOT, StopRequested, read_json
from g12_flex_bulk import LICENSE, REPO_URL, SOURCE, shard_page
from g12_flex_select import WIKI, evaluate, raw_tokens
from g12_sources import chunks
from g12r import (
    CONTINUE,
    ORIGINAL_REPORT,
    SETTINGS,
    Recovery,
    RecoveryCatalog,
    migrate,
    route_queue,
    worker_active,
)
from g12r_sources import endpoint

CONFIG = REPO / "configs/data/gen01-g12-flex.json"
RECOVERY = ROOT / "recovery"
OUTPUT = RECOVERY / "flex"


class FlexCatalog(RecoveryCatalog):
    def __init__(self, root, settings):
        super().__init__(root)
        self.archive_hashes = {
            lang: {r["sha256"] for r in rows} for lang, rows in settings["wiki_shards"].items()
        }
        self.archive_revision = settings["wiki_revision"]

    def validate_candidate(self, doc, policy):
        if doc["source"] != SOURCE:
            return super().validate_candidate(doc, policy)
        host = urllib.parse.urlsplit(doc["url"]).hostname
        if (
            host != f"{doc['language']}.wikipedia.org"
            or doc["domain"] != WIKI
            or doc["license"] != LICENSE
            or doc["revision"] != self.archive_revision
            or doc.get("archive_sha256") not in self.archive_hashes.get(doc["language"], set())
            or not doc.get("requested_origin_keys")
            or REPO_URL not in doc["proof"]
        ):
            return "wikipedia_archive_proof_required"
        return Catalog.validate_candidate(self, doc, policy)

    def split_groups(self, policy, tokenizer):
        # Archives lack complete cross-language alias metadata. They are TRAIN-only.
        # A conflict with an existing reserved group is quarantined by the normal splitter.
        self.db.execute(
            "UPDATE documents SET split='train' WHERE split IS NULL AND source=?", (SOURCE,)
        )
        super().split_groups(policy, tokenizer)


def migrate_flex(ledger):
    OUTPUT.mkdir(exist_ok=True, parents=True, mode=0o700)
    state = ledger.load()
    settings = read_json(CONFIG)
    marker = OUTPUT / "migration.json"
    if marker.exists():
        record = read_json(marker)
        archived = read_json(OUTPUT / "transfer.before.json")
        if (
            record["policy_sha256"] != sha_file(CONFIG)
            or record["catalog_backup_sha256"] != sha_file(OUTPUT / "catalog.before.sqlite")
            or record["ledger_backup_sha256"] != sha_file(OUTPUT / "transfer.before.json")
            or state["attempts"][: len(archived["attempts"])] != archived["attempts"]
        ):
            raise ValueError("Issue 13 frozen policy or preserved baseline mismatch")
        return record
    legacy = read_json(RECOVERY / "report.json")
    path = RECOVERY / "snapshots" / legacy["snapshot_name"]
    manifest = Catalog.verify_snapshot(path)
    if (
        manifest["logical_sha256"] != settings["legacy_snapshot"]
        or Ledger.charged(state) != settings["legacy_charge"]
    ):
        raise ValueError("Issue 13 expected G1.2r baseline not found")
    with sqlite3.connect(f"file:{RECOVERY / 'catalog.sqlite'}?mode=ro", uri=True) as source:
        with sqlite3.connect(OUTPUT / "catalog.before.sqlite") as archive:
            source.backup(archive)
    shutil.copyfile(ledger.path, OUTPUT / "transfer.before.json")
    shutil.copyfile(path / "manifest.local.json", OUTPUT / "manifest.before.json")
    record = {
        "schema": settings["schema"],
        "issue": settings["issue"],
        "utc": utc(),
        "legacy_snapshot": manifest["logical_sha256"],
        "policy_sha256": sha_file(CONFIG),
        "catalog_backup_sha256": sha_file(OUTPUT / "catalog.before.sqlite"),
        "ledger_backup_sha256": sha_file(OUTPUT / "transfer.before.json"),
    }
    save_json(marker, record)
    return record


class FlexWorker(Recovery):
    def __init__(self, legacy_settings, policy, prior, legacy, migration, *, repair_cdn=False):
        super().__init__(
            ROOT, legacy_settings, policy, prior, legacy, build_namespace="flex_shared_build"
        )
        self.flex = read_json(CONFIG)
        self.policy["seed"] = self.flex["seed"]
        self.migration = migration
        self.layout = digest(json.dumps(migration, sort_keys=True).encode())
        self.active_cap = self.budget["acquisition"]
        self.catalog.db.close()
        self.catalog = FlexCatalog(self.root, self.flex)
        self.plan = [
            {"id": f"wiki-bulk-{lang}", "kind": "wiki_bulk", "language": lang, "domain": WIKI}
            for lang in ("es", "en")
        ] + [lane for lane in self.plan if lane["kind"] != "wiki"]
        self.shard_files = {}
        self.shard_batches = {}
        self.bulk_progress = {}
        self.last_score = None
        self.current_route = None
        build = {
            **self.build_hashes,
            **{
                name: sha_file(
                    CONFIG
                    if name == "policy"
                    else CONFIG.parent.parent.parent / "scripts" / "data" / name
                )
                for name in (
                    "policy",
                    "g12_flex.py",
                    "g12_flex_bulk.py",
                    "g12_flex_select.py",
                    "g11_transfer.py",
                )
            },
        }
        saved = self.catalog.meta("flex_build")
        with self.catalog.db:
            if saved and saved != build:
                if not repair_cdn or self.catalog.meta("flex_cdn_corrected"):
                    raise ValueError("Issue 13 runtime changed after preflight")
                self.catalog.set_meta(
                    "flex_cdn_corrected",
                    {
                        "previous": saved,
                        "current": build,
                        "reason": "Follow documented Hugging Face CDN redirects",
                        "utc": utc(),
                    },
                )
                for lane_id, route in self.routes().items():
                    if lane_id.startswith("wiki-bulk-") and route["accepted"] == 0:
                        route.update(cursor=None, closed=None, stale=0)
                        self.catalog.db.execute(
                            "UPDATE adaptive_routes SET value=? WHERE id=?",
                            (json.dumps(route), lane_id),
                        )
            self.catalog.set_meta("flex_build", build)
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

    def check_stop(self):
        if self.stop_signal or (OUTPUT / "stop.request").exists():
            raise StopRequested(self.stop_signal or "manual_stop")

    def page(self, lane, cursor):
        if lane["kind"] == "wiki_bulk":
            return shard_page(self, lane, cursor)
        docs, continuation, outcome = super().page(lane, cursor)
        if lane["kind"] != "wikibooks":
            return docs, continuation, outcome

        def full_books():
            for doc in docs:
                self.check_stop()
                uri = endpoint(
                    doc["source"],
                    "/w/api.php",
                    action="parse",
                    oldid=doc["revision"],
                    prop="text",
                    format="json",
                    formatversion=2,
                )
                payload = self.get_json(uri, 850_000).get("parse", {})
                rendered = payload.get("text")
                if (
                    isinstance(rendered, str)
                    and payload.get("revid") == int(doc["revision"])
                    and not RIGHTS_ALERT.search(rendered)
                    and not MODEL_DISCLOSURE.search(rendered)
                ):
                    parser = Blocks("wiki")
                    parser.feed(rendered)
                    content = "".join(parser.text)
                    if len(content) > len(doc["text"]):
                        for segment in chunks(content):
                            yield {**doc, "text": segment, "proof": [*doc["proof"], uri]}
                        continue
                yield doc

        return full_books(), continuation, outcome

    def checkpoint(self, state, reason=None):
        charge = Ledger.charged(self.ledger.load())
        local = self.catalog.db.execute(
            "SELECT coalesce(sum(tokens),0) FROM documents WHERE split='train'"
        ).fetchone()[0]
        payload = {
            "state": state,
            "pid": os.getpid(),
            "updated_utc": utc(),
            "route": self.current_route,
            "pages_this_run": self.catalog.db.execute(
                "SELECT count(*) FROM adaptive_events WHERE seq>?",
                (self.catalog.meta("flex_start_seq", 0),),
            ).fetchone()[0],
            "catalog_train_bpe8192": local,
            "acquisition_charge": charge,
            "acquisition_added_issue_13": charge - self.flex["legacy_charge"],
            "acquisition_cap": self.active_cap,
            "acquisition_remaining": self.active_cap - charge,
            "target": self.flex["target"],
            "experimental_minimum": self.flex["experimental_minimum"],
            "bulk": self.bulk_progress or None,
        }
        if self.last_score:
            payload.update(
                selected_conservative=self.last_score["conservative_tokens"],
                quality_gates=self.last_score["gates"],
            )
        if reason:
            payload["reason"] = reason
        save_json(OUTPUT / "status.json", payload)
        return payload

    def schedule(self, score, state):
        stock = {lang: Counter(score["mix"][lang]["stock"]) for lang in ("es", "en")}
        desired = raw_tokens(self.flex["target"] // 2)
        demand = {}
        for lane in self.plan:
            lang, domain = lane["language"], lane["domain"]
            goal = raw_tokens(self.policy["quotas"][lang][domain])
            total = sum(stock[lang].values())
            if domain == WIKI:
                other = total - stock[lang][WIKI]
                goal = min(goal, other * 3 // 2 + raw_tokens(1_000_000))
                if stock[lang][WIKI] >= goal:
                    continue
                demand[lang, domain] = 5 + (goal - stock[lang][WIKI]) / max(goal, 1)
            elif (
                lang == "en"
                and domain == "prose"
                and stock[lang][domain] >= goal
                and not any(
                    g == f"{split}:en" for split in ("validation", "blind") for g in score["gates"]
                )
            ):
                continue
            else:
                need = max(0, 1 - stock[lang][domain] / max(goal, 1))
                deficit = max(0, 1 - score["stock_capacity_bpe8192"][lang] / desired)
                demand[lang, domain] = max(0.03, need + deficit / 2)
        queue = list(route_queue(self.plan, state, demand))
        # After each committed sweep, progress is reconciled independently of agent sessions.
        return queue

    def deliver(self, reason):
        score = self.last_score
        counts = score["conservative_tokens"]
        eligible = not score["gates"]
        if eligible and min(counts.values()) >= self.flex["target"] // 2:
            state = "target_met"
        elif eligible and min(counts.values()) >= self.flex["experimental_minimum"] // 2:
            state = "experimental_review_required"
        else:
            state = "partial"
        snapshot = self.catalog.snapshot(
            self.policy, state, self.layout, train_ids=score["selected"]
        )
        manifest = self.catalog.verify_snapshot(self.root / "snapshots" / snapshot)
        book = self.checkpoint(state, reason)
        evidence = {
            **book,
            **{k: v for k, v in score.items() if k != "selected"},
            "logical_sha256": manifest["logical_sha256"],
            "provenance_sha256": manifest["provenance_sha256"],
            "snapshot_name": snapshot,
            "snapshot_group_counts": manifest["group_counts"],
            "migration": self.migration,
            "cdn_build_repair": self.catalog.meta("flex_cdn_corrected"),
            "gpu_seconds": 0,
            "paid_usd": 0,
            "g13_authorized": False,
            "transfer_pilot_bytes": self.budget["prior"],
            "evaluation_reserve_bytes": self.budget["evaluation"],
            "unallocated_bytes": self.budget["unallocated"],
            "route_yield": [
                dict(x)
                for x in self.catalog.db.execute(
                    "SELECT route,count(*) pages,sum(admitted) documents,sum(charged) charge "
                    "FROM adaptive_events WHERE seq>? GROUP BY route ORDER BY route",
                    (self.catalog.meta("flex_start_seq", 0),),
                )
            ],
        }
        save_json(OUTPUT / "report.json", evidence)

    def refresh(self):
        self.checkpoint("assigning")
        self.catalog.split_groups(self.policy, self.tokenizer)
        self.last_score = evaluate(self.catalog, self.flex, self.policy)
        self.checkpoint("acquiring")

    def drive(self):
        if self.catalog.meta("flex_start_seq") is None:
            with self.catalog.db:
                self.catalog.set_meta(
                    "flex_start_seq",
                    self.catalog.db.execute(
                        "SELECT coalesce(max(seq),0) FROM adaptive_events"
                    ).fetchone()[0],
                )
        self.ledger.reserve_external(
            "issue-13-pinned-catalog-metadata", self.flex["metadata_reserve"]
        )
        # Commit and expose an initial productive Spanish batch before the mixed sweep.
        try:
            self.refresh()
            start = self.routes()["wiki-bulk-es"]
            if not start["pages"]:
                self.current_route = "wiki-bulk-es"
                self.acquire_page(self.plan[0], start)
                self.refresh()
            while True:
                if (
                    not self.last_score["gates"]
                    and min(self.last_score["conservative_tokens"].values())
                    >= self.flex["target"] // 2
                ):
                    self.deliver("balanced_150m_with_quality")
                    return
                state = self.routes()
                queue = self.schedule(self.last_score, state)
                if not queue:
                    self.deliver("eligible_routes_exhausted")
                    return
                if self.catalog.meta("flex_stagnant", 0) >= self.flex["unproductive_sweeps"]:
                    self.deliver("consecutive_sweeps_without_valid_admissions")
                    return
                admitted = 0
                for lane in queue:
                    self.current_route = lane["id"]
                    self.checkpoint("acquiring")
                    admitted += self.acquire_page(lane, state[lane["id"]])
                    if lane["kind"] == "wiki_bulk":
                        self.refresh()
                with self.catalog.db:
                    self.catalog.set_meta(
                        "flex_stagnant",
                        0 if admitted else self.catalog.meta("flex_stagnant", 0) + 1,
                    )
                self.refresh()
        except (StopRequested, BudgetError) as e:
            self.refresh()
            self.deliver(str(e))


def run(*, repair_cdn=False):
    legacy_settings = read_json(SETTINGS)
    policy = read_json(POLICY_FILE)
    prior_path = REPO / "artifacts/data-pilot/g1.1/transfer.json"
    prior = read_json(prior_path)
    if (
        sha_file(prior_path) != read_json(DOC_LEDGER)["current_ledger_sha256"]
        or Ledger.charged(prior) != policy["budgets"]["prior"]
        or sha_file(TOKENIZER) != TOKENIZER_SHA
    ):
        raise ValueError("Frozen pilot or GEN-00 tokenizer validation failed")
    with (ROOT / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            legacy = migrate(ROOT, (legacy_settings, policy, read_json(ORIGINAL_REPORT)), RECOVERY)
            ledger = Ledger(
                ROOT / "transfer",
                limit=policy["budgets"]["acquisition"],
                reserve=policy["budgets"]["documentation"],
            )
            migration = migrate_flex(ledger)
            worker = FlexWorker(
                legacy_settings, policy, prior, legacy, migration, repair_cdn=repair_cdn
            )
            (OUTPUT / "stop.request").unlink(missing_ok=True)

            def stop(signum, _frame):
                worker.stop_signal = signal.Signals(signum).name

            for signum in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
                signal.signal(signum, stop)
            worker.drive()
        except Exception as error:
            save_json(
                OUTPUT / "status.json",
                {"state": "error", "type": type(error).__name__, "utc": utc()},
            )
            raise


def main():
    os.chdir(REPO)
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("start", "resume", "status", "stop", "report", "verify"))
    parser.add_argument("--detach", action="store_true")
    parser.add_argument("--repair-cdn", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.action == "status":
        path = OUTPUT / "status.json"
        status = read_json(path) if path.exists() else {"state": "not_started"}
        status["worker_active"] = worker_active(ROOT)
        bulk = status.get("bulk")
        if status["worker_active"] and bulk and bulk["operation"] == "download":
            rev = read_json(CONFIG)["wiki_revision"]
            uri = f"{REPO_URL}/resolve/{rev}/{bulk['shard']}?download=true"
            prefix = ROOT / "transfer/http" / cache_key(uri)
            temp = prefix.with_suffix(".tmp")
            try:
                bulk["received_body_bytes"] = temp.stat().st_size
            except FileNotFoundError:
                bulk["received_body_bytes"] = 0
        if not status["worker_active"] and status["state"] in CONTINUE:
            status["state"] = "interrupted_checkpoint_available"
        print(json.dumps(status, ensure_ascii=False, indent=2))
    elif args.action == "stop":
        (OUTPUT / "stop.request").touch()
    elif args.action == "report":
        path = OUTPUT / "report.json"
        if path.exists():
            print(path.read_text(encoding="utf-8"))
        else:
            print("El informe final se guarda al terminar la adquisición. Consulta status.")
    elif args.action == "verify":
        report = read_json(OUTPUT / "report.json")
        manifest = Catalog.verify_snapshot(RECOVERY / "snapshots" / report["snapshot_name"])
        print(json.dumps({k: manifest[k] for k in ("logical_sha256", "status", "group_counts")}))
    elif args.detach:
        OUTPUT.mkdir(exist_ok=True, parents=True, mode=0o700)
        with (OUTPUT / "worker.log").open("ab") as log:
            p = subprocess.Popen(
                [sys.executable, __file__, "resume"]
                + (["--repair-cdn"] if args.repair_cdn else []),
                cwd=REPO,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        print(json.dumps({"pid": p.pid, "state": "launch_requested"}))
    else:
        run(repair_cdn=args.repair_cdn)


if __name__ == "__main__":
    main()
