"""Data Engine v0.2. CPU-only, local acquisition of DATASET-0002."""

import argparse
import fcntl
import json
import os
import re
import signal
import subprocess
import sys
import time
import urllib.parse
import urllib.robotparser
from pathlib import Path

from g11_measure import TOKENIZER, TOKENIZER_SHA, sha_file
from g11_transfer import (
    ROOT as PILOT,
)
from g11_transfer import USER_AGENT, BudgetError, Ledger, cache_key, digest, save_json, utc
from g12_catalog import Catalog, disk_guard, frozen_exclusions
from g12_sources import ALLOWED_HOSTS, adapter
from tokenizers import Tokenizer

REPO = Path(__file__).resolve().parents[2]
POLICY_FILE = REPO / "configs/data/gen01-g12-policy.json"
PLAN_FILE = REPO / "configs/data/gen01-g12-plan.json"
ROOT = REPO / "datasets/data-engine-v2/DATASET-0002-work"
DOC_LEDGER = REPO / "docs/reports/data/g1.1b-results.json"


class StopRequested(RuntimeError):
    pass


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


class Worker:
    def __init__(self, root, policy, plan, prior, tokenizer):
        self.root = root
        self.policy = policy
        self.plan = plan
        self.prior = prior
        self.tokenizer = tokenizer
        self.budget = policy["budgets"]
        self.ledger = Ledger(
            root / "transfer",
            limit=self.budget["acquisition"],
            reserve=self.budget["documentation"],
        )
        self.pilot_cache = {
            a.get("cache_key", cache_key(a["url"])): a["sha256"]
            for a in prior["attempts"]
            if a["status"] == "ok"
        }
        self.catalog = Catalog(root)
        self.stop_signal = None
        self.active_cap = policy["milestones"][0]["cap"]
        self.robots = {}
        self.host_next = {}
        self.initial = {
            "policy_sha256": sha_file(POLICY_FILE),
            "plan_sha256": sha_file(PLAN_FILE),
            "prior_ledger_sha256": sha_file(PILOT / "transfer.json"),
            "prior_charge_bytes": self.budget["prior"],
            "frozen_tokenizer_sha256": TOKENIZER_SHA,
            "build_code_sha256": {
                file: sha_file(Path(__file__).with_name(file))
                for file in (
                    "g12_engine.py",
                    "g12_catalog.py",
                    "g12_sources.py",
                    "g11_transfer.py",
                    "g11_extract.py",
                    "g11b_measure.py",
                    "g11b_math.py",
                )
            },
        }
        self.layout = digest(json.dumps(self.initial, sort_keys=True).encode())

    def require_layout(self, allow_code_refresh):
        stored = self.catalog.meta("frozen_layout")
        if stored and stored != self.initial:
            previous_code = stored.get("build_code_sha256")
            old_scientific = {k: v for k, v in stored.items() if k != "build_code_sha256"}
            new_scientific = {k: v for k, v in self.initial.items() if k != "build_code_sha256"}
            if not allow_code_refresh or old_scientific != new_scientific:
                raise ValueError("Frozen layout cannot be changed on resume")
            saved = self.catalog.meta("prior_build_code_sha256", [])
            if previous_code not in saved:
                self.catalog.set_meta("prior_build_code_sha256", [*saved, previous_code])
            self.catalog.repair_query_aliases()
        self.catalog.set_meta("frozen_layout", self.initial)
        self.catalog.db.commit()

    def check_stop(self):
        if self.stop_signal or (self.root / "stop.request").exists():
            raise StopRequested(self.stop_signal or "manual_stop")

    def reject(self, source, reason):
        self.catalog.reject(source, reason)

    def allowed(self, url):
        route = urllib.parse.urlsplit(url)
        host = route.hostname
        if route.scheme != "https" or host not in ALLOWED_HOSTS or route.netloc != host:
            return False
        # Restrict bulk literature to the publisher's normal public catalogue/text.
        if host == "standardebooks.org":
            return (
                route.path == "/robots.txt"
                or re.fullmatch(r"/ebooks/[a-z0-9-]+/[a-z0-9-]+(?:/text/single-page)?", route.path)
                is not None
            )
        return True

    def get(self, url, cap):
        self.check_stop()
        if not self.allowed(url):
            return None
        key = cache_key(url)
        if key in self.pilot_cache:
            path = PILOT / "http" / key
            if (
                path.is_file()
                and path.stat().st_size <= cap
                and sha_file(path) == self.pilot_cache[key]
            ):
                return path.read_bytes()
            raise ValueError("Approved reused cache did not match its prior ledger")
        host = urllib.parse.urlsplit(url).hostname
        if host == "standardebooks.org" and not url.endswith("/robots.txt"):
            if host not in self.robots:
                content = self.request(f"https://{host}/robots.txt", 100_000)
                robot = urllib.robotparser.RobotFileParser()
                # A confirmed 404 means no robots policy. A network or access failure is held.
                row = self.latest(f"https://{host}/robots.txt")
                if content is not None:
                    robot.parse(content.decode("utf-8", "replace").splitlines())
                elif row.get("http_status") == 404:
                    robot.allow_all = True
                else:
                    robot.disallow_all = True
                self.robots[host] = robot
            if not self.robots[host].can_fetch(USER_AGENT, url):
                return None
        return self.request(url, cap)

    def latest(self, url):
        return next((a for a in reversed(self.ledger.load()["attempts"]) if a["url"] == url), {})

    def request(self, url, cap):
        key = cache_key(url)
        local = self.ledger.root / "http" / key
        if local.exists():
            return self.ledger.fetch(url, cap, ceiling=self.active_cap)
        prior = self.latest(url)
        # Never retry restrictions or a server-directed backoff during the same plan.
        # A reservation interrupted before completion can be recovered on resume.
        if prior and (
            prior.get("http_status") in (401, 403, 404, 429, 451, 501)
            or prior.get("retry_after")
            or prior.get("finished") is not None
        ):
            return None
        self.check_stop()
        storage = disk_guard(self.root, self.budget)
        if (
            storage["free_bytes"] - cap < self.budget["min_free"]
            or storage["work_logical_bytes"] + cap > self.budget["working_bytes"]
        ):
            raise BudgetError("disk reserve for bounded HTTP body")
        host = urllib.parse.urlsplit(url).hostname
        interval = 0.7
        if host in self.robots:
            interval = max(interval, self.robots[host].crawl_delay(USER_AGENT) or 0)
        pause = self.host_next.get(host, 0) - time.monotonic()
        if pause > 0:
            time.sleep(min(pause, 30))
        try:
            return self.ledger.fetch(url, cap, ceiling=self.active_cap)
        finally:
            self.host_next[host] = time.monotonic() + interval

    def get_json(self, url, cap):
        raw = self.get(url, cap)
        if not raw:
            return {}
        try:
            value = json.loads(raw)
        except ValueError:
            return {}
        return value if isinstance(value, dict) else {}

    def process(self, stage_index):
        done = 0
        for job in self.plan:
            if job["stage"] != stage_index:
                continue
            identity = digest(json.dumps(job, sort_keys=True).encode())
            if self.catalog.db.execute("SELECT 1 FROM jobs WHERE id=?", (identity,)).fetchone():
                done += 1
                continue
            self.check_stop()
            with self.catalog.db:
                accepted = 0
                for doc in adapter(self, job):
                    self.check_stop()
                    accepted += self.catalog.ingest(doc, self.policy)
                self.catalog.db.execute(
                    "INSERT INTO jobs VALUES (?,?)", (identity, f"done:{accepted}")
                )
            done += 1
            self.progress(
                "acquiring",
                stage=stage_index + 1,
                completed_jobs=done,
                last_adapter=job["adapter"],
                last_job_admitted=accepted,
            )

    def progress(self, state, **details):
        saved = self.ledger.load()
        snapshot = {
            "state": state,
            "utc": utc(),
            "pid": os.getpid(),
            "acquisition_conservative_bytes": Ledger.charged(saved),
            "acquisition_body_bytes": sum(a["body_bytes"] for a in saved["attempts"]),
            "documents": self.catalog.db.execute("SELECT COUNT(*) FROM documents").fetchone()[0],
            "active_stage_budget_bytes": self.active_cap,
            **details,
        }
        save_json(self.root / "progress.json", snapshot)

    def finalize(self, finished, state, failure=None):
        stage = self.policy["milestones"][finished]
        self.progress("grouping_and_validating", stage=finished + 1)
        self.catalog.split_groups(self.policy, self.tokenizer)
        report = self.catalog.counts(self.policy, stage)
        if state is None:
            state = (
                "blocked_milestone"
                if report["gate_failures"]
                else (
                    "target_met"
                    if finished == len(self.policy["milestones"]) - 1
                    else "passed_milestone"
                )
            )
        if failure:
            report["stop_reason"] = failure
        transfer = self.ledger.load()
        charged = Ledger.charged(transfer)
        disk = disk_guard(self.root, self.budget)
        if (
            charged > stage["cap"]
            or charged
            + self.budget["prior"]
            + self.budget["evaluation"]
            + self.budget["unallocated"]
            > self.budget["global"]
        ):
            raise ValueError("reserve accounting")
        version = self.catalog.snapshot(self.policy, state, self.layout)
        manifest = self.catalog.verify_snapshot(self.root / "snapshots" / version)
        report.update(
            dataset=self.policy["dataset"],
            status=state,
            snapshot=version,
            logical_sha256=manifest["logical_sha256"],
            sealed_blind_file_hash_validation_only=True,
            provenance_and_policy=self.initial,
            acquisition_build_history=self.catalog.meta("prior_build_code_sha256", []),
            query_alias_repair=self.catalog.meta("query_alias_repair"),
            snapshot_provenance_sha256=manifest.get("provenance_sha256"),
            exclude_legacy_raw_shards=self.catalog.meta("old_index"),
            legacy_exclusion_keys=self.catalog.db.execute(
                "SELECT COUNT(*) FROM excluded"
            ).fetchone()[0],
            blocked_benchmark_families=self.policy["excluded_benchmark_sources"],
            workload={
                "gpu_seconds": 0,
                "paid_usd": 0,
                "actual_disk": disk,
                "committed_jobs": self.catalog.db.execute("SELECT COUNT(*) FROM jobs").fetchone()[
                    0
                ],
                "rejected": [
                    dict(r)
                    for r in self.catalog.db.execute("SELECT * FROM rejects ORDER BY source,reason")
                ],
            },
            transfer={
                "prior_conservative_bytes": self.budget["prior"],
                "g12_conservative_bytes": charged,
                "g12_incremental_body_bytes": sum(a["body_bytes"] for a in transfer["attempts"]),
                "cumulative_conservative_bytes": charged + self.budget["prior"],
                "evaluation_reserved_bytes": self.budget["evaluation"],
                "unassigned_bytes": self.budget["unallocated"],
                "g12_budget_ceiling_bytes": self.budget["acquisition"],
                "stage_cap_bytes": stage["cap"],
                "g12_http_attempts": len(transfer["attempts"]),
                "g12_failed_or_incomplete": sum(a["status"] != "ok" for a in transfer["attempts"]),
                "accounting_method": "verified previous ledger prefix via SHA-256 plus new journal",
            },
            blind_and_validation_cost_note=(
                "bytes and document counts only; train is the only BPE count"
            ),
        )
        save_json(self.root / "report.json", report)
        self.progress(
            state,
            stage=finished + 1,
            gate_failures=report["gate_failures"],
            train_bpe8192=report["totals_bpe8192_train"],
            snapshot=version,
        )
        return state

    def run(self, allow_code_refresh=False):
        self.require_layout(allow_code_refresh)
        frozen_exclusions(self.catalog, REPO)
        for i, milestone in enumerate(self.policy["milestones"]):
            if i < self.catalog.meta("next_stage", 0):
                continue
            self.active_cap = milestone["cap"]
            disk_guard(self.root, self.budget)
            self.progress("starting", stage=i + 1)
            try:
                self.process(i)
            except StopRequested as error:
                return self.finalize(i, "stopped", str(error))
            except BudgetError as error:
                return self.finalize(i, "blocked_budget", str(error))
            verdict = self.finalize(i, None)
            if verdict != "passed_milestone":
                return verdict
            self.catalog.set_meta("next_stage", i + 1)
            self.catalog.db.commit()
        return "target_met"


def load_inputs():
    policy, plan = read_json(POLICY_FILE), read_json(PLAN_FILE)
    budgets = policy["budgets"]
    observed = read_json(DOC_LEDGER)
    prior_path = PILOT / "transfer.json"
    prior = read_json(prior_path)
    if (
        sha_file(prior_path) != observed["current_ledger_sha256"]
        or Ledger.charged(prior) != budgets["prior"]
    ):
        raise ValueError("prior G1.1/G1.1b ledger missing or changed")
    if (
        budgets["prior"] + budgets["evaluation"] + budgets["unallocated"] + budgets["acquisition"]
        != budgets["global"]
    ):
        raise ValueError("budget balance")
    if sha_file(TOKENIZER) != TOKENIZER_SHA:
        raise ValueError("frozen BPE checksum")
    return policy, plan, prior, Tokenizer.from_file(str(TOKENIZER))


def runner(root, allow_code_refresh=False):
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (root / "worker.lock").open("a") as file:
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (root / "recovery-active.json").exists():
            raise ValueError("Use the G1.2r CLI for the migrated acquisition journal")
        worker = Worker(root, *load_inputs())
        (root / "stop.request").unlink(missing_ok=True)

        def terminate(number, _frame):
            worker.stop_signal = signal.Signals(number).name

        for name in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            signal.signal(name, terminate)
        try:
            worker.run(allow_code_refresh)
        except Exception:
            worker.progress("error", failure_type=sys.exc_info()[0].__name__)
            raise


def main():
    os.chdir(REPO)
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("start", "resume", "stop", "status", "report", "verify"))
    parser.add_argument("--detach", action="store_true")
    parser.add_argument(
        "--allow-code-refresh",
        action="store_true",
        help="accept audited build changes while preserving the frozen plan",
    )
    arguments = parser.parse_args()
    root = ROOT
    if arguments.action == "status":
        path = root / "progress.json"
        state = read_json(path) if path.exists() else {"state": "not_started"}
        lock = root / "worker.lock"
        active = False
        if lock.is_file():
            with lock.open("r") as file:
                try:
                    fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    active = True
        state["worker_holds_lock"] = active
        if not active and state["state"] in {"starting", "acquiring", "grouping_and_validating"}:
            state["state"] = "interrupted_checkpoint_available"
        print(json.dumps(state, indent=2, ensure_ascii=False))
    elif arguments.action == "report":
        print((root / "report.json").read_text())
    elif arguments.action == "verify":
        name = read_json(root / "report.json")["snapshot"]
        snapshot = Catalog.verify_snapshot(root / "snapshots" / name)
        print(json.dumps({k: snapshot[k] for k in ("logical_sha256", "status", "group_counts")}))
    elif arguments.action == "stop":
        if not root.exists():
            raise ValueError("acquisition not started")
        (root / "stop.request").touch()
        print("stop requested")
    elif arguments.detach:
        root.mkdir(parents=True, exist_ok=True, mode=0o700)
        with (root / "worker.log").open("ab") as log:
            process = subprocess.Popen(
                [sys.executable, str(Path(__file__).resolve()), "resume"]
                + (["--allow-code-refresh"] if arguments.allow_code_refresh else []),
                cwd=REPO,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        print(json.dumps({"pid": process.pid, "state": "launch_requested"}))
    else:
        runner(root, arguments.allow_code_refresh)


if __name__ == "__main__":
    main()
