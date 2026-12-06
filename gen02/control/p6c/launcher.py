"""GEN-02 launcher and supervision, reusing the P3b mechanisms (journal, supervised process,
telemetry guard) and the engine's own locks, stop requests and checkpoints.

CPU:  preflight, status, preserve-plateau, final-check, reconcile
GPU:  train, resume, evaluate-final  (need --owner-authorized-p7 and the owner's authorization record)
Nothing is retried or relaunched automatically.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CONTROL = ROOT.parent
sys.path.insert(0, str(CONTROL / "p3b"))
import ledger  # noqa: E402  certified P3b journal
import p3b  # noqa: E402  certified P3b supervision

CHECKOUT = ROOT / "code"
CONFIG = CHECKOUT / "configs/train/gen02-500m.json"
CACHE = ROOT / "cache/GEN02-500M"
RUN = CONTROL / "runs/gen02-500m"
LEDGER = ROOT / "gpu-ledger.json"
AUTHORIZATION = ROOT / "autorizacion-p7.json"
INTERRUPTIONS = ROOT / "interrupciones.jsonl"
PLATEAU = ROOT / "meseta"
PHASE = "P7"
PYTHON = p3b.PYTHON
SESSION_S = 14400
MARGIN_S = p3b.RESUME_MARGIN_S
PLATEAU_END = 65000
REQUIRED = ("owner_statement", "issue_cap_s", "phase_cap_s", "commit", "corpus_receipt",
            "cache_manifest_sha256", "config_sha256", "reference_decision_sha256")


class Refused(RuntimeError):
    pass


def require(condition, message):
    if not condition:
        raise Refused(message)


def authorization(path=AUTHORIZATION):
    require(Path(path).is_file(), "no P7 authorization record: GPU actions are not authorized")
    record = json.loads(Path(path).read_text("utf-8"))
    missing = [k for k in REQUIRED if not record.get(k)]
    require(not missing, f"authorization record lacks: {missing}")
    require(record["config_sha256"] == p3b.sha(CONFIG), "authorization names another configuration")
    require(0 < record["phase_cap_s"] <= record["issue_cap_s"], "inconsistent GPU caps")
    return record


def budget(record, journal=LEDGER):
    """Apply the owner's caps to the certified journal arithmetic. Caps are never raised here."""
    ledger.PHASE = PHASE
    ledger.PHASE_CAP_S = float(record["phase_cap_s"])
    ledger.ISSUE_CAP_S = float(record["issue_cap_s"])
    entries = json.loads(Path(journal).read_text())
    require(not ledger.totals(entries)["open"], "an earlier GPU attempt never closed")
    return ledger.remaining(entries)


def session_seconds(remaining):
    seconds = int(min(SESSION_S, remaining))
    require(seconds > MARGIN_S + 600, f"not enough authorized GPU budget: {seconds} s")
    return seconds


def other_jobs():
    own = {os.getpid(), os.getppid()}
    found = subprocess.run(["pgrep", "-f", r"llm_lab\.train|evaluate_validation"], capture_output=True, text=True).stdout.split()
    return [p for p in found if int(p) not in own]


def blockers(telemetry=None):
    """Everything that stops a GPU start, listed instead of raising. CPU only."""
    found = []

    def check(name, action):
        try:
            action()
        except Exception as error:  # reported, never swallowed: any entry blocks the start
            found.append(f"{name}: {str(error)[:160]}")

    check("autorizacion", authorization)
    check("cache", lambda: require((CACHE / "COMPLETE").is_file(), "the GEN-02 cache has not been built"))
    check("presupuesto", lambda: session_seconds(budget(authorization())))

    def published():
        from llm_lab.train.authorization import require_published_code
        require_published_code()

    def receipt():
        from llm_lab.train.authorization import require_corpus_authorization
        manifest = json.loads((CACHE / "manifest.json").read_text())
        require_corpus_authorization(manifest, authorization()["corpus_receipt"])

    def decision():
        import gen02_data as g
        admission = json.loads((ROOT / "admission.json").read_text())
        g.require_approval(g.APPROVAL, admission["plan"]["plan_rows_sha256"], admission["selection"]["sha256"])
        require(p3b.sha(g.APPROVAL) == authorization()["reference_decision_sha256"], "authorization names another decision")

    def matches_admission():
        expected = json.loads((ROOT / "admission.json").read_text())["expected_train_cache"]
        train = json.loads((CACHE / "manifest.json").read_text())["splits"]["train"]
        require(all(train[k] == expected[k] for k in ("ids_sha256", "offsets_sha256", "order_sha256")), "cache differs from the admission")

    def pinned():
        for line in (ROOT / "pins.sha256").read_text().split("\n"):
            if line:
                digest, name = line.split()
                require(p3b.sha(ROOT / name) == digest, f"file changed after P6.3: {name}")

    check("decision sobre referencias", decision)
    check("cache segun admision", matches_admission)
    check("archivos fijados", pinned)
    check("codigo publicado", published)
    check("recibo de corpus", receipt)
    check("disco", lambda: require(shutil.disk_usage(CONTROL).free > 100 * 1024**3, "less than 100 GiB free"))
    check("duplicado", lambda: require(not other_jobs(), "another training or evaluation process exists"))
    check("telemetria", lambda: require(telemetry is not None and p3b.telemetry_ok(telemetry) is None, "no fresh safe telemetry"))
    return found


class Lease:
    """The engine's supervisor lease: the trainer stops itself if this process disappears."""

    def __init__(self, path, run, seconds, period=2.0):
        self.path, self.run, self.period = Path(path), str(run), period
        self.deadline = time.time() + seconds
        self.done = threading.Event()
        self.thread = threading.Thread(target=self.beat, daemon=True)

    def write(self):
        payload = {"run": self.run, "parent": os.getpid(), "deadline": self.deadline,
                   "heartbeat": time.clock_gettime(time.CLOCK_BOOTTIME)}
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(json.dumps(payload))
        temporary.replace(self.path)

    def beat(self):
        while not self.done.wait(self.period):
            self.write()

    def __enter__(self):
        self.write()
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.done.set()
        self.thread.join(timeout=5)
        self.path.unlink(missing_ok=True)


def command(action, telemetry, seconds, record, max_steps):
    value = [str(PYTHON), "-B", "-m", "llm_lab.train", action, "--run-dir", str(RUN),
             "--telemetry", str(telemetry), "--max-seconds", str(seconds - MARGIN_S),
             "--max-steps", str(max_steps), "--authorize-corpus-training", record["corpus_receipt"]]
    if action == "start":
        value += ["--config", str(CONFIG), "--cache", str(CACHE), "--device", "gpu"]
    return value


def current_step(run=RUN):
    from llm_lab.train import checkpoint

    _, manifest, _ = checkpoint.latest(run / "checkpoints")
    return manifest["step"]


def preserve_plateau(run=RUN, target=PLATEAU, step=PLATEAU_END):
    """Copy the last plateau checkpoint out of the retention window, verified on both sides."""
    from llm_lab.train import checkpoint

    source = run / "checkpoints" / checkpoint.name_for(step)
    manifest = checkpoint.verify(source)
    destination = target / source.name
    if not destination.exists():
        target.mkdir(parents=True, exist_ok=True)
        staging = target / f".tmp-{source.name}"
        shutil.copytree(source, staging)
        checkpoint.verify(staging)
        staging.rename(destination)
    require(checkpoint.verify(destination)["state_sha256"] == manifest["state_sha256"], "plateau copy differs")
    return {"preserved": str(destination), "state_sha256": manifest["state_sha256"]}


def target_steps(step, total, until=None):
    """The first leg ends exactly at the end of the plateau so that state can be preserved.
    `until` shortens a leg (the opening gate); it is not a trajectory change."""
    goal = PLATEAU_END if step < PLATEAU_END else total
    if until is not None:
        require(step < until <= goal, f"--until must lie in ({step}, {goal}]")
        goal = until
    return goal


def record_interruption(entry, path=INTERRUPTIONS):
    with Path(path).open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"utc": datetime.now(UTC).isoformat(timespec="seconds"), **entry}) + "\n")


def run_session(action, telemetry, until=None):
    from llm_lab.train.config import TrainConfig
    from llm_lab.train.control import RunDirectory

    problems = blockers(telemetry)
    require(not problems, "blocked: " + "; ".join(problems))
    record = authorization()
    require(p3b.git(CHECKOUT, "rev-parse", "HEAD") == record["commit"], "checkout is not the authorized commit")
    require(p3b.sha(CACHE / "manifest.json") == record["cache_manifest_sha256"], "cache differs")
    total = TrainConfig.load(CONFIG).limits.max_steps
    step = 0 if action == "start" else current_step()
    if step >= PLATEAU_END:
        preserve_plateau()
    goal = target_steps(step, total, until)
    seconds = session_seconds(budget(record))
    env = p3b.environment(CHECKOUT)
    lease = ROOT / "supervisor-lease.json"
    env["LLM_LAB_SUPERVISOR_LEASE"] = str(lease)
    p3b.CHECKOUT = CHECKOUT
    with Lease(lease, RUN, seconds):
        outcome = p3b.supervise(command(action, telemetry, seconds, record, goal), env, f"GEN-02 {action}",
                                seconds, telemetry, run=RunDirectory(RUN), journal=LEDGER)
    status = RunDirectory(RUN).read_status() or {}
    record_interruption({"action": action, "from_step": step, "goal": goal, **outcome, "status": status})
    return {**outcome, "status": status}


def evaluate_final(telemetry, seconds=1200):
    """Validation of the newest checkpoint under its own reservation, with the engine's guards."""
    from llm_lab.train.control import RunDirectory

    problems = blockers(telemetry)
    require(not problems, "blocked: " + "; ".join(problems))
    record = authorization()
    require(budget(record) >= seconds, "not enough authorized GPU budget to evaluate")
    p3b.CHECKOUT = CHECKOUT
    value = [str(PYTHON), "-B", "-m", "llm_lab.train", "evaluate", "--run-dir", str(RUN), "--telemetry", str(telemetry)]
    outcome = p3b.supervise(value, p3b.environment(CHECKOUT), "GEN-02 final evaluation", seconds, telemetry,
                            run=RunDirectory(RUN), journal=LEDGER)
    record_interruption({"action": "evaluate-final", **outcome})
    return outcome


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("preflight", "status", "train", "resume", "preserve-plateau", "final-check",
                                        "evaluate-final", "reconcile"))
    cli.add_argument("--until", type=int)
    cli.add_argument("--telemetry", type=Path)
    cli.add_argument("--owner-authorized-p7", action="store_true")
    cli.add_argument("--entry", type=int)
    cli.add_argument("--used", type=float)
    cli.add_argument("--evidence")
    args = cli.parse_args(argv)
    if args.action == "preflight":
        found = blockers(args.telemetry)
        print(json.dumps({"ready": not found, "blockers": found}, ensure_ascii=False, indent=1))
        return 0 if not found else 3
    if args.action == "status":
        entries = json.loads(LEDGER.read_text())
        print(json.dumps({"charged_s": round(sum(ledger.charged(e) for e in entries), 3),
                          "open": ledger.totals(entries)["open"]}, indent=1))
        return 0
    if args.action == "evaluate-final":
        require(args.owner_authorized_p7 and args.telemetry is not None, "GPU actions need --owner-authorized-p7 and --telemetry")
        print(json.dumps(evaluate_final(args.telemetry), indent=1))
        return 0
    if args.action in ("train", "resume"):
        require(args.owner_authorized_p7, "GPU actions need --owner-authorized-p7")
        require(args.telemetry is not None, "--telemetry is required")
        print(json.dumps(run_session("start" if args.action == "train" else "resume", args.telemetry, args.until), indent=1))
        return 0
    if args.action == "preserve-plateau":
        print(json.dumps(preserve_plateau(), indent=1))
        return 0
    if args.action == "final-check":
        from llm_lab.train import checkpoint
        from llm_lab.train.config import TrainConfig

        admission = json.loads((ROOT / "admission.json").read_text())["counters"]
        path, manifest, _ = checkpoint.latest(RUN / "checkpoints")
        observed = {"step": manifest["counters"]["step"], "input_tokens": manifest["counters"]["input_tokens"],
                    "targets": manifest["counters"]["targets"]}
        expected = {"step": TrainConfig.load(CONFIG).limits.max_steps, "input_tokens": admission["input_tokens"],
                    "targets": admission["targets"]}
        require(observed == expected, f"final counters differ: {observed} != {expected}")
        print(json.dumps({"checkpoint": str(path), **observed}, indent=1))
        return 0
    require(None not in (args.entry, args.used) and args.evidence, "reconcile needs --entry --used --evidence")
    ledger.reconcile(LEDGER, args.entry, args.used, args.evidence)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
