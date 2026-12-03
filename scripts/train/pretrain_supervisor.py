"""Drive an authorized pretraining run segment by segment without an agent in the loop.

Each segment is a detached `resume` of the same run with its own time limit. While it runs the
supervisor applies the stop criteria of FASE 06 (issue #6) that are stricter than the engine's
own guards, and requests a checkpointed stop when one is met. It never changes weights,
learning rate, seed or configuration, and it never restarts a run after a failed check.
"""

import argparse
import json
import math
import statistics
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from llm_lab.train.control import (  # noqa: E402
    STOP_REQUEST,
    RunDirectory,
    utc_now,
    write_json_atomic,
)

SUSTAINED_C = 75.0
SUSTAINED_WINDOW_S = 30.0
MIN_INPUT_TOKENS_S = 30_000.0
SPEED_RECORDS = 20  # logged steps, 200 optimizer steps at log_every=10
SPEED_SKIP = 2  # logged steps ignored at the start of each session
LOSS_RECORDS = 10  # logged steps per smoothing window
LOSS_RISE = 0.5
WARMUP_STEPS = 200
UNIGRAM_GATE_STEP = 500
BIGRAM_DIAGNOSTIC_STEP = 2000
OVERFIT_RISE = 0.02
RESUMABLE_ENDS = ("max_seconds",)


def read_samples(path, since):
    """(timestamp, temperature) pairs newer than `since`, from the end of the sampler CSV."""
    try:
        with open(path, "rb") as stream:
            stream.seek(0, 2)
            stream.seek(max(0, stream.tell() - 16384))
            lines = stream.read().decode("ascii", errors="replace").splitlines()
    except OSError:
        return []
    samples = []
    for line in lines:
        parts = line.split(",")
        if len(parts) != 5:
            continue
        try:
            moment = datetime.fromisoformat(parts[0].rstrip("Z")[:26]).replace(tzinfo=UTC)
            value = float(parts[1])
        except ValueError:
            continue
        if moment.timestamp() >= since and math.isfinite(value):
            samples.append((moment.timestamp(), value))
    return samples


def sustained_heat(samples, window_s=SUSTAINED_WINDOW_S, limit_c=SUSTAINED_C):
    """Mean temperature at or above the limit over a window that is actually covered."""
    if not samples:
        return None
    end = samples[-1][0]
    recent = [(moment, value) for moment, value in samples if moment >= end - window_s]
    if recent[-1][0] - recent[0][0] < 0.8 * window_s:
        return None
    mean = statistics.fmean(value for _, value in recent)
    return mean if mean >= limit_c else None


def slow_throughput(session_steps):
    """Input tokens per second over the last logged steps of the current session."""
    usable = session_steps[SPEED_SKIP:]
    if len(usable) < SPEED_RECORDS:
        return None
    recent = usable[-SPEED_RECORDS:]
    rate = sum(r["input_tokens"] for r in recent) / sum(r["seconds"] for r in recent)
    return rate if rate < MIN_INPUT_TOKENS_S else None


def loss_rise(steps):
    """Rise between two adjacent smoothing windows of logged training loss after warmup."""
    usable = [r["loss"] for r in steps if r["step"] > WARMUP_STEPS]
    if len(usable) < 2 * LOSS_RECORDS:
        return None
    before = statistics.fmean(usable[-2 * LOSS_RECORDS : -LOSS_RECORDS])
    after = statistics.fmean(usable[-LOSS_RECORDS:])
    return after - before if after - before > LOSS_RISE else None


def validation_verdict(evaluations, unigram, batches_per_epoch):
    """Stop reason from the fixed validation curve, compared on the same target subset."""
    if not evaluations:
        return None
    last = evaluations[-1]
    if last["step"] == UNIGRAM_GATE_STEP and last["loss"] >= unigram:
        return "validation_not_below_unigram"
    after_first_epoch = [e for e in evaluations if e["step"] >= batches_per_epoch]
    if len(after_first_epoch) >= 3:
        first, second, third = (e["loss"] for e in after_first_epoch[-3:])
        if second - first > OVERFIT_RISE and third - second > OVERFIT_RISE:
            return "validation_rose_twice"
    return None


def read_events(path):
    if not path.exists():
        return []
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            records.append(json.loads(line))
        except ValueError:
            continue  # A line still being written.
    return records


def curves(events):
    """Training and validation records, and the records of the newest session."""
    steps = [e for e in events if e["event"] == "step"]
    evaluations = [e for e in events if e["event"] == "evaluation"]
    start = 0
    for index, record in enumerate(events):
        if record["event"] in ("started", "resumed"):
            start = index
    session = [e for e in events[start:] if e["event"] == "step"]
    return steps, evaluations, session


def batches_per_epoch(events, accumulation):
    for record in events:
        if "batches_per_epoch" in record:
            return math.ceil(record["batches_per_epoch"] / accumulation)
    raise ValueError("The run has no started event")


def gpu_seconds(ledger):
    return sum(entry["seconds"] for entry in ledger)


class Supervisor:
    def __init__(self, args):
        self.run = RunDirectory(args.run_dir)
        self.telemetry = args.telemetry
        self.output = Path(args.state)
        baselines = json.loads(Path(args.baselines).read_text(encoding="utf-8"))
        self.unigram = baselines["fixed_subset"]["unigram_add_one"]
        self.bigram = baselines["fixed_subset"]["bigram_add_one"]
        self.budget_s = args.gpu_budget_s
        self.reserve_s = args.gpu_reserve_s
        self.settings = json.loads(self.run.run_file.read_text(encoding="utf-8"))
        self.state = {"segments": [], "verdict": None, "notes": []}
        if self.output.exists():
            self.state = json.loads(self.output.read_text(encoding="utf-8"))
        self.ledger_path = Path(args.ledger)

    def ledger(self):
        if not self.ledger_path.exists():
            return []
        return json.loads(self.ledger_path.read_text(encoding="utf-8"))

    def charge(self, kind, seconds):
        entries = self.ledger()
        entries.append({"utc": utc_now(), "kind": kind, "seconds": round(seconds, 1)})
        write_json_atomic(self.ledger_path, entries)

    def publish(self, activity):
        self.state.update(
            activity=activity,
            updated_utc=utc_now(),
            gpu_seconds=round(gpu_seconds(self.ledger()), 1),
        )
        write_json_atomic(self.output, self.state)

    def train_sh(self, *arguments):
        command = [str(ROOT / "scripts/linux/train.sh"), *arguments]
        return subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=180)

    def check(self, session_started):
        events = read_events(self.run.events_file)
        steps, evaluations, session = curves(events)
        heat = sustained_heat(read_samples(self.telemetry, session_started))
        if heat is not None:
            return "sustained_heat", round(heat, 2)
        speed = slow_throughput(session)
        if speed is not None:
            return "low_throughput", round(speed)
        rise = loss_rise(steps)
        if rise is not None:
            return "training_loss_rise", round(rise, 3)
        if evaluations:
            epoch = batches_per_epoch(events, self.settings["config"]["accumulation"])
            verdict = validation_verdict(evaluations, self.unigram, epoch)
            if verdict:
                return verdict, round(evaluations[-1]["loss"], 4)
            reached = [e for e in evaluations if e["step"] == BIGRAM_DIAGNOSTIC_STEP]
            note = "bigram_diagnostic"
            if reached and not any(n["kind"] == note for n in self.state["notes"]):
                self.state["notes"].append(
                    {"kind": note, "loss": reached[0]["loss"], "bigram": self.bigram}
                )
        return None

    def segment(self, seconds):
        remaining = self.budget_s - self.reserve_s - gpu_seconds(self.ledger())
        limit = min(seconds, remaining)
        if limit < 30:
            return "gpu_budget_exhausted"
        before = len(read_events(self.run.events_file))
        session_started = time.time()
        launched = self.train_sh(
            "resume", "--run-dir", str(self.run.path), "--telemetry", self.telemetry,
            "--max-seconds", str(limit), "--detach",
        )  # fmt: skip
        if launched.returncode:
            self.state["notes"].append(
                {"kind": "launch_failed", "detail": (launched.stdout + launched.stderr)[-1500:]}
            )
            self.charge("training", time.time() - session_started)
            return "launch_failed"
        halted = None
        while self.run.active():
            if halted is None:
                found = self.check(session_started)
                if found:
                    halted = {"reason": found[0], "value": found[1], "utc": utc_now()}
                    self.run.request(STOP_REQUEST)
            self.publish("training")
            time.sleep(5)
        elapsed = time.time() - session_started
        self.charge("training", elapsed)
        status = self.run.read_status()
        if halted is None:  # Records written just before the trainer exited.
            found = self.check(session_started)
            if found and found[0] != "sustained_heat":
                halted = {"reason": found[0], "value": found[1], "utc": utc_now()}
        new = read_events(self.run.events_file)[before:]
        steps = [e for e in new if e["event"] == "step"]
        temperatures = [e["gpu_c"] for e in steps if "gpu_c" in e]
        tokens = sum(e["input_tokens"] for e in steps[SPEED_SKIP:])
        spent = sum(e["seconds"] for e in steps[SPEED_SKIP:])
        summary = {
            "limit_s": limit,
            "wall_s": round(elapsed, 1),
            "state": status.get("state"),
            "reason": status.get("reason"),
            "step": status.get("step"),
            "halted": halted,
            "last_loss": steps[-1]["loss"] if steps else None,
            "input_tokens_per_s": round(tokens / spent) if spent else None,
            "max_logged_gpu_c": max(temperatures, default=None),
        }
        self.state["segments"].append(summary)
        if halted:
            return halted["reason"]
        if status.get("state") == "completed" and status.get("reason") in RESUMABLE_ENDS:
            return None
        return status.get("reason") or status.get("state")

    def drive(self, segments):
        for seconds in segments:
            self.publish("launching")
            verdict = self.segment(seconds)
            if verdict:
                self.state["verdict"] = verdict
                self.publish("finished")
                return 0 if verdict == "max_steps" else 2
        self.state["verdict"] = "segments_done"
        self.publish("finished")
        return 0


def parser():
    root = argparse.ArgumentParser(description=__doc__)
    root.add_argument("--run-dir", type=Path, required=True)
    root.add_argument("--telemetry", required=True)
    root.add_argument("--baselines", type=Path, required=True)
    root.add_argument("--state", type=Path, required=True)
    root.add_argument("--ledger", type=Path, required=True)
    root.add_argument("--segments", type=float, nargs="+", required=True)
    root.add_argument("--gpu-budget-s", type=float, default=3600)
    root.add_argument("--gpu-reserve-s", type=float, default=600)
    root.add_argument("--detach", action="store_true")
    return root


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    args = parser().parse_args(argv)
    if args.detach:
        command = [sys.executable, str(Path(__file__).resolve())]
        command += [value for value in argv if value != "--detach"]
        with args.state.with_suffix(".log").open("ab") as log:
            process = subprocess.Popen(
                command,
                cwd=ROOT,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        print(json.dumps({"supervisor_pid": process.pid}))
        return 0
    from filelock import FileLock

    with FileLock(str(args.state) + ".lock", timeout=0):
        supervisor = Supervisor(args)
        try:
            return supervisor.drive(args.segments)
        except BaseException:
            # Losing the supervisor must not leave an unwatched run training.
            if supervisor.run.active():
                supervisor.run.request(STOP_REQUEST)
            raise


if __name__ == "__main__":
    sys.exit(main())
