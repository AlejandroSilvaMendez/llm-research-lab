"""Continue GEN-01 with the original optimizer, a stage-relative LR, and best retention."""

import hashlib
import math
import os
import subprocess
import sys
from pathlib import Path

import gen01_night as night
from filelock import FileLock

from llm_lab.train import checkpoint
from llm_lab.train.config import TrainConfig
from llm_lab.train.control import RunDirectory, write_json_atomic
from llm_lab.train.engine import TRAJECTORY_SOURCES, Trainer

ROOT = night.ROOT
BASE = night.OUT
OUT = BASE.parent / "GEN01-STAGE2"
BASE_COMMIT = "ec6c24729ebeea6bbfa57909f2883ab0f0628afb"
START = 15_899
END = START * 5
ALLOWANCE = 14_400
GLOBAL = 40 * 3600


def source_identity():
    digest = hashlib.sha256()
    for name in TRAJECTORY_SOURCES:
        contents = subprocess.check_output(
            ["git", "show", f"{BASE_COMMIT}:src/llm_lab/{name}"], cwd=ROOT
        )
        digest.update(name.encode("ascii") + b"\0" + contents + b"\0")
    return {"trajectory_sha256": digest.hexdigest()}


def prepare(run, baseline, csv):
    source = BASE / "run/checkpoints/step-000015899"
    old = night.load(BASE / "run/run.json")
    cfg = TrainConfig.from_dict(old["config"])
    original = Trainer(run, cfg, old["cache"], "gpu", telemetry=csv)
    expected = original.fingerprint()
    expected["code"] = source_identity()
    if checkpoint.verify(source)["state_sha256"] != baseline["checkpoint"]["state_sha256"]:
        raise ValueError("Checkpoint differs from the evaluated checkpoint")
    state = checkpoint.load(source, expected)
    tail_lr = cfg.schedule.lr(START, cfg.optimizer.lr)
    if state["schedule"]["next_lr"] != tail_lr or state["counters"]["step"] != START:
        raise ValueError("Source counters and schedule mismatch")
    if state["sampler"]["epoch"] != 0 or state["sampler"]["cursor"] != len(
        original._sampler(state["sampler"]).plan
    ):
        raise ValueError("The checkpoint is not at the end of its first epoch")
    if not state["optimizer"]["state"]:
        raise ValueError("Optimizer moments are absent")
    config = cfg.to_dict()
    config["name"] = "gen01-stage2"
    config["optimizer"]["lr"] = 0.0002
    config["schedule"].update(
        stage_start=START,
        start_lr=tail_lr,
        warmup_steps=397,
        total_steps=END - START,
        min_lr=0.00002,
    )
    config["limits"].update(max_steps=END, max_seconds=ALLOWANCE)
    new = TrainConfig.from_dict(config)
    assert new.schedule.lr(START, new.optimizer.lr) == tail_lr
    assert new.schedule.lr(START + 397, new.optimizer.lr) == new.optimizer.lr
    assert math.isclose(new.schedule.lr(END, new.optimizer.lr), 0.00002)
    updated = Trainer(run, new, old["cache"], "gpu", telemetry=csv)
    run.path.mkdir(mode=0o700)
    state["config"] = new.to_dict()
    checkpoint.save(
        run.checkpoints,
        START,
        state,
        updated.fingerprint(),
        keep_last=5,
        provenance={
            **updated.provenance,
            "transition_from": str(source),
            "source_sha256": baseline["checkpoint"]["state_sha256"],
        },
    )
    write_json_atomic(run.run_file, {**old, "config": new.to_dict()})
    plan = night.load(BASE / "plan.json")
    plan.update(
        epochs=5,
        stage_epochs=4,
        planned_steps=END,
        start_step=START,
        unigram_gate_step=-1,
        schedule=new.to_dict()["schedule"],
    )
    write_json_atomic(OUT / "plan.json", plan)


def retain(source, result):
    step = result["step"]
    best_root = OUT / "best"
    best_root.mkdir(exist_ok=True)
    dest = best_root / source.name
    if not dest.exists():
        # Link the verified files outside rolling checkpoint retention.
        verified = checkpoint.verify(source)
        if verified["step"] != step:
            raise ValueError("Validation score and checkpoint step disagree")
        stage = best_root / (source.name + ".staging")
        stage.mkdir()
        for name in ("state.pt", "manifest.json", "COMPLETE"):
            os.link(source / name, stage / name)
        stage.rename(dest)
    previous = night.load(OUT / "best.json") if (OUT / "best.json").exists() else {}
    write_json_atomic(OUT / "best.json", {**result, "path": str(dest)})
    # Keep the stage start and the current best only in this separate retention area.
    if previous and previous["step"] != START and previous["path"] != str(dest):
        old = Path(previous["path"])
        if old.parent == best_root:
            for name in ("state.pt", "manifest.json", "COMPLETE"):
                (old / name).unlink()
            old.rmdir()


class Review:
    def __init__(self, run, baseline):
        self.run = run
        self.baseline = baseline
        self.checked = set()
        self.verdict = None

    def __call__(self):
        _, validation, _ = night.curves(night.read_events(self.run.events_file))
        for row in validation:
            step = row["step"]
            if step in self.checked:
                continue
            if row["targets"] != self.baseline["targets"] or not math.isfinite(row["loss"]):
                self.verdict = "validation_protocol_mismatch"
                return self.verdict
            best = night.load(OUT / "best.json")
            if row["loss"] < best["loss"]:
                path = self.run.checkpoints / checkpoint.name_for(step)
                if not path.exists():
                    return self.verdict  # Its checkpoint is written directly after evaluation.
                retain(path, row)
            self.checked.add(step)
        best = night.load(OUT / "best.json")
        if len(validation) >= 3 and all(v["loss"] > best["loss"] + 0.02 for v in validation[-3:]):
            self.verdict = "sustained_validation_deterioration"
        return self.verdict


def main(csv, resume_reviewed=False):
    os.umask(0o077)
    run = RunDirectory(OUT / "run")
    with FileLock(str(OUT / "supervisor.lock"), timeout=0):
        baseline = night.load(OUT / "baseline.json")
        samples = night.load(OUT / "samples.json")
        if any(len(samples.get(lang, [])) != 10 for lang in ("es", "en")):
            raise ValueError("Bilingual assessment incomplete")
        former = night.load(BASE / "budget.json")
        previous_charge = sum(r.get("seconds", r["reserve"]) for r in former)
        evaluation = night.load(OUT / "evaluation-budget.json")
        eval_charge = evaluation["seconds"]
        night.BUDGET = min(ALLOWANCE - eval_charge, GLOBAL - previous_charge - eval_charge)
        night.OUT, night.LEDGER, night.LEASE = OUT, OUT / "budget.json", OUT / "lease.json"
        write_json_atomic(
            OUT / "budget-limits.json",
            {
                "previous_wall_seconds_conservative": previous_charge,
                "assessment_gpu_seconds": eval_charge,
                "stage_training_seconds_max": night.BUDGET,
                "global_gpu_seconds_max": GLOBAL,
            },
        )
        if reason := night.thermal_reason(csv):
            raise RuntimeError(reason)
        if run.run_file.exists():
            if not resume_reviewed or run.active():
                raise ValueError("Stage already initialized. Review recovery before launch")
            status = run.read_status()
            reason = status.get("reason")
            report = night.load(OUT / "report.json")
            recoverable = {
                "max_seconds",
                "stop_request",
                "thermal_limit",
                "telemetry_unavailable",
                "supervisor_lost",
                "supervisor_identity",
                "supervisor_deadline",
                "signal_SIGTERM",
            }
            rejected_reasons = {
                "sustained_validation_deterioration",
                "validation_protocol_mismatch",
                "low_throughput",
            }
            if report.get("reason") in rejected_reasons or (
                reason not in recoverable and status["state"] != "dead_without_final_status"
            ):
                raise ValueError("Terminal reason requires a new decision")
            checkpoint.latest(run.checkpoints)
        else:
            if resume_reviewed:
                raise ValueError("No stage checkpoint to resume")
            with FileLock(ROOT / "artifacts/diagnostic.lock", timeout=0):
                prepare(run, baseline, csv)
            retain(
                BASE / "run/checkpoints/step-000015899",
                {
                    **baseline["validation"]["fixed"],
                    "step": START,
                },
            )
        review = Review(run, baseline["validation"]["fixed"])
        verdict = "supervisor_error"
        try:
            for seconds in (600, ALLOWANCE):
                verdict = night.segment(
                    run,
                    OUT / "training.json",
                    BASE / "cache",
                    csv,
                    seconds,
                    resume=True,
                    production=True,
                    review=review,
                    min_speed=0.7 * night.load(BASE / "gpu-tested.json")["input_tokens_s"],
                )
                if verdict != "max_seconds":
                    break
        finally:
            night.publish(run, "finished", verdict)
            Path(csv).with_name("stop").touch()
        return (
            0
            if verdict
            in {
                "max_steps",
                "max_seconds",
                "budget_exhausted",
                "sustained_validation_deterioration",
            }
            else 2
        )


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], "--resume-reviewed" in sys.argv[2:]))
