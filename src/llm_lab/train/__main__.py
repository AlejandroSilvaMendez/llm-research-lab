"""Command line: prepare, start, status, pause, unpause, stop, resume, evaluate, dry-run."""

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from filelock import FileLock, Timeout

from .cache import build_corpus, build_fixture, verify_cache
from .config import ROOT, TrainConfig
from .control import PAUSE_REQUEST, STOP_REQUEST, RunDirectory, write_json_atomic

# Training on corpus tokens updates real weights and belongs to a later authorized phase.
CORPUS_AUTHORIZATION = "FASE-06"


def emit(payload):
    print(json.dumps(payload, indent=2, sort_keys=True))


def prepare(args):
    if args.fixture:
        return build_fixture(args.output, seed=args.seed)
    return build_corpus(args.output, args.tokenizer_config, args.artifact, args.model_config)


def require_corpus_authorization(manifest, value):
    expected = ({"DATASET-0002": "GEN-01-NIGHT"}.get(
        manifest.get("provenance", {}).get("dataset_id"), CORPUS_AUTHORIZATION
    ))
    if manifest["kind"] == "corpus" and value != expected:
        raise ValueError(
            "Weight updates on corpus data are not authorized. They require the owner's approval "
            f"of the next phase and --authorize-corpus-training {expected}"
        )


def require_thermal_protection(manifest, device, config, telemetry):
    """A GPU run on corpus data cannot start without enforced temperature telemetry."""
    if manifest["kind"] != "corpus" or device != "gpu":
        return
    if not config.safety.require_telemetry or not telemetry:
        raise ValueError(
            "GPU training on corpus data requires safety.require_telemetry and --telemetry"
        )


def create_run(args):
    run = RunDirectory(args.run_dir)
    if run.run_file.exists():
        raise ValueError("Run directory already initialized; use resume")
    config = TrainConfig.load(args.config).with_limits(
        max_steps=args.max_steps, max_seconds=args.max_seconds
    )
    manifest = verify_cache(args.cache)
    require_corpus_authorization(manifest, args.authorize_corpus_training)
    run.path.mkdir(parents=True, exist_ok=True)
    write_json_atomic(
        run.run_file,
        {
            "config": config.to_dict(),
            "cache": str(Path(args.cache).resolve()),
            "device": args.device,
            "corpus_authorization": args.authorize_corpus_training,
        },
    )
    return run


def run_settings(run, args):
    settings = json.loads(run.run_file.read_text(encoding="utf-8"))
    config = TrainConfig.from_dict(settings["config"]).with_limits(
        max_steps=args.max_steps, max_seconds=args.max_seconds
    )
    manifest = verify_cache(settings["cache"])
    require_corpus_authorization(
        manifest, args.authorize_corpus_training or settings["corpus_authorization"]
    )
    require_thermal_protection(manifest, settings["device"], config, args.telemetry)
    return settings, config


def execute(run, args, *, resume):
    """Foreground trainer process holding the run lock and, on GPU, the checkout compute lock."""
    from .engine import Trainer

    settings, config = run_settings(run, args)
    try:
        with run.lock():
            shared = ROOT / "artifacts"
            shared.mkdir(exist_ok=True)
            compute = FileLock(shared / "diagnostic.lock", timeout=0)
            if settings["device"] == "gpu":
                compute.acquire()
            try:
                write_json_atomic(
                    run.path / "process.json",
                    {"pid": os.getpid(), "session_id": os.getsid(0)},
                )
                trainer = Trainer(
                    run,
                    config,
                    settings["cache"],
                    settings["device"],
                    telemetry=args.telemetry,
                    allow_code_change=getattr(args, "allow_code_change", False),
                )
                trainer.fit(resume=resume)
            finally:
                if compute.is_locked:
                    compute.release()
    except Timeout:
        raise ValueError("Another process holds this run or the compute lock") from None
    return 0


def launch(run, args, *, resume):
    """Start the trainer in its own session so that it outlives the launching shell.

    The launch lock covers the window before the child holds the run lock, so a concurrent
    launcher can neither clear requests nor replace the status of a starting trainer.
    """
    try:
        with FileLock(run.path / "launch.lock", timeout=0):
            return _launch(run, args, resume=resume)
    except Timeout:
        raise ValueError("Another launcher is starting this run") from None


def _launch(run, args, *, resume):
    if run.active():
        raise ValueError("This run already has an active process")
    run.clear(STOP_REQUEST)
    run.clear(PAUSE_REQUEST)
    if not args.detach:
        return execute(run, args, resume=resume)
    run_settings(run, args)
    command = [sys.executable, "-m", "llm_lab.train", "_execute", "--run-dir", str(run.path)]
    if resume:
        command.append("--resume")
    if getattr(args, "allow_code_change", False):
        command.append("--allow-code-change")
    for flag, value in (
        ("--max-steps", args.max_steps),
        ("--max-seconds", args.max_seconds),
        ("--telemetry", args.telemetry),
        ("--authorize-corpus-training", args.authorize_corpus_training),
    ):
        if value is not None:
            command += [flag, str(value)]
    search = [str(ROOT / "src"), os.environ.get("PYTHONPATH", "")]
    environment = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, search))}
    run.status_file.unlink(missing_ok=True)
    with run.console.open("ab") as console:
        process = subprocess.Popen(
            command,
            cwd=ROOT,
            env=environment,
            stdin=subprocess.DEVNULL,
            stdout=console,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        status = run.read_status()
        own = status.get("pid") == process.pid
        if own and status["state"] in ("running", "paused", "completed", "stopped"):
            emit({"launched": True, "pid": process.pid, "status": status})
            return 0
        if process.poll() is not None:
            break
        time.sleep(0.1)
    emit({"launched": False, "pid": process.pid, "status": run.read_status()})
    return 1


def evaluate_run(args):
    """Deterministic validation without gradients, from the newest valid checkpoint."""
    run = RunDirectory(args.run_dir)
    settings = json.loads(run.run_file.read_text(encoding="utf-8"))
    config = TrainConfig.from_dict(settings["config"])
    # The same exclusions as training: no evaluation beside an active trainer of this run,
    # one GPU workload per checkout, and the thermal guard between batches.
    try:
        with run.lock():
            compute = FileLock(ROOT / "artifacts" / "diagnostic.lock", timeout=0)
            if settings["device"] == "gpu":
                (ROOT / "artifacts").mkdir(exist_ok=True)
                compute.acquire()
            try:
                return _evaluate_checkpoint(run, settings, config, args)
            finally:
                if compute.is_locked:
                    compute.release()
    except Timeout:
        raise ValueError(
            "The run has an active process or another GPU workload holds the compute lock"
        ) from None


def _evaluate_checkpoint(run, settings, config, args):
    from . import checkpoint
    from .batching import evaluation_plan
    from .engine import EvaluationInterrupted, Trainer, evaluate

    trainer = Trainer(
        run, config, settings["cache"], settings["device"], telemetry=args.telemetry
    )
    blocked = trainer.thermal.check()[0]
    if blocked:
        raise RuntimeError(f"Evaluation refused: {blocked}")
    path, manifest, rejected = checkpoint.latest(run.checkpoints)
    expected = trainer.fingerprint()
    # Evaluation updates nothing, so a code change only needs to be reported.
    expected["code"] = manifest["fingerprint"].get("code")
    state = checkpoint.load(path, expected)
    trainer._build()
    trainer.model.load_state_dict(state["model"])
    plan = evaluation_plan(
        trainer.validation_set, config.microbatch, config.seed, args.max_batches
    )
    try:
        result = evaluate(
            trainer.model,
            trainer.validation_set,
            plan,
            trainer.device,
            config.precision,
            config.batching.pad_multiple,
            guard=lambda: trainer.thermal.check()[0],
        )
    except EvaluationInterrupted as interrupted:
        raise RuntimeError(f"Evaluation stopped: {interrupted.reason}") from None
    return {
        "checkpoint": path.name,
        "rejected_newer": len(rejected),
        "code_matches_checkpoint": expected["code"] == trainer.fingerprint()["code"],
        **result,
    }


def parser():
    root = argparse.ArgumentParser(prog="llm_lab.train", description=__doc__)
    commands = root.add_subparsers(dest="command", required=True)

    action = commands.add_parser("prepare", help="build a token cache (data interpreter)")
    action.add_argument("--output", type=Path, required=True)
    action.add_argument("--fixture", action="store_true", help="synthetic documents only")
    action.add_argument("--seed", type=int, default=20261202)
    action.add_argument("--tokenizer-config", type=Path, default="configs/tokenizer/gen00.json")
    action.add_argument(
        "--artifact", type=Path, default="artifacts/tokenizer/EXP-TOK-002/bpe-8192"
    )
    action.add_argument("--model-config", type=Path, default="configs/model/gen00.json")

    def run_options(action):
        action.add_argument("--run-dir", type=Path, required=True)
        action.add_argument("--max-steps", type=int)
        action.add_argument("--max-seconds", type=float)
        action.add_argument("--telemetry", help="CSV written by the Windows GPU sampler")
        action.add_argument("--authorize-corpus-training")

    action = commands.add_parser("start", help="create a run and train")
    run_options(action)
    action.add_argument("--config", type=Path, required=True)
    action.add_argument("--cache", type=Path, required=True)
    action.add_argument("--device", choices=("gpu", "cpu"), default="gpu")
    action.add_argument("--detach", action="store_true")
    code_change = "accept a checkpoint written by different trajectory code (logged)"
    action = commands.add_parser("resume", help="continue from the newest valid checkpoint")
    run_options(action)
    action.add_argument("--detach", action="store_true")
    action.add_argument("--allow-code-change", action="store_true", help=code_change)
    action = commands.add_parser("_execute", help=argparse.SUPPRESS)
    run_options(action)
    action.add_argument("--resume", action="store_true")
    action.add_argument("--allow-code-change", action="store_true", help=argparse.SUPPRESS)

    for name, text in (
        ("status", "show state and liveness"),
        ("stop", "checkpoint and exit at the next step boundary"),
        ("pause", "checkpoint and idle (the process keeps its memory)"),
        ("unpause", "continue a paused process"),
    ):
        action = commands.add_parser(name, help=text)
        action.add_argument("--run-dir", type=Path, required=True)
        if name == "stop":
            action.add_argument("--signal", action="store_true", help="also send SIGTERM")

    action = commands.add_parser("evaluate", help="validation loss of a run, no updates")
    action.add_argument("--run-dir", type=Path, required=True)
    action.add_argument("--max-batches", type=int)
    action.add_argument("--telemetry", help="CSV written by the Windows GPU sampler")
    action = commands.add_parser("dry-run", help="read and forward real batches, no updates")
    action.add_argument("--cache", type=Path, required=True)
    action.add_argument("--config", type=Path, required=True)
    action.add_argument("--device", choices=("gpu", "cpu"), default="gpu")
    action.add_argument("--forward-batches", type=int, default=100)
    action.add_argument("--validation-batches", type=int)
    action.add_argument("--microbatches", type=int, nargs="+", default=[8, 16])
    action.add_argument("--telemetry")
    action.add_argument("--output", type=Path, required=True)
    return root


def signal_process(run):
    """Signal the trainer only while it holds the run lock, so the PID is current."""
    if not run.active():
        return False
    process = json.loads((run.path / "process.json").read_text(encoding="utf-8"))
    os.kill(process["pid"], signal.SIGTERM)
    return True


def dispatch(args):
    if args.command == "prepare":
        emit(prepare(args))
        return 0
    if args.command == "start":
        return launch(create_run(args), args, resume=False)
    if args.command == "dry-run":
        from .dry_run import dry_run

        emit(dry_run(args))
        return 0
    if args.command == "evaluate":
        emit(evaluate_run(args))
        return 0
    run = RunDirectory(args.run_dir)
    if not run.run_file.exists():
        raise ValueError("Not a run directory")
    if args.command == "_execute":
        return execute(run, args, resume=args.resume)
    if args.command == "resume":
        return launch(run, args, resume=True)
    if args.command == "status":
        emit(run.read_status())
        return 0
    if args.command == "unpause":
        run.clear(PAUSE_REQUEST)
        emit({"requested": "unpause", "active": run.active()})
        return 0
    if not run.active():
        emit({"requested": None, "active": False, "note": "no active process"})
        return 1
    run.request(STOP_REQUEST if args.command == "stop" else PAUSE_REQUEST)
    sent = args.command == "stop" and args.signal and signal_process(run)
    emit({"requested": args.command, "active": True, "signal_sent": bool(sent)})
    return 0


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        return dispatch(args)
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        print(f"train: {type(error).__name__}: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
