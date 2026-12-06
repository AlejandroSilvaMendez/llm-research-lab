"""Single entry point for P3b. Wraps the unmodified engine with the certified pins and budget.

CPU:  preflight, status, final-check, reconcile
GPU:  reproduce, train, resume, evaluate-final  (each needs --owner-authorized-p3b)
"""

import argparse
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0, str(HERE))

import ledger  # noqa: E402

CHECKOUT = BASE / "train-checkout"
CACHE = BASE / "cache/DATASET-0003-control"
RUN = BASE / "runs/control-0003"
RESULTS = HERE / "results"
LEDGER = HERE / "gpu-ledger.json"
APPROVED_COMMIT = "1b9422514c3096d68c63363fd0f91af20c0085aa"
ENGINE_COMMIT = "4aa6778c4ca3f0e3bd171d891d4b6dd72f78be5d"
RECEIPT = "1bbea8b4c1b8b1a79e5447e3d4667d646e53ff5b1497f1992c4fb90abc8f6870"
PYTHON = Path.home() / "src/llm-research-lab/.venv/bin/python"  # read-only use
MAX_STEPS = 63080
REFERENCE_RESERVE_S = 600
FINAL_RESERVE_S = 600
RESUME_MARGIN_S = 420  # engine setup and final checkpoint inside a training reservation
AUTHORIZED_SESSION_S = 13980  # engine time limit of the authorized training session
FILES = {
    CACHE / "manifest.json": "306840b132dc7370cb19cb0963284bd297f8a1a8c30d7e89303b6d19bbc1b81c",
    CACHE / "plan-rows.tsv": "af89426dfd25bcd3eb27e6086760f8258c6237b0dc6d0509341138ef7e775c75",
    HERE / "model.json": "8d2da0ee0bf2c8ceb988b1f6d844b399d8a634fcd2c930dc5b585f19379c30f7",
}


class Refused(RuntimeError):
    pass


def require(condition, message):
    if not condition:
        raise Refused(message)


def sha(path):
    state = hashlib.sha256()
    with open(path, "rb") as stream:
        while block := stream.read(1 << 22):
            state.update(block)
    return state.hexdigest()


def environment(checkout):
    env = {k: v for k, v in os.environ.items() if not k.startswith("LLM_LAB_")}
    env.update(
        PYTHONPATH=str(checkout / "src"),
        PYTHONDONTWRITEBYTECODE="1",
        GIT_OPTIONAL_LOCKS="0",
        HSA_ENABLE_DXG_DETECTION="1",
        PATH="/opt/rocm-7.2.1/bin:" + env.get("PATH", ""),
        LD_LIBRARY_PATH="/opt/rocm-7.2.1/lib:/opt/rocm/lib",
    )
    return env


def git(checkout, *args):
    return subprocess.run(["git", *args], cwd=checkout, check=True, capture_output=True,
                          text=True, env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"}).stdout.strip()


def pinned_config():
    from llm_lab.train.config import TrainConfig

    return TrainConfig.load(HERE / "training.json")


def preflight(checkout=CHECKOUT, published=True):
    """Everything that can be checked without a GPU. Raises on the first failure."""
    import llm_lab.train.engine as engine
    from llm_lab.train.__main__ import require_thermal_protection
    from llm_lab.train.authorization import require_corpus_authorization, require_published_code
    from llm_lab.train.batching import FragmentSet, Sampler
    from llm_lab.train.cache import verify_cache

    require(Path(engine.__file__).is_relative_to(checkout), "engine is not the training checkout")
    require(git(checkout, "rev-parse", "HEAD") == APPROVED_COMMIT, "checkout is not the approved commit")
    require(not git(checkout, "status", "--porcelain"), "checkout is not clean")
    require(
        git(checkout, "rev-parse", "HEAD:src") == git(checkout, "rev-parse", f"{ENGINE_COMMIT}:src"),
        "engine sources differ from the certified commit",
    )
    require(
        git(checkout, "diff", "--name-only", ENGINE_COMMIT, "HEAD")
        == "configs/train/corpus-authorizations.json",
        "unexpected changes over the certified commit",
    )
    if published:
        require_published_code()
    for path, digest in FILES.items():
        require(sha(path) == digest, f"identity differs: {path.name}")
    pins = (HERE / "pins.sha256").read_text().split("\n")
    for line in filter(None, pins):
        digest, name = line.split()
        require(sha(HERE / name) == digest, f"P3b file changed after P3a: {name}")
    config = pinned_config()
    require(config.limits.max_steps == MAX_STEPS and config.limits.max_input_tokens is None,
            "step limit differs")
    require((config.microbatch, config.accumulation, config.batching.pool_batches, config.seed)
            == (8, 2, 64, 20261204), "sampler parameters differ")
    manifest = verify_cache(CACHE)
    require_corpus_authorization(manifest, RECEIPT)
    require_thermal_protection(manifest, "gpu", config, "required")
    train = FragmentSet(CACHE, "train", 512)
    sampler = Sampler(train, config.microbatch, config.seed, config.batching.pool_batches)
    require(len(sampler.plan) == MAX_STEPS * config.accumulation, "epoch length differs")
    require(shutil.disk_usage(BASE).free > 100 * 1024**3, "less than 100 GiB free")
    own = {os.getpid(), os.getppid()}
    other = subprocess.run(["pgrep", "-f", r"llm_lab\.train|evaluate_validation"],
                           capture_output=True, text=True).stdout.split()
    require(not [p for p in other if int(p) not in own], f"another GPU job may be active: {other}")
    entries = json.loads(LEDGER.read_text())
    return {
        "head": APPROVED_COMMIT, "published_checked": published,
        "code": engine.code_identity(), "batches": len(sampler.plan),
        "gpu_budget": {**ledger.totals(entries), "remaining_s": ledger.remaining(entries)},
    }


def reference_passed():
    """Training cannot start unless the historical result was reproduced with this same code."""
    path = RESULTS / "reference.json"
    require(path.is_file(), "the historical reproduction has not been run")
    result = json.loads(path.read_text())
    require(result["role"] == "reference" and result["against_reference"]["pass"] is True,
            "the historical reproduction failed")
    require(result["evaluator_sha256"] == sha(HERE / "evaluate_validation.py"),
            "evaluator changed since the reproduction")
    require(result["checkpoint"]["step"] == 69097, "unexpected reference checkpoint")


def telemetry_ok(path):
    from llm_lab.train.telemetry import thermal_reason

    return thermal_reason(path)


def supervise(command, env, stage, seconds, telemetry, run=None, journal=LEDGER, poll=5.0):
    """Run one GPU process under a reservation. Heat or time ends it through the engine's own
    stop request (checkpoint at the next step), then SIGTERM. It is never relaunched."""
    index = ledger.reserve(journal, stage, seconds)
    started = time.monotonic()
    process = None
    asked = None
    reason = None
    try:
        process = subprocess.Popen(command, env=env, cwd=CHECKOUT if CHECKOUT.is_dir() else None)

        def forward(number, _frame):
            process.send_signal(number)

        previous = {n: signal.signal(n, forward) for n in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)}
        try:
            while process.poll() is None:
                try:
                    process.wait(timeout=poll)
                except subprocess.TimeoutExpired:
                    pass
                elapsed = time.monotonic() - started
                ledger.heartbeat(journal, index, elapsed)
                heat = telemetry_ok(telemetry) if run is not None else None
                late = elapsed >= seconds - 120
                if asked is None and process.poll() is None and (heat or late):
                    reason = heat or "reservation_end"
                    asked = elapsed
                    if run is not None and run.path.is_dir():
                        run.request("stop.request")
                    else:
                        process.terminate()
                elif asked is not None and process.poll() is None:
                    if elapsed - asked > 60 or elapsed >= seconds - 30:
                        process.terminate()
                    if elapsed >= seconds:
                        process.kill()
        finally:
            for number, handler in previous.items():
                signal.signal(number, handler)
    finally:
        if process is not None and process.poll() is None:
            process.kill()
            process.wait()
        ledger.close(journal, index, time.monotonic() - started)
    return {"returncode": process.returncode, "supervisor_reason": reason}


def evaluator(role, output, telemetry, seconds, extra=()):
    return [str(PYTHON), "-B", str(HERE / "evaluate_validation.py"), "--role", role,
            "--output", str(output), "--telemetry", str(telemetry),
            "--seconds", str(seconds - 150), *extra]


def trainer(action, telemetry, seconds):
    command = [str(PYTHON), "-B", "-m", "llm_lab.train", action, "--run-dir", str(RUN),
               "--telemetry", str(telemetry), "--max-seconds", str(seconds - RESUME_MARGIN_S),
               "--authorize-corpus-training", RECEIPT]
    if action == "start":
        command += ["--config", str(HERE / "training.json"), "--cache", str(CACHE),
                    "--device", "gpu"]
    return command


def authorized_session_seconds():
    """The engine limit recorded in run.json, checked against the training reservation."""
    starts = [e for e in json.loads(LEDGER.read_text())
              if e.get("phase") == ledger.PHASE and e.get("stage") == "P3b start"]
    require(len(starts) == 1 and "used" in starts[0], "no single closed training reservation")
    seconds = starts[0]["reserved"] - RESUME_MARGIN_S
    require(seconds == AUTHORIZED_SESSION_S, f"training reservation differs: {seconds} s")
    return seconds


def check_run_settings():
    """The authorized run: same config, cache, device and receipt. The only value that is not
    the one in training.json is the time limit that the launcher passed under its reservation."""
    settings = json.loads((RUN / "run.json").read_text())
    expected = pinned_config().to_dict()
    expected["limits"]["max_seconds"] = authorized_session_seconds()
    require(settings["config"] == expected, "run configuration differs")
    require(settings["cache"] == str(CACHE.resolve()), "run cache differs")
    require(settings["device"] == "gpu", "run device differs")
    require(settings["corpus_authorization"] == RECEIPT, "run receipt differs")


def newest():
    from llm_lab.train import checkpoint

    path, manifest, rejected = checkpoint.latest(RUN / "checkpoints")
    return path, manifest, rejected


def training_reservation():
    entries = json.loads(LEDGER.read_text())
    seconds = int(min(14400, ledger.remaining(entries) - FINAL_RESERVE_S))
    require(seconds > RESUME_MARGIN_S + 300, f"not enough GPU budget to train: {seconds} s")
    return seconds


def final_check():
    """Exact end state of the authorized run. CPU only."""
    from llm_lab.train import checkpoint

    check_run_settings()
    path, manifest, rejected = newest()
    state = checkpoint.load(path, manifest["fingerprint"])
    counters = manifest["counters"]
    expected = {"step": MAX_STEPS, "microbatches": 126160, "input_tokens": 399395745,
                "targets": 398386465}
    observed = {k: counters[k] for k in expected}
    require(observed == expected, f"final counters differ: {observed}")
    require((state["sampler"]["epoch"], state["sampler"]["cursor"]) == (0, 126160),
            "sampler did not end exactly at the end of epoch 0")
    return {"checkpoint": str(path), "counters": counters, "rejected_newer": len(rejected),
            "state_sha256": manifest["state_sha256"], "complete": True}


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("preflight", "status", "reproduce", "train", "resume",
                                        "final-check", "evaluate-final", "reconcile"))
    cli.add_argument("--telemetry", type=Path)
    cli.add_argument("--owner-authorized-p3b", action="store_true")
    cli.add_argument("--prepublication", action="store_true",
                     help="preflight only: use the candidate checkout and skip the remote check")
    cli.add_argument("--partial", action="store_true")
    cli.add_argument("--entry", type=int)
    cli.add_argument("--used", type=float)
    cli.add_argument("--evidence")
    args = cli.parse_args(argv)
    require(not args.prepublication or args.action == "preflight", "--prepublication is preflight only")
    checkout = BASE / "publish-checkout" if args.prepublication else CHECKOUT
    env = environment(checkout)
    if os.environ.get("PYTHONPATH") != env["PYTHONPATH"] or not os.environ.get("P3B_CHILD"):
        env["P3B_CHILD"] = "1"
        if args.action in ("preflight", "status", "final-check", "reconcile"):
            env.update(HIP_VISIBLE_DEVICES="", ROCR_VISIBLE_DEVICES="", CUDA_VISIBLE_DEVICES="")
        os.execve(PYTHON, [str(PYTHON), "-B", __file__, *(argv or sys.argv[1:])], env)

    if args.action == "preflight":
        print(json.dumps(preflight(checkout, published=not args.prepublication), indent=1))
        return 0
    if args.action == "status":
        entries = json.loads(LEDGER.read_text())
        out = {"gpu_budget": {**ledger.totals(entries), "remaining_s": ledger.remaining(entries)}}
        if (RUN / "run.json").exists():
            from llm_lab.train.control import RunDirectory

            out["run"] = RunDirectory(RUN).read_status()
        print(json.dumps(out, indent=1))
        return 0
    if args.action == "reconcile":
        require(args.entry is not None and args.used is not None and args.evidence,
                "reconcile needs --entry, --used and --evidence (owner approval)")
        ledger.reconcile(LEDGER, args.entry, args.used, args.evidence)
        return 0
    if args.action == "final-check":
        print(json.dumps(final_check(), indent=1))
        return 0

    require(args.owner_authorized_p3b, "GPU actions need the owner's P3b authorization")
    require(args.telemetry is not None, "--telemetry is required")
    print(json.dumps(preflight(), indent=1), flush=True)
    reason = telemetry_ok(args.telemetry)
    require(reason is None, f"telemetry is not usable: {reason}")
    RESULTS.mkdir(exist_ok=True)
    from llm_lab.train.control import RunDirectory

    if args.action == "reproduce":
        output = RESULTS / "reference.json"
        require(not output.exists(), "a reproduction result already exists; no automatic retry")
        outcome = supervise(
            evaluator("reference", output, args.telemetry, REFERENCE_RESERVE_S), env,
            "P3b historical reproduction", REFERENCE_RESERVE_S, args.telemetry)
        print(json.dumps(outcome))
        reference_passed()
        return outcome["returncode"]

    reference_passed()
    if args.action == "evaluate-final":
        path, manifest, _ = newest()
        require(not RunDirectory(RUN).active(), "the trainer is still active")
        if not args.partial:
            final_check()
        output = RESULTS / f"control-step-{manifest['step']:09d}.json"
        require(not output.exists(), "result already exists")
        extra = ["--checkpoint", str(path)] + (["--partial"] if args.partial else [])
        outcome = supervise(
            evaluator("control", output, args.telemetry, FINAL_RESERVE_S, extra), env,
            "P3b final evaluation", FINAL_RESERVE_S, args.telemetry)
        print(json.dumps(outcome))
        return outcome["returncode"]

    run = RunDirectory(RUN)
    require(not run.active(), "the run already has an active process")
    if args.action == "train":
        require(not (RUN / "run.json").exists(), "the run already exists; use resume")
        action = "start"
    else:
        check_run_settings()
        _, manifest, _ = newest()
        require(manifest["step"] < MAX_STEPS, "the authorized steps are complete")
        action = "resume"
    seconds = training_reservation()
    RUN.parent.mkdir(exist_ok=True)
    outcome = supervise(trainer(action, args.telemetry, seconds), env, f"P3b {action}",
                        seconds, args.telemetry, run=run)
    print(json.dumps({**outcome, "run": run.read_status()}, indent=1))
    return outcome["returncode"]


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (Refused, ledger.BudgetError) as error:
        print(f"p3b: refused: {error}", file=sys.stderr)
        sys.exit(1)
