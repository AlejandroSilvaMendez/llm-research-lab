"""Reproduce the FASE 05.5 audit findings against the current checkout. CPU and fixtures only.

Each probe uses only interfaces that already existed in 3a42899, so the same script documents
the defect before the fix and its absence afterwards. Run the training probes with the PyTorch
interpreter and the corpus probes (--corpus) with the data interpreter. No corpus data, no GPU.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))


def sample(value, age=0.0):
    stamp = datetime.fromtimestamp(time.time() - age, UTC).strftime("%Y-%m-%dT%H:%M:%S.%f0Z")
    return f"{stamp},{value},0,0.0,100\n"


def probe(results, name, function):
    try:
        reproduced, detail = function()
    except Exception as error:  # noqa: BLE001 - a probe reports, it does not stop the audit
        reproduced, detail = None, f"probe error {type(error).__name__}: {error}"
    results[name] = {"reproduced": reproduced, "detail": detail}


# --- Training probes (PyTorch interpreter) -------------------------------------------------


def training_probes(results, scratch):
    import torch

    from llm_lab.model import DecoderConfig
    from llm_lab.train import checkpoint
    from llm_lab.train.cache import build_fixture
    from llm_lab.train.config import TrainConfig
    from llm_lab.train.control import RunDirectory, Thermal
    from llm_lab.train.engine import Trainer

    gen00 = DecoderConfig.from_json(ROOT / "configs/model/gen00.json")
    small = replace(gen00, vocab_size=97, d_model=32, layers=2, heads=4, d_ff=48, max_context=16)
    cache = scratch / "fixture"
    build_fixture(cache, seed=5, train=30, validation=8, vocab_size=97, mean=20)

    def config(**changes):
        data = json.loads((ROOT / "configs/train/smoke.json").read_text())
        data.update(
            precision="fp32", microbatch=3, accumulation=2,
            schedule={"warmup_steps": 3, "total_steps": 40, "min_lr": 1e-4},
            limits={"max_steps": 6, "max_input_tokens": None, "max_seconds": None},
            intervals={"log_every": 1, "eval_every": 4, "eval_batches": None,
                       "checkpoint_every": 2, "keep_last": 3},
            safety={"vram_limit_gib": 4, "min_free_disk_gib": 0, "max_gpu_c": 80,
                    "require_telemetry": False, "telemetry_stale_s": 30},
        )  # fmt: skip
        for key, value in changes.items():
            data[key] = {**data[key], **value} if isinstance(value, dict) else value
        return TrainConfig.from_dict(data)

    def trainer(name, cfg, telemetry=None):
        path = scratch / name
        path.mkdir(parents=True, exist_ok=True)
        return Trainer(
            RunDirectory(path), cfg, cache, "cpu", telemetry=telemetry, model_config=small
        )

    header = "utc,temperature_c,fan_rpm,power_percent,memory_mhz\n"

    def thermal_value(value):
        def run():
            path = scratch / f"gpu-{value}.csv"
            path.write_text(header + sample(value))
            result = Thermal(path, 80, True, 30).check()
            return result[0] is None, f"check() with {value} -> {result}"

        return run

    probe(results, "F01_thermal_nan_accepted_as_fresh", thermal_value("nan"))
    probe(results, "F02_thermal_zero_accepted_as_fresh", thermal_value("0.0"))

    def thermal_io():
        path = scratch / "gpu-io.csv"
        path.write_text(header + sample(50.0))
        original = Path.open

        def broken(self, *args, **kwargs):
            if self == path:
                raise OSError(5, "Input/output error")
            return original(self, *args, **kwargs)

        Path.open = broken
        try:
            result = Thermal(path, 80, True, 30).check()
        except OSError as error:
            return True, f"check() raised {error!r}; the run would fail without a checkpoint"
        finally:
            Path.open = original
        return False, f"check() -> {result}"

    probe(results, "F03_thermal_io_error_crashes_the_run", thermal_io)

    def poisoned_checkpoint():
        run = trainer("poison", config())
        original = run.step

        def step():
            metrics = original()
            if metrics["step"] == 2:
                with torch.no_grad():
                    next(run.model.parameters()).view(-1)[0] = float("nan")
            return metrics

        run.step = step
        try:
            run.fit(resume=False)
        except Exception as error:  # noqa: BLE001
            outcome = f"fit raised {type(error).__name__}: {error}"
        else:
            outcome = "fit returned normally"
        valid = []
        for path in checkpoint.listing(run.run.checkpoints):
            try:
                checkpoint.verify(path)
            except checkpoint.CheckpointError:
                continue
            state = torch.load(path / "state.pt", weights_only=True)
            finite = all(torch.isfinite(t).all() for t in state["model"].values())
            valid.append((path.name, finite))
        poisoned = [name for name, finite in valid if not finite]
        return bool(poisoned), f"{outcome}; verified checkpoints with NaN weights: {poisoned}"

    probe(results, "F04_non_finite_state_checkpointed_as_valid", poisoned_checkpoint)

    def evaluation_ignores_heat():
        path = scratch / "gpu-eval.csv"
        path.write_text(header + sample(50.0))
        run = trainer("eval-heat", config(limits={"max_steps": 4}), telemetry=path)
        original = run.run_evaluation

        def hot(*args):
            path.write_text(header + sample(95.0))
            return original(*args)

        run.run_evaluation = hot
        reason = run.fit(resume=False)
        lines = (run.run.events_file).read_text().splitlines()
        completed = [e for e in map(json.loads, lines) if e["event"] == "evaluation"]
        detail = f"reason={reason}; evaluations completed while hot: {len(completed)}"
        return bool(completed), detail

    probe(results, "F05_evaluation_does_not_check_thermal_limits", evaluation_ignores_heat)

    def standalone_eval_without_lock():
        from llm_lab.train.__main__ import main

        model = scratch / "model.json"
        model.write_text(json.dumps({name: getattr(small, name) for name in small.__slots__}))
        cfg = config(model_config=str(model), limits={"max_steps": 2})
        config_path = scratch / "train.json"
        config_path.write_text(json.dumps(cfg.to_dict()))
        directory = scratch / "standalone"
        main(["start", "--run-dir", str(directory), "--config", str(config_path),
              "--cache", str(cache), "--device", "cpu"])  # fmt: skip
        with RunDirectory(directory).lock():
            code = main(["evaluate", "--run-dir", str(directory), "--max-batches", "1"])
        return code == 0, f"evaluate while another process holds run.lock -> exit {code}"

    probe(results, "F06_standalone_evaluation_ignores_run_and_compute_locks",
          standalone_eval_without_lock)  # fmt: skip

    def code_not_fingerprinted():
        run = trainer("fingerprint", config())
        run._build()
        keys = sorted(run.fingerprint())
        return "code" not in keys, f"fingerprint keys: {keys}"

    probe(results, "F07_checkpoint_fingerprint_ignores_trajectory_code", code_not_fingerprinted)

    def min_lr_above_peak():
        try:
            cfg = config(schedule={"min_lr": 1.0})
        except ValueError as error:
            return False, f"rejected: {error}"
        values = [cfg.schedule.lr(step, cfg.optimizer.lr) for step in (0, 10, 39)]
        return True, f"accepted; lr rises after warmup: {values}"

    probe(results, "F08_min_lr_above_peak_accepted", min_lr_above_peak)

    def launch_race():
        model = scratch / "model-race.json"
        model.write_text(json.dumps({name: getattr(small, name) for name in small.__slots__}))
        cfg = config(
            model_config=str(model), limits={"max_steps": 10**7},
            schedule={"total_steps": 10**7},
            intervals={"log_every": 50, "eval_every": 0, "checkpoint_every": 10**6},
        )  # fmt: skip
        config_path = scratch / "train-race.json"
        config_path.write_text(json.dumps(cfg.to_dict()))
        directory = scratch / "race"
        environment = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
        base = [sys.executable, "-m", "llm_lab.train"]
        subprocess.run(
            [*base, "start", "--run-dir", directory, "--config", config_path, "--cache", cache,
             "--device", "cpu", "--max-steps", "1"],
            cwd=ROOT, env=environment, check=True, capture_output=True,
        )  # fmt: skip
        launchers = [
            subprocess.Popen(
                [*base, "resume", "--run-dir", directory, "--detach", "--max-steps", "10000000"],
                cwd=ROOT, env=environment, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                text=True,
            )  # fmt: skip
            for _ in range(3)
        ]
        outputs = [launcher.communicate(timeout=180) for launcher in launchers]
        run = RunDirectory(directory)
        alive_pid = run.read_status().get("pid")
        claimed = []
        for out, _ in outputs:
            try:
                payload = json.loads(out)
            except ValueError:
                continue
            if payload.get("launched"):
                claimed.append(payload["pid"])
        if run.active():
            os.kill(json.loads((directory / "process.json").read_text())["pid"], 9)
        wrong = [pid for pid in claimed if pid != alive_pid]
        detail = (
            f"exit codes {[launcher.returncode for launcher in launchers]}; "
            f"launchers claiming success with PIDs {claimed}; trainer PID {alive_pid}; "
            f"errors {[err.strip()[-120:] for _, err in outputs if err.strip()]}"
        )
        return len(claimed) > 1 or bool(wrong), detail

    probe(results, "F09_concurrent_launch_reports_wrong_process", launch_race)


# --- Corpus probes (data interpreter) ------------------------------------------------------


def miniature_corpus(root):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from llm_lab.data.acquisition import sha256
    from llm_lab.tokenizer.core import SCHEMA_VERSION, ByteLevelBPE

    texts = {
        "train": ["A small authored document about the laboratory.", "Un texto propio."] * 3,
        "validation": ["Another authored validation sentence."],
        "test": ["Held-out authored sentence that must never be read."],
    }
    dataset = root / "dataset"
    shards, order = [], hashlib.sha256()
    for split, items in texts.items():
        (dataset / split).mkdir(parents=True)
        rows = [
            {"document_id": f"{split}{i}", "content_sha256": hashlib.sha256(t.encode()).hexdigest(),
             "language": "en", "text": t}
            for i, t in enumerate(items)
        ]  # fmt: skip
        if split == "train":
            for row in rows:
                order.update(f"{row['document_id']}:{row['content_sha256']}\n".encode())
        path = dataset / split / "part-00000.parquet"
        pq.write_table(pa.Table.from_pylist(rows), path)
        shards.append({"split": split, "path": f"{split}/part-00000.parquet",
                       "bytes": path.stat().st_size, "sha256": sha256(path), "rows": len(rows)})
    manifest = {"dataset_id": "DATASET-AUDIT", "schema_version": 1, "logical_sha256": "a" * 64,
                "statistics_sha256": "b" * 64, "sources_sha256": "c" * 64,
                "config_sha256": "d" * 64, "shards": shards}  # fmt: skip
    (dataset / "manifest.json").write_text(json.dumps(manifest))
    artifact = root / "tokenizer"
    artifact.mkdir()
    tokenizer = ByteLevelBPE.fit(texts["train"], 300)
    tokenizer.save(artifact / "tokenizer.json")
    metadata = {"schema_version": SCHEMA_VERSION,
                "tokenizer_sha256": sha256(artifact / "tokenizer.json"),
                "signature": tokenizer.signatures, "vocab_size": tokenizer.vocab_size,
                "corpus_logical_sha256": "a" * 64, "train_order_sha256": order.hexdigest()}
    (artifact / "metadata.json").write_text(json.dumps(metadata))
    config = {"dataset_id": "DATASET-AUDIT", "dataset_path": str(dataset),
              "published_manifest": str(dataset / "manifest.json"),
              "corpus_logical_sha256": "a" * 64, "batch_size": 4}  # fmt: skip
    (root / "tokenizer-config.json").write_text(json.dumps(config))
    (root / "model.json").write_text(json.dumps({"tokenizer_sha256": metadata["tokenizer_sha256"]}))


def corpus_probes(results, scratch):
    from llm_lab.tokenizer import experiment
    from llm_lab.train import cache as cache_module

    def build(root, name):
        return cache_module.build_corpus(
            root / name, root / "tokenizer-config.json", root / "tokenizer", root / "model.json"
        )

    def guard_bypassed():
        root = scratch / "guard"
        miniature_corpus(root)
        original = experiment.ApprovedCorpus.rows
        read = []

        def leaking(self, split, columns):
            from llm_lab.data.storage import documents

            if split == "validation":
                read.extend(row["text"] for row in documents(self.dataset, "test", columns=columns))
            return original(self, split, columns)

        experiment.ApprovedCorpus.rows = leaking
        try:
            result = build(root, "cache")
        except PermissionError as error:
            return False, f"blocked: {error}"
        finally:
            experiment.ApprovedCorpus.rows = original
        return bool(read), (
            f"test rows read through PyArrow: {len(read)}; "
            f"reported held_out_files_opened={result['held_out_files_opened']}"
        )

    probe(results, "F10_test_guard_does_not_see_pyarrow_opens", guard_bypassed)

    def published_before_validation():
        root = scratch / "publish"
        miniature_corpus(root)
        original = experiment.ApprovedCorpus.row_count
        experiment.ApprovedCorpus.row_count = lambda self, split: original(self, split) + 1
        try:
            build(root, "cache")
        except ValueError as error:
            outcome = f"build raised: {error}"
        else:
            outcome = "build succeeded"
        finally:
            experiment.ApprovedCorpus.row_count = original
        exists = (root / "cache").exists()
        verified = False
        if exists:
            cache_module.verify_cache(root / "cache")
            verified = True
        return exists and verified, f"{outcome}; cache left published and verifiable: {verified}"

    probe(results, "F11_cache_published_before_validation", published_before_validation)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", action="store_true", help="run the data-interpreter probes")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True,
                           text=True).stdout.strip() != ""  # fmt: skip
    results = {}
    with tempfile.TemporaryDirectory(prefix="audit-055-") as scratch:
        (corpus_probes if args.corpus else training_probes)(results, Path(scratch))
    payload = {
        "schema_version": 1,
        "utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": git.stdout.strip(),
        "git_dirty": dirty,
        "interpreter": "data" if args.corpus else "pytorch",
        "backend": "cpu",
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
