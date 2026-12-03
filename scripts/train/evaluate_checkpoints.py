"""Evaluate retained checkpoints of one run on validation under a common protocol. No updates.

`--baselines` writes unigram and add-one bigram cross-entropy fitted on train and scored on
exactly the targets of the full validation split and of the fixed subset used during training.
Otherwise checkpoints are evaluated and the best one by validation loss is recorded. Results
are written after every checkpoint; checkpoints already in the output are not repeated.
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from llm_lab.train.batching import FragmentSet, evaluation_plan  # noqa: E402
from llm_lab.train.config import TrainConfig  # noqa: E402
from llm_lab.train.control import RunDirectory, utc_now, write_json_atomic  # noqa: E402


def transitions(fragments, indices):
    """(previous ids, target ids) of the selected fragments."""
    left, right = [], []
    for index in indices:
        row = np.asarray(fragments.row(index), dtype=np.int64)
        left.append(row[:-1])
        right.append(row[1:])
    return np.concatenate(left), np.concatenate(right)


def count_baselines(train, validation, subsets, vocab):
    """Add-one unigram and bigram losses (nats per target) for each set of validation rows."""
    left, right = transitions(train, range(len(train)))
    unigram = np.bincount(right, minlength=vocab).astype(np.float64) + 1.0
    unigram /= unigram.sum()
    pairs = np.bincount(left * vocab + right, minlength=vocab * vocab)
    rows = pairs.reshape(vocab, vocab).sum(axis=1)
    result = {}
    for name, indices in subsets.items():
        previous, target = transitions(validation, indices)
        bigram = (pairs[previous * vocab + target] + 1.0) / (rows[previous] + vocab)
        result[name] = {
            "targets": len(target),
            "uniform": math.log(vocab),
            "unigram_add_one": float(-np.log(unigram[target]).mean()),
            "bigram_add_one": float(-np.log(bigram).mean()),
        }
    return result


def baselines(args, config, cache):
    from llm_lab.model import DecoderConfig

    model = DecoderConfig.from_json(ROOT / config.model_config)
    train = FragmentSet(cache, "train", model.max_context)
    validation = FragmentSet(cache, "validation", model.max_context)
    plans = {
        "full": evaluation_plan(validation, config.microbatch, config.seed, None),
        "fixed_subset": evaluation_plan(
            validation, config.microbatch, config.seed, config.intervals.eval_batches
        ),
    }
    subsets = {name: np.concatenate(plan) for name, plan in plans.items()}
    return count_baselines(train, validation, subsets, model.vocab_size)


def best_of(results):
    return min(results, key=lambda r: (r["loss"], r["step"]))


def evaluate_checkpoints(args, run, settings, config):
    from filelock import FileLock

    from llm_lab.train import checkpoint
    from llm_lab.train.engine import Trainer, evaluate

    output = {"protocol": None, "results": []}
    if args.output.exists():
        output = json.loads(args.output.read_text(encoding="utf-8"))
    protocol = "full" if args.max_batches is None else f"first_{args.max_batches}_batches"
    if output["protocol"] not in (None, protocol):
        raise ValueError("The output file holds another evaluation protocol")
    output["protocol"] = protocol
    done = {r["checkpoint"] for r in output["results"]}
    paths = [p for p in checkpoint.listing(run.checkpoints) if not args.only or p.name in args.only]
    if args.only and {p.name for p in paths} != set(args.only):
        raise ValueError("A requested checkpoint does not exist")
    with run.lock(), FileLock(ROOT / "artifacts" / "diagnostic.lock", timeout=0):
        started = time.perf_counter()
        trainer = Trainer(
            run, config, settings["cache"], settings["device"], telemetry=args.telemetry
        )
        trainer._build()
        plan = evaluation_plan(
            trainer.validation_set, config.microbatch, config.seed, args.max_batches
        )
        expected = trainer.fingerprint()
        for path in paths:
            if path.name in done:
                continue
            if time.perf_counter() - started > args.max_seconds:
                output["incomplete"] = "time_budget"
                break
            blocked = trainer.thermal.check()[0]
            if blocked:
                raise RuntimeError(f"Evaluation refused: {blocked}")
            manifest = checkpoint.verify(path)
            state = checkpoint.load(path, expected)
            trainer.model.load_state_dict(state["model"])
            result = evaluate(
                trainer.model,
                trainer.validation_set,
                plan,
                trainer.device,
                config.precision,
                config.batching.pad_multiple,
                guard=lambda: trainer.thermal.check()[0],
            )
            counters = manifest["counters"]
            output["results"].append(
                {
                    "checkpoint": path.name,
                    "state_sha256": manifest["state_sha256"],
                    "utc": utc_now(),
                    **{k: counters[k] for k in ("step", "input_tokens", "targets")},
                    "train_seconds": counters["train_seconds"],
                    "loss": result["loss"],
                    "perplexity": result["perplexity"],
                    "validation_targets": result["targets"],
                    "seconds": result["seconds"],
                    "gpu_c": trainer.thermal.check()[1],
                }
            )
            output["best"] = best_of(output["results"])["checkpoint"]
            write_json_atomic(args.output, output)
            print(json.dumps(output["results"][-1]), flush=True)
        output["session_seconds"] = round(time.perf_counter() - started, 1)
    write_json_atomic(args.output, output)
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baselines", action="store_true")
    parser.add_argument("--telemetry")
    parser.add_argument("--only", nargs="+", help="checkpoint names; default: all retained")
    parser.add_argument("--max-batches", type=int)
    parser.add_argument("--max-seconds", type=float, default=900)
    args = parser.parse_args(argv)
    run = RunDirectory(args.run_dir)
    settings = json.loads(run.run_file.read_text(encoding="utf-8"))
    config = TrainConfig.from_dict(settings["config"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.baselines:
        payload = baselines(args, config, settings["cache"])
        write_json_atomic(args.output, payload)
        print(json.dumps(payload, indent=2))
        return 0
    if settings["device"] == "gpu" and not args.telemetry:
        raise SystemExit("GPU evaluation requires --telemetry")
    summary = evaluate_checkpoints(args, run, settings, config)
    print(json.dumps({k: v for k, v in summary.items() if k != "results"}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
