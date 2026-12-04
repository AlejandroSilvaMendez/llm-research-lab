"""Compare two constant GEN-01 learning rates and continue only on matched evidence."""

import math
import os
import re
import statistics
import sys
import time
from pathlib import Path

import gen01_night as night
import gen01_stage2 as stage2
import numpy as np
import torch
from filelock import FileLock
from gen01_assess import PROMPTS, Generator, Sampling, load_model

from llm_lab.train import checkpoint
from llm_lab.train.batching import FragmentSet, Sampler, epoch_plan, evaluation_plan
from llm_lab.train.config import TrainConfig
from llm_lab.train.control import RunDirectory, utc_now, write_json_atomic
from llm_lab.train.engine import Trainer, evaluate, select_device

ROOT, BASE, STAGE = stage2.ROOT, stage2.BASE, stage2.OUT
OUT = BASE.parent / "GEN01-RECOVERY"
LEDGER = OUT / "budget.json"
START = stage2.START
TRIAL_END = START + 2382
RATES = {"lr-2e-5": 0.00002, "lr-6e-5": 0.00006}
OLD = night.load(BASE / "run/run.json")
CFG = TrainConfig.from_dict(OLD["config"])
CACHE = Path(OLD["cache"])
SOURCE = BASE / "run/checkpoints/step-000015899"
STOPPED = STAGE / "run/checkpoints/step-000018281"
MIN_SPEED = 0.7 * night.load(BASE / "gpu-tested.json")["input_tokens_s"]


def charge(path):
    return sum(r.get("seconds", r["reserve"]) for r in night.load(path))


def tick(report, state, **updates):
    report.update(state=state, updated_utc=utc_now(), **updates)
    write_json_atomic(OUT / "summary.json", report)


def preserve():
    folder = OUT / "prior"
    folder.mkdir()
    for label, source in (("start", SOURCE), ("stopped", STOPPED)):
        checkpoint.verify(source)
        target = folder / label
        target.mkdir()
        for name in ("manifest.json", "COMPLETE", "state.pt"):
            os.link(source / name, target / name)
        checkpoint.verify(target)
    for prefix, directory in (("first", BASE), ("second", STAGE)):
        for name in ("report.json", "budget.json"):
            (folder / f"{prefix}-{name}").write_bytes((directory / name).read_bytes())


def assess(path, label, csv, *, generate=False):
    manifest = checkpoint.verify(path)
    pin = dict(
        checkpoint=path,
        step=manifest["step"],
        state_sha256=manifest["state_sha256"],
        model_config=BASE / "model.json",
        tokenizer=BASE / "tokenizer",
        parameters=20_453_760,
        tokenizer_sha256=manifest["fingerprint"]["model"]["tokenizer_sha256"],
    )
    entries = night.load(LEDGER)
    entry = {"utc": utc_now(), "run": "eval-" + label, "reserve": 120}
    if charge(LEDGER) + 120 > night.BUDGET:
        raise RuntimeError("evaluation_budget")
    entries.append(entry)
    write_json_atomic(LEDGER, entries)
    started = time.monotonic()

    def guard():
        if time.monotonic() - started > 110:
            return "evaluation_budget"
        return night.thermal_reason(csv)

    with FileLock(ROOT / "artifacts/diagnostic.lock", timeout=0):
        if reason := guard():
            raise RuntimeError(reason)
        device = select_device("gpu", CFG.safety.vram_limit_gib)
        loaded = load_model(pin, device=device)
        validation = FragmentSet(CACHE, "validation", loaded.config.max_context)
        result = {"step": manifest["step"]}
        for name, limit in (("fixed", CFG.intervals.eval_batches), ("full", None)):
            plan = evaluation_plan(validation, CFG.microbatch, CFG.seed, limit)
            result[name] = evaluate(
                loaded.model,
                validation,
                plan,
                device,
                CFG.precision,
                CFG.batching.pad_multiple,
                guard,
            )
        loaded.model.to("cpu")
        torch.cuda.synchronize()
    entry["seconds"] = time.monotonic() - started
    write_json_atomic(LEDGER, entries)
    write_json_atomic(OUT / f"{label}-validation.json", result)
    if generate:
        torch.set_num_threads(3)
        generator = Generator(loaded)
        samples = {}
        for lang, prompts in PROMPTS.items():
            samples[lang] = []
            for i, prompt in enumerate(prompts):
                sampling = Sampling(max_new_tokens=64, seed=20261204 + i)
                sample = next(e for e in generator.stream(prompt, sampling) if e["type"] == "end")
                words = re.findall(r"\w+", sample["completion"].lower())
                grams = list(zip(words, words[1:], words[2:], strict=False))
                repeat = (1 - len(set(grams)) / len(grams)) if grams else 0.0
                samples[lang].append(
                    {
                        "prompt": prompt,
                        "text": sample["completion"],
                        "word_trigram_repetition": repeat,
                        "seed": sampling.seed,
                    }
                )
        write_json_atomic(OUT / f"{label}-samples.json", samples)
        result["mean_word_trigram_repetition"] = {
            lang: statistics.fmean(r["word_trigram_repetition"] for r in rows)
            for lang, rows in samples.items()
        }
    return result


def diagnosis():
    source = torch.load(SOURCE / "state.pt", map_location="cpu", weights_only=True)
    stopped = torch.load(STOPPED / "state.pt", map_location="cpu", weights_only=True)
    fragments = FragmentSet(CACHE, "train", 512)
    kwargs = (CFG.microbatch, CFG.seed)
    summaries = {}
    windows = (
        ("epoch1_tail", 0, slice(-4764, None)),
        ("epoch2_start", 1, slice(0, 4764)),
    )
    for name, epoch, window in windows:
        plan = epoch_plan(fragments.lengths, *kwargs, epoch, CFG.batching.pool_batches)[window]
        batches = [fragments.lengths[indices] for indices in plan]
        tokens = sum(int(x.sum()) for x in batches)
        padded = sum(len(x) * min(512, math.ceil(int(x.max()) / 64) * 64) for x in batches)
        summaries[name] = {
            "microbatches": len(batches),
            "input_tokens": tokens,
            "padding_fraction": 1 - tokens / padded,
            "fragment_length_quantiles": np.quantile(
                np.concatenate(batches), [0.1, 0.5, 0.9]
            ).tolist(),
        }
    for state in (source, stopped):
        Sampler(fragments, *kwargs, CFG.batching.pool_batches, state["sampler"])
        for item in state["optimizer"]["state"].values():
            if not all(
                torch.isfinite(x).all() for x in item.values() if isinstance(x, torch.Tensor)
            ):
                raise ValueError("Nonfinite optimizer state")
    initial, final = source["optimizer"], stopped["optimizer"]
    old_settings = initial["param_groups"]
    new_settings = final["param_groups"]
    assert [
        {k: v for k, v in g.items() if k not in {"lr", "initial_lr"}} for g in old_settings
    ] == [{k: v for k, v in g.items() if k not in {"lr", "initial_lr"}} for g in new_settings]
    old_steps = sorted({int(x["step"]) for x in initial["state"].values()})
    new_steps = sorted({int(x["step"]) for x in final["state"].values()})
    if new_steps != [step + 2382 for step in old_steps]:
        raise ValueError("AdamW counters do not match the 2382 updates")
    return {
        "lr_last_first_epoch": old_settings[0]["lr"],
        "lr_last_stopped": new_settings[0]["lr"],
        "adamw_step_first": old_steps,
        "adamw_step_stopped": new_steps,
        "adamw_settings_hold": True,
        "sampler_start": source["sampler"],
        "sampler_stopped": stopped["sampler"],
        "batch_windows": summaries,
    }


def initialize(folder, source, rate, end, baseline, csv, from_original):
    run = RunDirectory(folder / "run")
    folder.mkdir()
    plan = night.load(BASE / "plan.json")
    config = CFG.to_dict()
    config["name"] = "gen01-recovery"
    config["optimizer"]["lr"] = rate
    config["schedule"].update(
        stage_start=START, start_lr=rate, warmup_steps=0, total_steps=end - START, min_lr=rate
    )
    config["limits"].update(max_steps=end, max_seconds=720)
    config["intervals"]["keep_last"] = 13 if from_original else 5
    cfg = TrainConfig.from_dict(config)
    assert all(cfg.schedule.lr(step, rate) == rate for step in (START, TRIAL_END, end))
    with FileLock(ROOT / "artifacts/diagnostic.lock", timeout=0):
        if reason := night.thermal_reason(csv):
            raise RuntimeError(reason)
        trainer = Trainer(run, cfg, CACHE, "gpu", telemetry=csv)
        target = trainer.fingerprint()
        expected = {**target, "training": CFG.resume_critical(), "code": stage2.source_identity()}
        if not from_original:
            prior_config = TrainConfig.from_dict(
                night.load(source.parents[1] / "run.json")["config"]
            )
            expected = {**target, "training": prior_config.resume_critical()}
        state = checkpoint.load(source, expected)
        state["config"] = cfg.to_dict()
        state["schedule"]["next_lr"] = rate
        run.path.mkdir()
        checkpoint.save(
            run.checkpoints,
            state["counters"]["step"],
            state,
            target,
            keep_last=5,
            provenance={"source_sha256": checkpoint.verify(source)["state_sha256"]},
        )
        write_json_atomic(run.run_file, {**OLD, "config": config})
    write_json_atomic(
        folder / "plan.json",
        {
            **plan,
            "planned_steps": end,
            "start_step": START,
            "checkpoint_seed_step": state["counters"]["step"],
            "unigram_gate_step": -1,
            "schedule": config["schedule"],
        },
    )
    write_json_atomic(folder / "baseline.json", {"validation": baseline})
    write_json_atomic(folder / "budget-limits.json", {"cap_from_trial_start_s": night.BUDGET})
    stage2.OUT = folder
    stage2.retain(
        run.checkpoints / checkpoint.name_for(state["counters"]["step"]),
        {**baseline["fixed"], "step": state["counters"]["step"]},
    )
    return run


def drive(folder, run, csv, seconds, baseline):
    night.OUT, night.LEASE = folder, folder / "lease.json"
    review = stage2.Review(run, baseline["fixed"])
    result = "supervisor_error"
    try:
        result = night.segment(
            run,
            folder / "training.json",
            CACHE,
            csv,
            seconds,
            resume=True,
            production=True,
            min_speed=MIN_SPEED,
            review=review,
        )
        return result
    finally:
        night.publish(run, "finished", result)


def same_protocol(result, baseline):
    return all(
        result[key]["targets"] == baseline[key]["targets"]
        and result[key]["batches"] == baseline[key]["batches"]
        for key in ("fixed", "full")
    )


def main(csv):
    os.umask(0o077)
    if RunDirectory(STAGE / "run").active():
        raise RuntimeError("Previous training still active")
    with FileLock(str(OUT / "supervisor.lock"), timeout=0):
        if LEDGER.exists():
            raise RuntimeError("Recovery already initialized")
        previous = (
            charge(BASE / "budget.json")
            + charge(STAGE / "budget.json")
            + night.load(STAGE / "evaluation-budget.json")["seconds"]
        )
        night.LEDGER = LEDGER
        # Checks and trials have their own allowance. Continuation receives up to 3 h
        # in addition to them, all debited from the same ledger and global cap.
        night.BUDGET = min(2200, stage2.GLOBAL - previous)
        write_json_atomic(LEDGER, [])
        report = {}
        tick(
            report,
            "assessing",
            global_prior_seconds=previous,
            criterion="Both late measurements beat baseline by >=0.005 nats on both sets; "
            "last measurement does not regress >0.005 nats on either set.",
        )
        try:
            preserve()
            diagnostic = diagnosis()
            baseline = assess(SOURCE, "start", csv, generate=True)
            stopped = assess(STOPPED, "stopped", csv, generate=True)
            if not same_protocol(stopped, baseline):
                raise RuntimeError("validation_protocol_mismatch")
            trials = {}
            tick(
                report,
                "trials",
                diagnosis=diagnostic,
                starting=baseline,
                stopped=stopped,
                trials=trials,
            )
            for label, rate in RATES.items():
                folder = OUT / label
                run = initialize(folder, SOURCE, rate, TRIAL_END, baseline, csv, True)
                tick(report, "trial_running", active_trial=label)
                verdict = drive(folder, run, csv, 660, baseline)
                if verdict not in {"max_steps", "sustained_validation_deterioration"}:
                    raise RuntimeError(f"{label}: {verdict}")
                middle = assess(
                    run.checkpoints / checkpoint.name_for(START + 1588), label + "-mid", csv
                )
                endpoint = assess(
                    run.checkpoints / checkpoint.name_for(TRIAL_END),
                    label + "-final",
                    csv,
                    generate=True,
                )
                if not all(same_protocol(x, baseline) for x in (middle, endpoint)):
                    raise RuntimeError("validation_protocol_mismatch")
                wins = all(
                    all(x[k]["loss"] <= baseline[k]["loss"] - 0.005 for x in (middle, endpoint))
                    and endpoint[k]["loss"] <= middle[k]["loss"] + 0.005
                    for k in ("fixed", "full")
                )
                trials[label] = {"lr": rate, "mid": middle, "final": endpoint, "qualified": wins}
                tick(report, "trial_evaluated", active_trial=None)
            winners = [label for label, data in trials.items() if data["qualified"]]
            if not winners:
                tick(report, "finished", reason="neither_rate_improved_both_validation_sets")
                return
            label = min(
                winners,
                key=lambda key: (
                    trials[key]["final"]["full"]["loss"],
                    trials[key]["final"]["fixed"]["loss"],
                ),
            )
            spent = charge(LEDGER)
            night.BUDGET = min(spent + 10800, stage2.GLOBAL - previous)
            folder = OUT / "continuation"
            endpoint = trials[label]["final"]
            run = initialize(
                folder,
                OUT / label / "run/checkpoints" / checkpoint.name_for(TRIAL_END),
                RATES[label],
                stage2.END,
                endpoint,
                csv,
                False,
            )
            tick(report, "continuation_running", selected=label, max_additional_gpu_seconds=10800)
            verdict = drive(folder, run, csv, 10800, endpoint)
            tick(report, "finished", reason=verdict)
        except BaseException as error:
            tick(report, "stopped", reason=str(error))
            raise
        finally:
            Path(csv).with_name("stop").touch()


if __name__ == "__main__":
    main(sys.argv[1])
