"""Evaluate the final first-epoch checkpoint on VALIDATION and sample its text."""

import json
import sys
import time

import torch
from filelock import FileLock
from gen01_night import thermal_reason
from pretrain_supervisor import ROOT

from llm_lab.train.batching import FragmentSet, evaluation_plan
from llm_lab.train.config import TrainConfig
from llm_lab.train.control import write_json_atomic
from llm_lab.train.engine import evaluate, select_device

sys.path.append(str(ROOT / "artifacts/.venv-data/lib/python3.12/site-packages"))
from llm_lab.inference.generate import Generator, Sampling  # noqa: E402
from llm_lab.inference.loader import load_model  # noqa: E402

PROMPTS = {
    "es": [
        "El agua de los océanos",
        "Una manera de aprender matemáticas es",
        "En el centro de la ciudad",
        "La historia de esta biblioteca",
        "La energía solar se puede",
        "A la mañana siguiente, el viajero",
        "Las plantas necesitan",
        "En las escuelas rurales",
        "El resultado del experimento",
        "Para preparar el pan",
    ],
    "en": [
        "The water in the oceans",
        "One way to learn mathematics is",
        "In the center of the city",
        "The history of this library",
        "Solar energy can be used",
        "The next morning, the traveler",
        "Plants need",
        "In rural schools",
        "The result of the experiment",
        "To make bread",
    ],
}


def main(csv):
    started = time.time()
    base = ROOT / "artifacts/train/GEN01-NIGHT"
    out = base.parent / "GEN01-STAGE2"
    run = json.loads((base / "run/run.json").read_text())
    config = TrainConfig.from_dict(run["config"])
    pin = {
        "checkpoint": base / "run/checkpoints/step-000015899",
        "step": 15899,
        "state_sha256": "32ebefc282509d7ae6e3265014abbd51b9e827b542fc502b3e62d9db93d0e388",
        "model_config": base / "model.json",
        "tokenizer": base / "tokenizer",
        "parameters": 20_453_760,
        "tokenizer_sha256": "1f676a25f594728fcd2c13c8d764cdd9702f47274d96f1cd2d48f179605d7c42",
    }
    write_json_atomic(out / "evaluation-budget.json", {"reserved_seconds": 300})
    with FileLock(ROOT / "artifacts/diagnostic.lock", timeout=0):
        if reason := thermal_reason(csv):
            raise RuntimeError(reason)
        device = select_device("gpu", config.safety.vram_limit_gib)
        loaded = load_model(pin, device=device)
        val = FragmentSet(run["cache"], "validation", loaded.config.max_context)

        def guard():
            if time.time() - started > 290:
                return "evaluation_budget"
            return thermal_reason(csv)

        scores = {}
        for name, limit in (("fixed", config.intervals.eval_batches), ("full", None)):
            plan = evaluation_plan(val, config.microbatch, config.seed, limit)
            scores[name] = evaluate(
                loaded.model,
                val,
                plan,
                device,
                config.precision,
                config.batching.pad_multiple,
                guard=guard,
            )
        loaded.model.to("cpu")
        torch.cuda.synchronize()
    write_json_atomic(out / "evaluation-budget.json", {"seconds": time.time() - started})
    write_json_atomic(out / "baseline.json", {"checkpoint": loaded.info, "validation": scores})
    torch.set_num_threads(3)
    gen = Generator(loaded)
    samples = {}
    for lang, prompts in PROMPTS.items():
        samples[lang] = []
        for i, prompt in enumerate(prompts):
            sampling = Sampling(max_new_tokens=64, seed=20261204 + i)
            end = next(event for event in gen.stream(prompt, sampling) if event["type"] == "end")
            samples[lang].append({"prompt": prompt, "sampling": sampling.to_dict(), **end})
        write_json_atomic(out / "samples.json", samples)
    print(scores, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
