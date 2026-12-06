"""Freeze the GEN-02 candidate recipe inside the isolated copy. Authorizes nothing."""
import json
from pathlib import Path

from llm_lab.model import Decoder, DecoderConfig
from llm_lab.train.config import TrainConfig

ROOT = Path(__file__).resolve().parent
CODE = ROOT / "code"
admission = json.loads((ROOT / "admission.json").read_text())
steps = admission["counters"]["updates"]
PLATEAU_END = 65_000

model = {"vocab_size": 16384, "max_context": 512, "d_model": 768, "layers": 14, "heads": 12, "d_ff": 2048,
         "dropout": 0, "init_std": 0.02, "rope_theta": 10000, "rms_epsilon": 1e-05, "seed": admission["sampler"]["seed"],
         "pad_id": 0, "bos_id": 1, "eos_id": 2, "reserved_id": 3,
         "tokenizer_sha256": admission["tokenizer_sha256"]}
(CODE / "configs/model/gen02.json").write_text(json.dumps(model, indent=2, sort_keys=True) + "\n")
config = {
    "schema_version": 1, "name": "gen02-500m-candidate", "model_config": "configs/model/gen02.json",
    "seed": admission["sampler"]["seed"], "precision": "bf16", "microbatch": 8, "accumulation": 2, "grad_clip": 1.0,
    "optimizer": {"lr": 3e-4, "betas": [0.9, 0.95], "eps": 1e-8, "weight_decay": 0.1},
    "schedule": {"kind": "wsd", "warmup_steps": 2000, "total_steps": steps, "decay_steps": steps - PLATEAU_END, "min_lr": 3e-5},
    "batching": {"pool_batches": admission["sampler"]["pool_batches"], "pad_multiple": 64},
    "limits": {"max_steps": steps, "max_input_tokens": None, "max_seconds": None},
    "intervals": {"log_every": 10, "eval_every": 2000, "eval_batches": 64, "checkpoint_every": 1000, "keep_last": 5},
    "safety": {"vram_limit_gib": 11, "min_free_disk_gib": 50, "max_gpu_c": 80, "require_telemetry": True, "telemetry_stale_s": 6},
}
parsed = TrainConfig.from_dict(config)
(CODE / "configs/train/gen02-500m.json").write_text(json.dumps(config, indent=2) + "\n")
network = Decoder(DecoderConfig.from_json(CODE / "configs/model/gen02.json"), device="meta")
parameters = sum(p.numel() for p in network.parameters())
rate = {step: parsed.schedule.lr(step, parsed.optimizer.lr) for step in (0, 1999, 2000, 40000, PLATEAU_END, 68763, steps - 1, steps)}
print(json.dumps({"parameters": parameters, "steps": steps, "plateau_end": PLATEAU_END,
                  "decay_steps": steps - PLATEAU_END, "lr": rate}, indent=1))
assert parameters == 111_695_616
