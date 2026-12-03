"""Analytical estimates for the GEN-01 design (FASE 09). Arithmetic only: nothing is trained,
benchmarked or downloaded. Every assumption is a named constant; results are estimates.
"""

import argparse
import json
from pathlib import Path

# name: (vocab, d_model, layers, heads, d_ff)
MODELS = {
    "GEN-00": (8192, 256, 6, 4, 704),
    "A-wide": (16384, 640, 8, 10, 1664),
    "B-balanced": (16384, 512, 12, 8, 1408),
    "C-deep": (16384, 448, 16, 7, 1216),
}
# Measured on this machine in FASE 06: GEN-00 at 70,347 input tokens/s, context 512.
GEN00_TOKENS_S = 70_347
# Assumed range of effective training FLOP/s for a larger model, as multiples of GEN-00's.
EFFICIENCY = (0.8, 2.5)
BACKWARD_FACTOR = 3  # training FLOPs relative to a forward pass
# Allocator and unaccounted-buffer factor around the counted tensors. For GEN-00 the counted
# tensors are about 1.1 GiB against 2.97 GiB reserved, the upper end of this range.
VRAM_FACTOR = (1.5, 2.8)
BYTES_PER_TOKEN = {8192: 3.45, 16384: 3.87}  # measured on DATASET-0001 validation, FASE 03
CORPUS_TOKENS = (100e6, 250e6, 500e6)
EPOCHS = {100e6: 4.0, 250e6: 3.0, 500e6: 2.0}
SYSTEM_WATTS = (250, 350)  # assumed whole-system draw under load; not measured


def parameters(vocab, d, layers, heads, ff):
    return vocab * d + layers * (4 * d * d + 3 * d * ff + 2 * d) + d


def forward_flops(vocab, d, layers, heads, ff, context):
    """Per token: two FLOPs per multiply-add of each matrix, plus causal attention."""
    matrices = layers * (4 * d * d + 3 * d * ff) + vocab * d
    attention = layers * 2 * context * d
    return 2 * matrices + attention


def vram_gib(vocab, d, layers, heads, ff, context, microbatch):
    positions = microbatch * context
    state = parameters(vocab, d, layers, heads, ff) * (4 + 4 + 8)  # weights, grads, AdamW
    logits = positions * vocab * 4 * 2  # FP32 logits and their gradient
    attention = layers * microbatch * heads * context * context * 2  # BF16 matrices (MATH)
    hidden = layers * positions * (12 * d) * 2
    counted = (state + logits + attention + hidden) / 2**30
    return {
        "counted": round(counted, 2),
        "estimated_reserved": [round(counted * f, 1) for f in VRAM_FACTOR],
    }


def estimates():
    base = BACKWARD_FACTOR * forward_flops(*MODELS["GEN-00"], 512)
    effective = base * GEN00_TOKENS_S
    result = {
        "kind": "analytical estimates, not measurements",
        "gen00_effective_training_flops_per_s": effective,
        "assumed_efficiency_multipliers": EFFICIENCY,
        "models": {},
        "corpus": {},
    }
    for name, shape in MODELS.items():
        entry = {
            "vocab": shape[0], "d_model": shape[1], "layers": shape[2], "heads": shape[3],
            "d_ff": shape[4], "head_dim": shape[1] // shape[3],
            "parameters": parameters(*shape),
            "embedding_parameters": shape[0] * shape[1],
        }  # fmt: skip
        for context, microbatch in ((512, 16), (1024, 8)):
            forward = forward_flops(*shape, context)
            speed = [effective * f / (BACKWARD_FACTOR * forward) for f in EFFICIENCY]
            entry[f"context_{context}"] = {
                "forward_mflop_per_token": round(forward / 1e6, 1),
                "training_mflop_per_token": round(BACKWARD_FACTOR * forward / 1e6, 1),
                "input_tokens_per_s_range": [round(speed[0]), round(speed[1])],
                "microbatch": microbatch,
                "vram_gib": vram_gib(*shape, context, microbatch),
            }
        entry["checkpoint_mb"] = round(parameters(*shape) * 12 / 1e6)
        result["models"][name] = entry
    chosen = result["models"]["B-balanced"]
    low, high = chosen["context_512"]["input_tokens_per_s_range"]
    for unique in CORPUS_TOKENS:
        trained = unique * EPOCHS[unique]
        hours = [trained / high / 3600, trained / low / 3600]
        result["corpus"][f"{int(unique / 1e6)}M"] = {
            "unique_content_tokens": int(unique),
            "utf8_text_gb_at_16384": round(unique * BYTES_PER_TOKEN[16384] / 1e9, 2),
            "token_cache_gb": round(unique * 2 / 1e9, 2),
            "epochs": EPOCHS[unique],
            "training_tokens": int(trained),
            "tokens_per_parameter": round(trained / chosen["parameters"], 1),
            "training_hours_range": [round(h, 1) for h in hours],
            "energy_kwh_range": [
                round(hours[0] * SYSTEM_WATTS[0] / 1000, 1),
                round(hours[1] * SYSTEM_WATTS[1] / 1000, 1),
            ],
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    text = json.dumps(estimates(), indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
