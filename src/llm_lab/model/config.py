"""Validated decoder configuration and parameter accounting."""

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class DecoderConfig:
    vocab_size: int
    pad_id: int
    bos_id: int
    eos_id: int
    reserved_id: int
    d_model: int
    layers: int
    heads: int
    d_ff: int
    max_context: int
    dropout: float
    rope_theta: float
    rms_epsilon: float
    init_std: float
    seed: int
    tokenizer_sha256: str

    def __post_init__(self):
        for name in ("vocab_size", "d_model", "layers", "heads", "d_ff", "max_context"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        controls = (self.pad_id, self.bos_id, self.eos_id, self.reserved_id)
        if any(
            type(idx) is not int or idx < 0 or idx >= self.vocab_size for idx in controls
        ) or len(set(controls)) != 4:
            raise ValueError("Control token IDs must be distinct and inside the vocabulary")
        if self.d_model % self.heads or self.head_dim % 2:
            raise ValueError("d_model must yield an even head dimension")
        for name in ("rope_theta", "rms_epsilon", "init_std", "dropout"):
            value = getattr(self, name)
            if type(value) not in (float, int) or not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
        if not 0 <= self.dropout < 1 or min(self.rope_theta, self.rms_epsilon, self.init_std) <= 0:
            raise ValueError("Invalid dropout, RoPE, RMSNorm or initialization value")
        if type(self.seed) is not int or not 0 <= self.seed < 2**63:
            raise ValueError("seed must be an integer in [0, 2**63)")
        if not re.fullmatch(r"[0-9a-f]{64}", self.tokenizer_sha256):
            raise ValueError("tokenizer_sha256 must be a lowercase SHA-256")

    @property
    def head_dim(self):
        return self.d_model // self.heads

    @property
    def parameter_count(self):
        d = self.d_model
        return self.vocab_size * d + self.layers * (4 * d**2 + 3 * d * self.d_ff + 2 * d) + d

    @classmethod
    def from_json(cls, path: Path):
        return cls(**json.loads(path.read_text(encoding="utf-8")))
