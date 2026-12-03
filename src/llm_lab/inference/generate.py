"""Token sampling and streaming generation.

Context policy: the model sees at most `max_context` (512) tokens. The history starts with BOS
followed by the prompt. When it grows past the context, the window slides and keeps only the
newest tokens; BOS then drops out, as in the continuation fragments seen during training. No
control token is ever inserted in the middle. There is no KV cache: every new token runs a
forward pass over the whole window.
"""

import math
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass

import torch

from llm_lab.tokenizer.core import SPECIAL_IDS

from .utf8 import REPLACEMENT, Utf8Stream, token_bytes

BANNED = (SPECIAL_IDS["pad"], SPECIAL_IDS["bos"], SPECIAL_IDS["reserved_0"])
MAX_NEW_TOKENS = 1024
MAX_PROMPT_CHARACTERS = 8000


@dataclass(frozen=True)
class Sampling:
    max_new_tokens: int = 128
    seed: int = 0
    greedy: bool = False
    temperature: float = 0.8
    top_k: int = 40  # 0 disables the filter.
    top_p: float = 0.95

    def __post_init__(self):
        if type(self.max_new_tokens) is not int or not 1 <= self.max_new_tokens <= MAX_NEW_TOKENS:
            raise ValueError(f"max_new_tokens must be an integer in [1, {MAX_NEW_TOKENS}]")
        if type(self.seed) is not int or not 0 <= self.seed < 2**63:
            raise ValueError("seed must be an integer in [0, 2**63)")
        if type(self.greedy) is not bool:
            raise ValueError("greedy must be a boolean")
        for name, low, high in (("temperature", 0.0, 5.0), ("top_p", 0.0, 1.0)):
            value = getattr(self, name)
            number = type(value) in (int, float) and math.isfinite(value)
            if not number or not low < value <= high:
                raise ValueError(f"{name} must be in ({low}, {high}]")
        if type(self.top_k) is not int or self.top_k < 0:
            raise ValueError("top_k must be a non-negative integer")

    def to_dict(self):
        return asdict(self)


def choose(logits, sampling, generator):
    """Next token from one row of logits. PAD, BOS and the reserved ID are never chosen.

    Order of the filters: temperature, top-k, top-p. Top-p keeps the smallest set of most
    likely tokens whose probability reaches the threshold.
    """
    scores = logits.detach().to("cpu", torch.float32).clone()
    if scores.ndim != 1 or not bool(torch.isfinite(scores).all()):
        raise ValueError("Logits must be one finite row")
    scores[list(BANNED)] = -math.inf
    if sampling.greedy:
        return int(torch.argmax(scores))
    scores = scores / sampling.temperature
    order = torch.argsort(scores, descending=True, stable=True)
    limit = len(scores) - len(BANNED)
    if sampling.top_k:
        limit = min(limit, sampling.top_k)
    order = order[:limit]
    probabilities = torch.softmax(scores[order], dim=0)
    if sampling.top_p < 1:
        before = torch.cumsum(probabilities, dim=0) - probabilities
        probabilities = probabilities[before < sampling.top_p]
        order = order[: len(probabilities)]
        probabilities = probabilities / probabilities.sum()
    return int(order[torch.multinomial(probabilities, 1, generator=generator)])


class Generator:
    def __init__(self, loaded, *, device="cpu", precision="fp32", guard=None):
        self.model = loaded.model
        self.tokenizer = loaded.tokenizer
        self.config = loaded.config
        self.info = loaded.info
        self.device = torch.device(device)
        self.precision = precision
        self.guard = guard  # Returns a reason to stop, or None.
        self.table = token_bytes(loaded.tokenizer)

    def encode_prompt(self, prompt):
        """BOS plus the literal prompt. Control strings typed by a user stay ordinary text."""
        if not isinstance(prompt, str) or len(prompt) > MAX_PROMPT_CHARACTERS:
            raise ValueError(f"prompt must be text of at most {MAX_PROMPT_CHARACTERS} characters")
        return [self.config.bos_id, *self.tokenizer.encode(prompt)]

    @torch.inference_mode()
    def logits(self, window):
        ids = torch.tensor([window], dtype=torch.long, device=self.device)
        context = (
            torch.autocast(self.device.type, dtype=torch.bfloat16)
            if self.precision == "bf16"
            else nullcontext()
        )
        with context:
            output = self.model(ids)
        return output.logits[0, -1].float().cpu()

    def stream(self, prompt, sampling):
        """Yield {"type": "token", ...} per generated token and one final {"type": "end", ...}."""
        if self.model.training:
            raise RuntimeError("Generation requires the model in evaluation mode")
        history = self.encode_prompt(prompt)
        prompt_tokens = len(history)
        context = self.config.max_context
        generator = torch.Generator(device="cpu").manual_seed(sampling.seed)
        text = Utf8Stream()
        produced, pieces, step_seconds = [], [], []
        reason = "max_new_tokens"
        for _ in range(sampling.max_new_tokens):
            blocked = self.guard() if self.guard else None
            if blocked:
                reason = blocked
                break
            started = time.perf_counter()
            token = choose(self.logits(history[-context:]), sampling, generator)
            step_seconds.append(time.perf_counter() - started)
            produced.append(token)
            if token == self.config.eos_id:
                reason = "eos"
                break
            history.append(token)
            piece = text.push(self.table[token])
            pieces.append(piece)
            yield {"type": "token", "id": token, "text": piece}
        tail = text.finish()
        pieces.append(tail)
        completion = "".join(pieces)
        decode = step_seconds[1:]
        yield {
            "type": "end",
            "stop_reason": reason,
            "tail": tail,
            "completion": completion,
            "ids": produced,
            "prompt_tokens": prompt_tokens,
            "new_tokens": len(produced),
            "prompt_tokens_outside_first_window": max(0, prompt_tokens - context),
            "window_slid": prompt_tokens + len(produced) - 1 > context,
            "replacement_characters": completion.count(REPLACEMENT),
            # The first forward processes the prompt; later ones produce one token each.
            "prefill_seconds": step_seconds[0] if step_seconds else None,
            "decode_seconds": sum(decode),
            "decode_tokens": len(decode),
        }

    def complete(self, prompt, sampling):
        *_, event = self.stream(prompt, sampling)
        return {"prompt": prompt, "sampling": sampling.to_dict(), **event}
