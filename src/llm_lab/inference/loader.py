"""Verified, read-only loading of the pinned checkpoint and its tokenizer."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import torch

from llm_lab.model import Decoder, DecoderConfig
from llm_lab.tokenizer.core import ByteLevelBPE
from llm_lab.train import checkpoint
from llm_lab.train.config import ROOT

PIN = ROOT / "configs/inference/gen00.json"


@dataclass(frozen=True)
class LoadedModel:
    model: Decoder
    tokenizer: ByteLevelBPE
    config: DecoderConfig
    info: dict


def weights_digest(model):
    """SHA-256 over parameter names and bytes, to show that weights were not modified."""
    state = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        state.update(name.encode("utf-8") + b"\0")
        state.update(tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return state.hexdigest()


def read_pin(path=PIN):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_model(pin=None, *, root=ROOT, device=None):
    """Verify every artifact against the pin before any tensor is deserialized.

    Only the model weights reach the device. The optimizer state stored in the same file is
    read with `weights_only=True` and dropped. Nothing is written next to the checkpoint.
    """
    pin = read_pin() if pin is None else pin
    root = Path(root)
    directory = root / pin["checkpoint"]
    manifest = checkpoint.verify(directory)  # Hashes state.pt against its manifest.
    if manifest["state_sha256"] != pin["state_sha256"] or manifest["step"] != pin["step"]:
        raise ValueError("Checkpoint is not the approved one")
    config = DecoderConfig.from_json(root / pin["model_config"])
    if config.parameter_count != pin["parameters"]:
        raise ValueError("Model configuration has an unexpected parameter count")
    stored = manifest["fingerprint"]["model"]
    if stored != {name: getattr(config, name) for name in config.__slots__}:
        raise ValueError("Checkpoint was trained with a different architecture")
    tokenizer, metadata = ByteLevelBPE.load(root / pin["tokenizer"])
    expected = pin["tokenizer_sha256"]
    if metadata["tokenizer_sha256"] != expected or config.tokenizer_sha256 != expected:
        raise ValueError("Tokenizer is not the approved one")
    if tokenizer.vocab_size != config.vocab_size:
        raise ValueError("Tokenizer and model vocabularies differ")
    state = torch.load(directory / "state.pt", map_location="cpu", weights_only=True)["model"]
    broken = [name for name, tensor in state.items() if not bool(torch.isfinite(tensor).all())]
    if broken:
        raise ValueError(f"Checkpoint holds non-finite weights: {broken[:5]}")
    model = Decoder(config)
    model.load_state_dict(state, strict=True)
    if sum(p.numel() for p in model.parameters()) != pin["parameters"]:
        raise ValueError("Loaded model has an unexpected parameter count")
    model.eval().requires_grad_(False)
    if device is not None:
        model.to(device)
    info = {
        "checkpoint": directory.name,
        "state_sha256": manifest["state_sha256"],
        "step": manifest["step"],
        "tokenizer_sha256": expected,
        "parameters": pin["parameters"],
        "max_context": config.max_context,
        "weights_sha256": weights_digest(model),
    }
    return LoadedModel(model, tokenizer, config, info)
