"""Bind a local tokenizer artifact to the decoder configuration that expects it."""

from pathlib import Path

from .config import DecoderConfig


def load_tokenizer(config: DecoderConfig, directory: Path):
    """Load a verified byte-level BPE artifact and reject any disagreement with the model.

    The import is local because the decoder itself must not depend on the tokenizer backend.
    """
    from llm_lab.tokenizer.core import SPECIAL_IDS, ByteLevelBPE

    tokenizer, metadata = ByteLevelBPE.load(Path(directory))
    if metadata["tokenizer_sha256"] != config.tokenizer_sha256:
        raise ValueError("Tokenizer SHA-256 differs from the decoder configuration")
    if tokenizer.vocab_size != config.vocab_size:
        raise ValueError("Tokenizer vocabulary size differs from the decoder configuration")
    expected = {
        "pad": config.pad_id,
        "bos": config.bos_id,
        "eos": config.eos_id,
        "reserved_0": config.reserved_id,
    }
    if SPECIAL_IDS != expected:
        raise ValueError("Tokenizer control IDs differ from the decoder configuration")
    return tokenizer, metadata
