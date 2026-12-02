"""Byte-level BPE, explicit control tokens and local artifact integrity."""

import hashlib
import json
from itertools import batched

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from llm_lab.data.acquisition import read_json, sha256

SCHEMA_VERSION = 1
SPECIALS = {"pad": "<|pad|>", "bos": "<|bos|>", "eos": "<|eos|>", "reserved_0": "<|reserved_0|>"}
SPECIAL_IDS = {role: index for index, role in enumerate(SPECIALS)}
CONTROL_IDS = frozenset(SPECIAL_IDS.values())
ALPHABET = tuple(sorted(pre_tokenizers.ByteLevel.alphabet()))


def json_digest(data):
    payload = json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def signatures(tokenizer):
    model = json.loads(tokenizer.to_str())["model"]
    return {
        "vocab_sha256": json_digest(model["vocab"]),
        "merges_sha256": json_digest(model["merges"]),
        "merges": len(model["merges"]),
    }


class ByteLevelBPE:
    """Encode whole documents without implicitly adding BOS, EOS, or padding."""

    def __init__(self, tokenizer):
        self._tokenizer = tokenizer
        # When true, registered special strings are encoded as ordinary literal text.
        self._tokenizer.encode_special_tokens = True
        self.vocab_size = tokenizer.get_vocab_size()
        if any(
            tokenizer.token_to_id(token) != SPECIAL_IDS[role] for role, token in SPECIALS.items()
        ):
            raise ValueError("Unexpected control token mapping")
        if not self.alphabet_coverage == len(ALPHABET):
            raise ValueError("Incomplete byte alphabet")

    @classmethod
    def fit(cls, texts, vocab_size, *, min_frequency=2, batch_size=128):
        if type(vocab_size) is not int or vocab_size < len(ALPHABET) + len(SPECIALS):
            raise ValueError("Vocabulary must hold all bytes and control tokens")
        tokenizer = Tokenizer(models.BPE())
        tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
        tokenizer.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=min_frequency,
            show_progress=False,
            initial_alphabet=list(ALPHABET),
            special_tokens=list(SPECIALS.values()),
        )
        tokenizer.train_from_iterator(batched(texts, batch_size), trainer=trainer)
        return cls(tokenizer)

    @property
    def alphabet_coverage(self):
        return sum(self._tokenizer.token_to_id(item) is not None for item in ALPHABET)

    @property
    def signatures(self):
        return signatures(self._tokenizer)

    def encode(self, text, *, boundaries=False):
        ids = self.encode_batch([text])[0]
        if boundaries:
            return [SPECIAL_IDS["bos"], *ids, SPECIAL_IDS["eos"]]
        return ids

    def encode_batch(self, texts):
        encodings = self._tokenizer.encode_batch(texts, add_special_tokens=False)
        ids = [entry.ids for entry in encodings]
        if any(CONTROL_IDS.intersection(row) for row in ids):
            raise ValueError("Control token emitted while encoding literal text")
        return ids

    def decode(self, ids):
        if any(type(item) is not int or not 0 <= item < self.vocab_size for item in ids):
            raise ValueError("Invalid token ID")
        return self._tokenizer.decode(ids, skip_special_tokens=True)

    def decode_batch(self, ids):
        # These IDs originate from encode_batch, which excludes registered controls.
        return self._tokenizer.decode_batch(ids, skip_special_tokens=True)

    def save(self, model_path):
        self._tokenizer.save(str(model_path), pretty=False)

    @classmethod
    def load(cls, directory):
        metadata = read_json(directory / "metadata.json")
        model_path = directory / "tokenizer.json"
        if metadata["schema_version"] != SCHEMA_VERSION:
            raise ValueError("Unsupported tokenizer artifact schema")
        if sha256(model_path) != metadata["tokenizer_sha256"]:
            raise ValueError("Tokenizer artifact SHA-256 mismatch")
        model = cls(Tokenizer.from_file(str(model_path)))
        if model.signatures != metadata["signature"] or model.vocab_size != metadata["vocab_size"]:
            raise ValueError("Tokenizer artifact disagrees with its metadata")
        return model, metadata
