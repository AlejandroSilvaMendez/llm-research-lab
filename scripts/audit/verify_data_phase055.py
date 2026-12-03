"""Independent read-only checks of corpus, tokenizer and token cache for the FASE 05.5 audit.

`--hashes` (data interpreter): manifest identity, every shard hash (test only as opaque bytes),
tokenizer SHA-256 and a UTF-8 prefix probe on authored strings.
`--cache` (PyTorch interpreter, NumPy): cache integrity and provenance, token invariants,
cross-split duplicates, n-gram overlap and count baselines fitted on train, scored on
validation. Test is never opened as documents. No weights are trained.
"""

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
CACHE = ROOT / "datasets/token-cache/DATASET-0001-bpe8192"
TOKENIZER = ROOT / "artifacts/tokenizer/EXP-TOK-002/bpe-8192"
EXPECTED_TOKENIZER = "b87a13c52362d90ccb2d14744083c531458127a027c491e100ca9b6bc919c8c4"
EXPECTED_CORPUS = "b8c163ca96652ba32c833d2c91f607f156c0b52237e8eff07de673e9c7537798"


def hashes():
    from llm_lab.data.acquisition import read_json, sha256
    from llm_lab.tokenizer.core import ByteLevelBPE
    from llm_lab.tokenizer.experiment import ApprovedCorpus

    config = read_json(ROOT / "configs/tokenizer/gen00.json")
    started = time.perf_counter()
    corpus = ApprovedCorpus(
        ROOT / config["dataset_path"], ROOT / config["published_manifest"], config
    )
    integrity = corpus.audit_integrity()
    tokenizer, metadata = ByteLevelBPE.load(TOKENIZER)
    # UTF-8 prefix probe on authored text: decoding a cut inside a multibyte character.
    probes = ["Año añadido: Ñandú, acción, pingüino ⇒ ∑ 😀 文字", "naïve café — résumé ✓"]
    cuts = replacement = 0
    for text in probes:
        ids = tokenizer.encode(text)
        assert tokenizer.decode(ids) == text
        for end in range(1, len(ids)):
            cuts += 1
            replacement += "�" in tokenizer.decode(ids[:end])
    return {
        "corpus": integrity,
        "corpus_logical_sha256_matches": corpus.logical_sha256 == EXPECTED_CORPUS,
        "tokenizer_sha256": metadata["tokenizer_sha256"],
        "tokenizer_sha256_matches": metadata["tokenizer_sha256"] == EXPECTED_TOKENIZER,
        "tokenizer_file_sha256": sha256(TOKENIZER / "tokenizer.json"),
        "tokenizer_train_split": metadata["train_split"],
        "tokenizer_train_documents": metadata["train"]["documents"],
        "utf8_prefix_probe": {
            "prefix_cuts": cuts,
            "prefixes_decoding_to_replacement_char": replacement,
            "note": "authored strings; whole sequences round-trip exactly",
        },
        "seconds": round(time.perf_counter() - started, 3),
    }


def window_hashes(ids, starts, ends, width):
    """64-bit polynomial hashes of every content window that stays inside one document."""
    import numpy as np

    content = np.zeros(len(ids), dtype=bool)
    for begin, end in zip(starts, ends, strict=True):
        content[begin + 1 : end - 1] = True  # Exclude BOS and EOS.
    values = ids.astype(np.uint64)
    count = len(ids) - width + 1
    acc = np.zeros(count, dtype=np.uint64)
    base = np.uint64(1_000_003)
    with np.errstate(over="ignore"):
        for offset in range(width):
            acc = acc * base + values[offset : offset + count]
    bad = np.concatenate([[0], np.cumsum(~content)])
    inside = (bad[width:] - bad[:-width]) == 0
    return acc[inside]


def cache_checks(width):
    import numpy as np

    from llm_lab.train.cache import BOS, EOS, RESERVED, verify_cache

    started = time.perf_counter()
    manifest = verify_cache(CACHE)
    provenance = manifest["provenance"]
    result = {
        "kind": manifest["kind"],
        "provenance_matches": {
            "tokenizer": provenance["tokenizer_sha256"] == EXPECTED_TOKENIZER,
            "corpus": provenance["corpus_logical_sha256"] == EXPECTED_CORPUS,
            "train_order": provenance["expected_train_order_sha256"]
            == manifest["splits"]["train"]["order_sha256"],
        },
        "build_git_commit": provenance.get("git_commit"),
        "build_git_dirty": provenance.get("git_dirty"),
        "splits": {},
    }
    data = {}
    for split in ("train", "validation"):
        ids = np.fromfile(CACHE / f"{split}.ids.bin", dtype="<u2")
        offsets = np.fromfile(CACHE / f"{split}.offsets.bin", dtype="<u8").astype(np.int64)
        starts, ends = offsets[:-1], offsets[1:]
        lengths = ends - starts
        inner = np.ones(len(ids), dtype=bool)
        inner[starts] = False
        inner[ends - 1] = False
        invariants = {
            "bos_at_every_start": bool((ids[starts] == BOS).all()),
            "eos_at_every_end": bool((ids[ends - 1] == EOS).all()),
            "no_control_ids_inside": bool((ids[inner] > RESERVED).all()),
            "ids_below_vocab": bool((ids < manifest["vocab_size"]).all()),
            "min_stored_length": int(lengths.min()),
        }
        documents = {
            hashlib.sha256(ids[a:b].tobytes()).hexdigest()
            for a, b in zip(starts, ends, strict=True)
        }
        data[split] = (ids, starts, ends, documents)
        result["splits"][split] = {
            "documents": len(lengths),
            "stored_tokens": len(ids),
            "transitions": int((lengths - 1).sum()),
            "distinct_documents": len(documents),
            "length_p50_p90_p99_max": [
                int(np.percentile(lengths, q)) for q in (50, 90, 99)
            ] + [int(lengths.max())],
            **invariants,
        }
    train, validation = data["train"], data["validation"]
    result["validation_documents_identical_to_train"] = len(train[3] & validation[3])
    train_windows = np.unique(window_hashes(train[0], train[1], train[2], width))
    validation_windows = window_hashes(validation[0], validation[1], validation[2], width)
    shared = np.isin(validation_windows, train_windows)
    result[f"validation_{width}gram_windows"] = len(validation_windows)
    result[f"validation_{width}gram_windows_seen_in_train"] = float(shared.mean())
    result["count_baselines_nats_per_target"] = baselines(train, validation, manifest)
    result["seconds"] = round(time.perf_counter() - started, 3)
    return result


def baselines(train, validation, manifest):
    """Unigram and add-one bigram cross-entropy fitted on train targets, scored on validation.

    Targets follow the training contract: every transition inside a document, EOS included.
    """
    import numpy as np

    vocab = manifest["vocab_size"]

    def transitions(ids, starts, ends):
        keep = np.ones(len(ids) - 1, dtype=bool)
        keep[(ends - 1)[:-1]] = False  # EOS -> next BOS is not a transition.
        return ids[:-1][keep].astype(np.int64), ids[1:][keep].astype(np.int64)

    left, right = transitions(*train[:3])
    unigram = np.bincount(right, minlength=vocab).astype(np.float64) + 1.0
    unigram /= unigram.sum()
    pairs = np.bincount(left * vocab + right, minlength=vocab * vocab).astype(np.float64)
    rows = pairs.reshape(vocab, vocab).sum(axis=1)
    v_left, v_right = transitions(*validation[:3])
    unigram_loss = float(-np.log(unigram[v_right]).mean())
    bigram = (pairs[v_left * vocab + v_right] + 1.0) / (rows[v_left] + vocab)
    return {
        "uniform": math.log(vocab),
        "unigram_add_one": unigram_loss,
        "bigram_add_one": float(-np.log(bigram).mean()),
        "validation_targets": len(v_right),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hashes", action="store_true")
    parser.add_argument("--cache", action="store_true")
    parser.add_argument("--window", type=int, default=32)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = {"backend": "cpu", "test_documents_opened": 0}
    if args.hashes:
        payload["hashes"] = hashes()
    if args.cache:
        payload["cache"] = cache_checks(args.window)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
