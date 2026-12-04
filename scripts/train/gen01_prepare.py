"""Fit GEN-01 tokenizers and publish a verified local training cache."""

import hashlib
import json
import sqlite3
from collections import Counter
from itertools import batched
from pathlib import Path

from llm_lab.tokenizer.core import SCHEMA_VERSION, ByteLevelBPE
from llm_lab.train.cache import sha256_file, write_cache

ROOT = Path.home() / "src/llm-research-lab"
OUT = ROOT / "artifacts/train/GEN01-NIGHT"
DATA = ROOT / "datasets/data-engine-v2/DATASET-0002-work/recovery"


def write(name, data):
    (OUT / name).write_text(json.dumps(data, indent=2) + "\n")


def main():
    report = json.loads((DATA / "flex/report.json").read_text())
    if (
        report["state"] not in {"experimental_review_required", "target_met"}
        or report["quality_gates"]
        or min(report["conservative_tokens"].values()) < 30_000_000
    ):
        raise ValueError("Corpus failed the experimental quality gates")
    snapshot = DATA / "snapshots" / report["snapshot_name"]
    manifest = json.loads((snapshot / "manifest.local.json").read_text())
    if manifest["logical_sha256"] != report["logical_sha256"]:
        raise ValueError("Snapshot identity mismatch")
    rows = {split: [] for split in ("train", "validation")}
    groups = {}
    for row in manifest["files"]:
        split, key = row["path"].split("/")
        if (
            split not in {"train", "validation", "blind"}
            or groups.setdefault(row["group"], split) != split
        ):
            raise ValueError("Invalid split or cross-split group")
        if split in rows:
            rows[split].append(row)
    with sqlite3.connect(f"file:{DATA / 'catalog.sqlite'}?mode=ro", uri=True) as db:
        langs = {
            key: (lang, domain)
            for key, lang, domain in db.execute(
                "select id, language, domain from documents where split='train'"
            )
        }

    def text(row):
        blob = (snapshot / row["path"]).read_bytes()
        if len(blob) != row["bytes"] or hashlib.sha256(blob).hexdigest() != row["sha256"]:
            raise ValueError("Unverified document")
        return blob.decode("utf-8")

    # Deterministic sample, independently balanced by bytes, from TRAIN only.
    sample = []
    sample_bytes = Counter()
    for row in sorted(rows["train"], key=lambda r: r["path"]):
        lang, _ = langs[row["path"].split("/")[1]]
        if sample_bytes[lang] + row["bytes"] <= 16_000_000:
            sample.append(row)
            sample_bytes[lang] += row["bytes"]

    def encoded(model, part):
        for batch in batched(rows[part], 128):
            texts = [text(row) for row in batch]
            ids = model.encode_batch(texts)
            if model.decode_batch(ids) != texts:
                raise ValueError(f"Round trip failed for {part}")
            yield from zip((row["path"].split("/")[1] for row in batch), ids, strict=True)

    tok = OUT / "tokenizer"
    selection_file = OUT / "tokenizer-selection.json"
    if selection_file.exists():
        previous = json.loads(selection_file.read_text())
        if previous["logical_sha256"] != manifest["logical_sha256"]:
            raise ValueError("Previous tokenizer came from a different snapshot")
        model, metadata = ByteLevelBPE.load(tok)
        digest = metadata["tokenizer_sha256"]
        if sha256_file(tok / "replay.json") != digest:
            raise ValueError("Tokenizer reproduction evidence mismatch")
        scores, preferred = previous["validation_counts"], previous["selected"]
    else:
        scores = {}
        models = {}
        for size in (8192, 16384, 32768):
            model = ByteLevelBPE.fit((text(row) for row in sample), size)
            scores[size] = sum(len(ids) for _, ids in encoded(model, "validation"))
            models[size] = model
            print(size, scores[size], flush=True)
        preferred = 8192
        if scores[16384] <= 0.92 * scores[8192]:
            preferred = 16384
            if scores[32768] <= 0.92 * scores[16384]:
                preferred = 32768
        model = models[preferred]
        replay = ByteLevelBPE.fit((text(row) for row in sample), preferred)
        tok = OUT / "tokenizer"
        tok.mkdir()
        model.save(tok / "tokenizer.json")
        replay.save(tok / "replay.json")
        digest = sha256_file(tok / "tokenizer.json")
        if digest != sha256_file(tok / "replay.json"):
            raise ValueError("Tokenizer fit did not reproduce byte for byte")
        (tok / "metadata.json").write_text(
            json.dumps(
                {
                    "schema_version": SCHEMA_VERSION,
                    "tokenizer_sha256": digest,
                    "signature": model.signatures,
                    "vocab_size": model.vocab_size,
                },
                indent=2,
            )
        )
    by_lang = Counter()
    by_domain = Counter()

    def train():
        for key, ids in encoded(model, "train"):
            lang, domain = langs[key]
            by_lang[lang] += len(ids)
            by_domain[lang, domain] += len(ids)
            yield key, ids

    def validate(_):
        # The acquisition policy was measured with the reference tokenizer. Record
        # the resulting balance with the new tokenizer before accepting its cache.
        if min(by_lang["en"], by_lang["es"]) < 30_000_000:
            raise ValueError("Training cache below the bilingual minimum")
        if abs(by_lang["en"] - by_lang["es"]) > 0.01 * by_lang.total():
            raise ValueError(f"New tokenizer exceeds language imbalance: {dict(by_lang)}")
        for lang in ("en", "es"):
            if by_domain[lang, "encyclopedia"] > 0.60 * by_lang[lang]:
                raise ValueError("New tokenizer exceeds encyclopedia cap")
        # The published domain minimum is measured in conservative reference
        # BPE-8192 units. The frozen snapshot report already enforced it.

    provenance = {
        "dataset_id": "DATASET-0002",
        "logical_sha256": manifest["logical_sha256"],
        "tokenizer_sha256": digest,
    }
    write(
        "tokenizer-selection.json",
        {
            **provenance,
            "sample_bytes": dict(sample_bytes),
            "validation_counts": scores,
            "selected": preferred,
            "vocab_size": model.vocab_size,
        },
    )
    cache = write_cache(
        OUT / "cache",
        {"train": train(), "validation": encoded(model, "validation")},
        vocab_size=model.vocab_size,
        kind="corpus",
        provenance=provenance,
        validate=validate,
    )
    write(
        "data-ready.json",
        {
            "counts": dict(by_lang),
            "cache": cache,
            "domain_tokens": {f"{lang}/{domain}": n for (lang, domain), n in by_domain.items()},
        },
    )
    print("cache validated", dict(by_lang), flush=True)


if __name__ == "__main__":
    main()
