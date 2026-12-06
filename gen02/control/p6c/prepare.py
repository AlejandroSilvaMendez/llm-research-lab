"""Verify the candidate selection end to end and freeze its reading order. Writes no cache."""
import collections
import json
import sys
import time
from array import array
from hashlib import sha256
from pathlib import Path

import numpy as np

import gen02_data as g

ROOT = Path(__file__).resolve().parent
CANDIDATE = ROOT / "selection-B-D35-neutro-hist10-500m.tsv.gz"
EXCLUSIONS = {"mojibake": "mojibake.tsv.gz", "entradas_cortas": "short-entry-affected.tsv.gz",
              "parecido_ds1_train": "ds1-proxy-similar.tsv.gz",
              "ds1_validation_test_y_grupos": "sellado-b/excluded-train-ids.tsv.gz"}
SEED, POOL = 20261206, 64


def main():
    started = time.time()
    components = g.real_components()
    excluded = {name: g.read_ids(ROOT / file) for name, file in EXCLUSIONS.items()}
    selection = g.read_selection(CANDIDATE)
    documents, matches, rights = g.real_metadata(selection)
    g.admit(selection, documents, excluded, matches)
    print("admision", len(selection), rights, f"{time.time() - started:.0f}s", flush=True)
    rows = g.plan_rows(selection)
    assert rows == g.plan_rows(dict(reversed(list(selection.items())))), "order depends on input order"
    plan_sha = g.write_plan(ROOT / "gen02-plan-rows.tsv.gz", rows)
    contents = np.array([documents[i]["content"] for i, _ in rows], dtype=np.int64)
    lengths = g.fragment_lengths(contents)
    counters = g.schedule_counters(lengths, SEED, POOL)
    counters_again = g.schedule_counters(lengths, SEED, POOL)
    assert counters == counters_again
    print("contadores", counters, flush=True)
    # Full dry encoding: every byte verified, every token count compared, expected ids hashed.
    tokenizer = g.real_tokenizer()
    reader = g.real_reader(documents)
    ids_hash, order_hash = sha256(), sha256()
    offsets = array("Q", [0])
    stored = 0
    for n, (key, ids) in enumerate(g.encoded_rows(rows, documents, reader, tokenizer.encode_batch), 1):
        row = array("H", [1, *ids, 2])
        assert min(ids) > 3 and max(ids) < tokenizer.vocab_size
        ids_hash.update(row.tobytes())
        order_hash.update(f"{key}\n".encode("ascii"))
        stored += len(row)
        offsets.append(stored)
        if n % 100000 == 0:
            print("filas", n, f"{time.time() - started:.0f}s", flush=True)
    by = collections.Counter()
    for identity, _ in rows:
        d = documents[identity]
        by[d["language"] + "|inputs"] += int(g.input_tokens(d["content"]))
        by[d["origin"] + "|rows"] += 1
    result = {
        "components": components, "r2_rights": rights,
        "selection": {"file": CANDIDATE.name, "sha256": g.digest_file(CANDIDATE), "documents": len(selection)},
        "exclusions": {name: {"file": file, "sha256": g.digest_file(ROOT / file), "ids": len(excluded[name])}
                       for name, file in EXCLUSIONS.items()},
        "plan": {"file": "gen02-plan-rows.tsv.gz", "rows": len(rows), "plan_rows_sha256": plan_sha, "seed": g.PLAN_SEED},
        "sampler": {"seed": SEED, "pool_batches": POOL}, "counters": counters, "balance": dict(by),
        "expected_train_cache": {"ids_sha256": ids_hash.hexdigest(), "offsets_sha256": sha256(offsets.tobytes()).hexdigest(),
                                 "order_sha256": order_hash.hexdigest(), "stored_tokens": stored,
                                 "ids_bytes": stored * 2, "offsets_bytes": len(offsets) * 8,
                                 "written": False},
        "tokenizer_sha256": g.TOKENIZER_SHA, "seconds": round(time.time() - started)}
    (ROOT / "admission.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
