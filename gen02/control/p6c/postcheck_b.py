"""Independent checks of the finished GEN-02 cache. CPU; reads TRAIN, caches and sealed hashes."""
import gzip
import json
import multiprocessing as mp
import time
from pathlib import Path

import sealed_pass as s
import union
from llm_lab.train.cache import sha256_file, verify_cache

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "cache/GEN02-500M"


def main():
    started = time.time()
    s.check_registration("criterios-b.json")
    manifest = verify_cache(CACHE)
    admission = json.loads((ROOT / "admission.json").read_text())
    with gzip.open(ROOT / admission["plan"]["file"], "rt") as stream:
        planned = {line.split("\t")[0] for line in stream}
    excluded = set()
    for entry in admission["exclusions"].values():
        with gzip.open(ROOT / entry["file"], "rt") as stream:
            excluded |= {line.split("\t")[0].strip() for line in stream}
    documents, roots = s.eligible()
    affected = s.ROOT / "sellado-b/affected-train-ids.tsv.gz"
    with gzip.open(affected, "rt") as stream:
        groups = {documents[line.strip()]["group"] for line in stream}
    s.SHARED.update(ref=s.load(ROOT / "sellado-b"), roots=roots)
    rows = [(i, documents[i]["origin"], documents[i]["content_hash"]) for i in sorted(planned)]
    hits, seen = [], 0
    with mp.get_context("fork").Pool(14) as pool:
        for out, _, count in pool.imap_unordered(s.work, [rows[n:n + 400] for n in range(0, len(rows), 400)]):
            hits += out
            seen += count
    control = union.CONTROL / "cache/DATASET-0003-control"
    result = {
        "cache_manifest_sha256": sha256_file(CACHE / "manifest.json"),
        "planned_documents": len(planned), "rechecked_against_sealed_hashes": seen, "matching_documents": len(hits),
        "planned_in_any_exclusion": len(planned & excluded),
        "planned_in_affected_groups": sum(documents[i]["group"] in groups for i in planned),
        "validation_identical_to_control": all(
            sha256_file(CACHE / n) == sha256_file(control / n) for n in ("validation.ids.bin", "validation.offsets.bin")),
        "train_documents": manifest["splits"]["train"]["documents"], "seconds": round(time.time() - started)}
    (ROOT / "postcheck-b.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))
    assert seen == len(planned) and not hits and not result["planned_in_any_exclusion"]
    assert not result["planned_in_affected_groups"] and result["validation_identical_to_control"]


if __name__ == "__main__":
    main()
