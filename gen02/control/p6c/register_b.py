"""Fix the option B criteria and code identities before any reference text is opened."""
import json
from datetime import datetime
from pathlib import Path

import sealed_pass as s

ROOT = Path(__file__).resolve().parent
record = {
    "fixed_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    "reference_text": "DATASET-0001 validation and test shards listed in its manifest; columns text and language only",
    "normalization": "llm_lab token_words: casefold, runs of letters and digits",
    "criteria": {
        "containment_or_jaccard": f"distinct 5-word blake2b-64 shingles: shared/min >= {s.CONTAINMENT} or Jaccard >= {s.JACCARD}",
        "shared_13_words": f"any identical window of {s.WINDOW} normalized words (blake2b-64)",
        "identical_text": "same normalized word sequence (SHA-256) or same raw UTF-8 SHA-256",
    },
    "compared_against": "every eligible TRAIN document of DATASET-0003 certified + R1 + R2",
    "exclusion": "every affected document and every eligible document of its group_id",
    "kept_exclusions": ["mojibake.tsv.gz", "short-entry-affected.tsv.gz", "ds1-proxy-similar.tsv.gz"],
    "regeneration": "only the K1-D35-neutro-hist10-500m variant: same caps, quality prior, work cap 1/100, author cap, "
                    "4 exposures, historical limit 10 percent, 500000000 nominal inputs; no other variant is chosen "
                    "from these results and no limit is relaxed; if infeasible, stop and report the deficit",
    "outputs": "affected and excluded TRAIN ids, aggregate counts, sealed hashes; no reference text, no pairing",
    "limits": "lexical comparison only: paraphrase, translation and small variants below the criteria are not detected",
    "files": {n: s.digest_file(ROOT / n) for n in (
        "sealed_pass.py", "test_sealed.py", "tests-sealed.log", "variants.py", "mojibake.tsv.gz",
        "short-entry-affected.tsv.gz", "ds1-proxy-similar.tsv.gz", "../p6b/r2.py",
        "code/src/llm_lab/data/v2/g12_catalog.py")},
}
with open(ROOT / "criterios-b.json", "x") as out:
    json.dump(record, out, indent=1)
print(s.digest_file(ROOT / "criterios-b.json"), record["fixed_at"])
