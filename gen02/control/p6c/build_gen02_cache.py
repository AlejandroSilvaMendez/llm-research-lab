"""Build the GEN-02 cache. Refuses before reading any document unless the owner's decision about
the unresolved references exists and names this exact plan and selection. Authorizes no training."""
import json
import shutil
from pathlib import Path

import gen02_data as g
import prepare as p

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "cache/GEN02-500M"


def main():
    admission = json.loads((ROOT / "admission.json").read_text())
    selection_sha = admission["selection"]["sha256"]
    plan_sha = admission["plan"]["plan_rows_sha256"]
    g.require_approval(g.APPROVAL, plan_sha, selection_sha)
    g.require(shutil.disk_usage(ROOT).free > 100 * 1024**3, "less than 100 GiB free")
    g.require(g.real_components() == admission["components"], "components differ from the admission")
    g.require(g.digest_file(p.CANDIDATE) == selection_sha, "selection differs")
    excluded = {}
    for name, entry in admission["exclusions"].items():
        g.require(g.digest_file(ROOT / entry["file"]) == entry["sha256"], f"exclusion record differs: {name}")
        excluded[name] = g.read_ids(ROOT / entry["file"])
    selection = g.read_selection(p.CANDIDATE)
    documents, matches, _ = g.real_metadata(selection)
    g.admit(selection, documents, excluded, matches)
    rows = g.plan_rows(selection)
    g.require(g.write_plan(ROOT / "gen02-plan-rows.rebuilt.gz", rows) == plan_sha, "reading order differs")
    tokenizer = g.real_tokenizer()
    OUTPUT.parent.mkdir(mode=0o700, exist_ok=True)
    manifest = g.build_cache(
        OUTPUT, rows, documents, g.real_reader(documents), tokenizer.encode_batch, g.control_validation(),
        approval=g.APPROVAL, plan_sha256=plan_sha, selection_sha256=selection_sha, vocab_size=tokenizer.vocab_size,
        provenance={"dataset_id": "DATASET-0003-R2/GEN-02-500M", "tokenizer_sha256": g.TOKENIZER_SHA,
                    "components": admission["components"], "approval_sha256": g.digest_file(g.APPROVAL),
                    "validation": "existing DATASET-0003 control development holdout, token rows copied"})
    expected = admission["expected_train_cache"]
    for key in ("ids_sha256", "offsets_sha256", "order_sha256"):
        g.require(manifest["splits"]["train"][key] == expected[key], f"cache differs from the dry run: {key}")
    (OUTPUT.parent / "GEN02-500M-verification.json").write_text(json.dumps(g.verify_built(OUTPUT, rows, documents), indent=1) + "\n")
    print(json.dumps(manifest["splits"], indent=1))


if __name__ == "__main__":
    main()
