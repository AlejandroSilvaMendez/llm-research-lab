"""Regenerate the single pre-registered variant after the sealed pass and check every limit."""
import collections
import json
from fractions import Fraction as Q
from pathlib import Path

import mix
import mixtures as m
import r1
import sealed_pass as s
import variants as v

ROOT = Path(__file__).resolve().parent
NAME = "selection-B-D35-neutro-hist10-500m.tsv.gz"
EXCLUSIONS = ("mojibake.tsv.gz", "short-entry-affected.tsv.gz", "ds1-proxy-similar.tsv.gz",
              "sellado-b/excluded-train-ids.tsv.gz")


def main():
    s.check_registration("criterios-b.json")
    summary = json.loads((ROOT / "sellado-b/summary.json").read_text())
    assert r1.sha_file(ROOT / EXCLUSIONS[3]) == summary["excluded_sha256"]
    strata = json.loads((v.P6B / "mixtures-r2.json").read_text())["new_quality"]
    sets = {name: v.listed(name) for name in EXCLUSIONS}
    excluded = set().union(*sets.values())
    db, classes = v.open_pool(excluded)
    cells = mix.cells_of(db)
    buckets, docs = m.load_groups(db)
    caps = dict(m.CAPS["D"], encyclopedia=mix.VARIANTS["D35"])
    q = v.quality_for(cells, strata, 0.0)
    item, witness = v.run("B", Q(10, 100), "D35", 500_000_000, (cells, q, buckets, classes, caps))
    assert item["feasible"], json.dumps(item)
    path = ROOT / NAME
    assert not path.exists()
    m.save_witness(witness, path)
    # Independent reading of the saved file against the unfiltered union and every limit.
    full, _ = v.open_pool(set())
    _, every = m.load_groups(full)
    again = v.read_witness(path, every)
    metrics = m.describe(again, caps)
    assert metrics["witness_sha256"] == item["witness_sha256"]
    chosen = {i for lang in m.LANGS for i in again[lang]}
    overlap = {name: len(chosen & ids) for name, ids in sets.items()}
    assert not any(overlap.values()), overlap
    union = mix.union()
    group = {r[0]: r[1] for r in union.execute("SELECT id,group_id FROM docs")}
    union.close()
    affected = v.listed("sellado-b/affected-train-ids.tsv.gz")
    assert not {group[i] for i in affected} & {group[i] for i in chosen}, "affected group selected"
    result = v.measure(again, metrics, classes)
    en, es = (metrics["languages"][lang]["counts"]["inputs_processed"] for lang in ("en", "es"))
    assert en == es and metrics["max_exposures"] <= 4 and result["es_historical_share"] <= 0.10
    for lang in m.LANGS:
        shares = result[f"{lang}_domain_share"]
        assert shares["encyclopedia"] <= 0.35 and result["max_author_share"][lang] <= 0.03
        assert result["max_work_share"][lang] <= 0.01
    ceilings = {}
    for label, ratio in (("sin-limite", None), ("hist15", Q(15, 100)), ("hist10", Q(10, 100)), ("hist5", Q(5, 100))):
        v.STATE["ratio"] = ratio
        ceilings[label] = v.ceiling(cells, caps, q, ratio)
    out = {"file": NAME, "sha256": r1.sha_file(path), "continuous_ceilings": ceilings,
           "eligible_documents": len(docs), "excluded_union": len(excluded), "overlap_with_exclusions": overlap,
           "overall": metrics["overall"], "measures": result,
           "languages": {k: {x: metrics["languages"][k][x] for x in ("docs", "works", "exposure_histogram",
                                                                   "average_exposures_input")} for k in m.LANGS}}
    (ROOT / "regeneracion-b.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
