"""P6.3 §7-§8: historical-spelling limits and contamination variants over the eligible union.

Documents are never altered or removed from the components; every exclusion is a selection rule.
"""
import collections
import gzip
import itertools
import json
import math
import time
from fractions import Fraction as Q
from pathlib import Path

import catalog as p6
import mix
import mixtures as m
import ortho
import r1
import union
from verify import read_witness

ROOT = Path(__file__).resolve().parent
P6B = union.P6B
HISTORICAL = "AGH"
MARK = "|H"
GROUP_CAP = Q(1, 100)          # one work (group) within one language
BUDGETS = (500_000_000, 750_000_000, 1_000_000_000)
RATIOS = (None, Q(15, 100), Q(10, 100), Q(5, 100))
STATE = {"ratio": None, "half": 0}


def listed(name):
    with gzip.open(ROOT / name, "rt") as stream:
        return {line.split("\t")[0].strip() for line in stream}


def historical_limits(cells, half, ratio):
    marked = {c: n for c, n in cells.items() if c[1].endswith(MARK)}
    total = sum(marked.values())
    if ratio is None or not total:
        return {}
    return {c: math.floor(ratio * half * n / total) for c, n in marked.items()}


def flow(cells, wanted, caps, rule="B", quality=None, add_supply=False, margin=0, empirical_limits=None):
    limits = dict(empirical_limits or {})
    for cell, value in historical_limits(cells, wanted, STATE["ratio"]).items():
        limits[cell] = min(value, limits.get(cell, value))
    return mix.limited_flow(cells, wanted, caps, rule, quality, add_supply, margin, limits)


m.cell_flow = flow


def allocate(buckets, quotas, half):
    """The P6.2 whole-document allocation plus a per-work ceiling inside each language."""
    selected = {}
    for lang in m.LANGS:
        used, work = collections.Counter(), collections.Counter()
        selected[lang] = {}
        for cell, wanted in sorted(quotas[lang].items()):
            remaining = wanted
            for exposure in range(1, mix.LIMIT + 1):
                if not remaining:
                    break
                for d in buckets[(lang, *cell)]:
                    prev = selected[lang].get(d.id)
                    if (prev[1] if prev else 0) != exposure - 1 or d.inputs > remaining:
                        continue
                    if d.author and used[d.author] + d.inputs > math.floor(m.AUTHOR_CAP * (half - m.TAIL)):
                        continue
                    if work[d.group] + d.inputs > math.floor(GROUP_CAP * (half - m.TAIL)):
                        continue
                    selected[lang][d.id] = d, exposure
                    remaining -= d.inputs
                    work[d.group] += d.inputs
                    if d.author:
                        used[d.author] += d.inputs
                    if not remaining:
                        break
    return selected


m.allocate = allocate


def open_pool(excluded):
    """The union with historical documents in their own cells and excluded ids removed."""
    db = union.open_union()
    classes = ortho.load_classes()
    db.execute("CREATE TEMP TABLE hist(id TEXT PRIMARY KEY) WITHOUT ROWID")
    db.executemany("INSERT INTO hist VALUES (?)", ((i,) for i, c in classes.items() if c in HISTORICAL))
    db.execute("CREATE TEMP TABLE out(id TEXT PRIMARY KEY) WITHOUT ROWID")
    db.executemany("INSERT INTO out VALUES (?)", ((i,) for i in excluded))
    db.execute("DROP VIEW temp.docs")
    columns = "id,fingerprint,content_hash,origin,language,domain,source,{family},group_id,author,author_key,license,content,inputs,targets,bytes,length_bin"
    family = f"CASE WHEN id IN (SELECT id FROM hist) THEN family||'{MARK}' ELSE family END AS family"
    both = " UNION ALL ".join(f"SELECT * FROM {t}" for t in ("old.docs", "main.docs"))
    db.execute(f"CREATE TEMP VIEW docs AS SELECT {columns.format(family=family)} FROM ({both}) "
               "WHERE id NOT IN (SELECT id FROM out)")
    return db, classes


def quality_for(cells, strata, penalty):
    plain = {lang: collections.defaultdict(int) for lang in m.LANGS}
    for lang in m.LANGS:
        for (domain, family), n in cells[lang].items():
            plain[lang][domain, family.removesuffix(MARK)] += n
    base = mix.quality_prior(plain, strata)
    out = {lang: collections.defaultdict(float) for lang in m.LANGS}
    for lang in m.LANGS:
        for domain, family in cells[lang]:
            value = base[lang][domain, family.removesuffix(MARK)]
            # A positive penalty takes modern Spanish first, at the price of more repetition.
            out[lang][domain, family] = value - penalty if family.endswith(MARK) else value
    return out


def ceiling(cells, caps, q, ratio):
    STATE["ratio"] = ratio

    def fits(total):
        half = total // 2
        return all(flow(cells[lang], half, caps, "D", q[lang], margin=m.TAIL * 2)[0] == half for lang in m.LANGS)

    low, high = 0, 2_000_000_000
    while high - low > 200_000:
        mid = (low + high) // 2
        low, high = (mid, high) if fits(mid) else (low, mid)
    return low


def measure(witness, metrics, classes, strict=True):
    es = witness["es"]
    total = metrics["languages"]["es"]["counts"]["inputs_processed"]
    by_class, merged = collections.Counter(), {lang: collections.Counter() for lang in m.LANGS}
    for d, n in es.values():
        by_class[classes.get(d.id, "?")] += d.inputs * n
    groups = {}
    for lang in m.LANGS:
        work = collections.Counter()
        for d, n in witness[lang].values():
            work[d.group] += d.inputs * n
            merged[lang][d.family.removesuffix(MARK)] += d.inputs * n
        half = metrics["languages"][lang]["counts"]["inputs_processed"]
        groups[lang] = max(work.values()) / half
        assert max(merged[lang].values()) <= m.FAMILY_CAP * half, "merged family cap"
        assert not strict or groups[lang] <= GROUP_CAP, "work concentration"
    domains = metrics["languages"]["es"]["domain"]
    tokens = collections.Counter()
    for lang in m.LANGS:
        for d, n in witness[lang].values():
            tokens["r2" if d.source == "project-gutenberg" else "other"] += d.inputs * n
    return {
        "es_orthography_share_of_processed": {c: round(by_class[c] / total, 5) for c in "MAGHDO" if by_class[c]},
        "es_historical_share": round(sum(by_class[c] for c in HISTORICAL) / total, 5),
        "es_domain_share": {k: round(v / total, 4) for k, v in sorted(domains.items())},
        "en_domain_share": {k: round(v / metrics["languages"]["en"]["counts"]["inputs_processed"], 4)
                            for k, v in sorted(metrics["languages"]["en"]["domain"].items())},
        "family_share": {lang: {k: round(v / metrics["languages"][lang]["counts"]["inputs_processed"], 4)
                                for k, v in sorted(merged[lang].items())} for lang in m.LANGS},
        "max_work_share": {k: round(v, 5) for k, v in groups.items()},
        "max_author_share": {lang: round(metrics["languages"][lang]["largest_author_share"], 5) for lang in m.LANGS},
        "gutenberg_share_of_es": round(tokens["r2"] / total, 4),
        "repeated_inputs": metrics["overall"]["inputs_repeated"],
        "mean_exposure_per_input": round(metrics["input_exposure_mean"], 4),
        "documents": sum(len(v) for v in witness.values()),
    }


def exposure_to(witness, ids):
    rows = [(d, n) for lang in m.LANGS for i, (d, n) in witness[lang].items() if i in ids]
    return {"documents": len(rows), "inputs_processed": sum(d.inputs * n for d, n in rows)}


def run(label, ratio, variant, nominal, state):
    cells, q, buckets, classes, caps = state
    STATE["ratio"] = ratio
    mix.LIMIT = 4
    bound = ceiling(cells, caps, q, ratio)
    item = {"continuous_ceiling": bound}
    wanted = nominal + 32768
    if wanted > bound:
        item.update(feasible=False, deficit=nominal - bound if nominal > bound else 0)
        return item, None
    STATE["ratio"] = ratio
    try:
        metrics, witness = mix.attempt(wanted, caps, cells, q, buckets)
    except ValueError as error:
        item.update(feasible=False, witness_error=str(error))
        return item, None
    got = metrics["overall"]["inputs_processed"]
    item.update(feasible=got >= nominal, inputs_processed=got, inputs_unique=metrics["overall"]["inputs_unique"],
                targets_processed=metrics["overall"]["targets_processed"], witness_sha256=metrics["witness_sha256"],
                **measure(witness, metrics, classes))
    return item, witness


def name_of(ratio):
    return "sin-limite" if ratio is None else f"hist{int(ratio * 100)}"


def main():
    started = time.time()
    strata = json.loads((P6B / "mixtures-r2.json").read_text())["new_quality"]
    damaged = listed("mojibake.tsv.gz")
    short = listed("short-entry-affected.tsv.gz")
    proxy = listed("ds1-proxy-similar.tsv.gz")
    sampled = listed("ds1-sample-affected.tsv.gz")
    out = {"historical_classes": HISTORICAL, "work_cap": "1/100", "modern_first_penalty": 0.6, "excluded": {"mojibake": len(damaged), "short_entry": len(short),
           "ds1_proxy": len(proxy), "ds1_held_sized_sample": len(sampled)}, "contamination": {}}
    original = dict(m.CAPS["D"])
    pools = {"K0": damaged | short, "K1": damaged | short | proxy}
    for contamination, excluded in pools.items():
        db, classes = open_pool(excluded)
        cells = mix.cells_of(db)
        buckets, docs = m.load_groups(db)
        block = {"eligible_documents": len(docs), "variants": {}}
        for (variant, share), (preference, penalty) in itertools.product(
                mix.VARIANTS.items(), (("neutro", 0.0), ("moderno", 0.6))):
            caps = dict(original, encyclopedia=share)
            q = quality_for(cells, strata, penalty)
            for ratio in RATIOS:
                for nominal in BUDGETS:
                    label = f"{contamination}-{variant}-{preference}-{name_of(ratio)}-{nominal // 1_000_000}m"
                    item, witness = run(label, ratio, variant, nominal, (cells, q, buckets, classes, caps))
                    block["variants"][label] = item
                    if witness is not None and variant == "D35":
                        path = ROOT / f"selection-{label}.tsv.gz"
                        if path.exists():
                            path.unlink()
                        m.save_witness(witness, path)
                        item["file_sha256"] = r1.sha_file(path)
                        item["exposure_to_ds1_proxy"] = exposure_to(witness, proxy)
                        item["exposure_to_ds1_held_sized_sample"] = exposure_to(witness, sampled)
                    d = item.get("es_domain_share", {})
                    print(label, item["continuous_ceiling"] // 100000 / 10, item["feasible"],
                          "hist", item.get("es_historical_share"), "rep", item.get("repeated_inputs"),
                          "es edu/pro/sci/gov", d.get("education"), d.get("prose"), d.get("science"), d.get("government"),
                          "PG", item.get("gutenberg_share_of_es"), "obra", item.get("max_work_share", {}).get("es"),
                          item.get("witness_error", "")[:60], flush=True)
        out["contamination"][contamination] = block
        db.close()
    # P6.2 original D35 500 M, measured with the same yardsticks.
    db, classes = open_pool(set())
    _, docs = m.load_groups(db)
    witness = read_witness(P6B / "selection-D35-x4-500m.tsv.gz", docs)
    metrics = m.describe(witness)
    out["p62_original_D35_500m"] = {**measure(witness, metrics, classes, strict=False),
        "inputs_processed": metrics["overall"]["inputs_processed"], "exposure_to_mojibake": exposure_to(witness, damaged),
        "exposure_to_ds1_proxy": exposure_to(witness, proxy), "exposure_to_ds1_held_sized_sample": exposure_to(witness, sampled)}
    print("original", json.dumps(out["p62_original_D35_500m"]))
    m.CAPS["D"] = original
    out["seconds"] = round(time.time() - started)
    (ROOT / "variants.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
