"""P6.2 inventory over the three components and D simulations with 1, 2 or 4 exposures."""
import collections
import gzip
import json
import math
import sqlite3
import sys
import time
from contextlib import closing
from fractions import Fraction as Q
from hashlib import blake2b, sha256
from pathlib import Path

import catalog as p6
import mixtures as m
import quality as p6q
import r1
import r2
from process import SOURCE, plain

ROOT = Path(__file__).resolve().parent
CONTROL = ROOT.parent
FAMILY = "Project Gutenberg"
P6_INDEX = CONTROL / "p6/train-metadata.sqlite"
INDEX = ROOT / "r2-metadata.sqlite"
EXPOSURES = (1, 2, 4)
VARIANTS = {"D45": Q(45, 100), "D35": Q(35, 100)}
BASE_FLOW = m.cell_flow
LIMIT = 4


def build_index():
    p6.require_digest(P6_INDEX, "f638ac3f41b4f99879e92d175a4a850fb13b88f25d114d3b867cf295047e9d7e")
    r2.load(ROOT / r2.DATASET)
    if INDEX.exists():
        INDEX.unlink()
    with closing(r1.readonly(P6_INDEX)) as old:
        existing = {}
        for row in old.execute("SELECT DISTINCT author_key FROM docs WHERE language='es' AND author_key<>''"):
            existing[frozenset(row[0].split())] = row[0]
    db = sqlite3.connect(INDEX)
    db.executescript(p6.SCHEMA)
    merged = collections.Counter()
    with closing(r1.readonly(ROOT / r2.DATASET / "additions.sqlite")) as add, db:
        for row in add.execute("SELECT * FROM documents"):
            info = json.loads(row["info"])
            key = " ".join(plain(row["author"] or "").split())
            if key in ("anonymous", "anonimo", "various", "varios", "unknown"):
                key = ""
            if key and frozenset(key.split()) in existing:
                key = existing[frozenset(key.split())]
                merged["autor_conciliado"] += 1
            content = row["tokens"]
            db.execute("INSERT INTO docs VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", (
                row["id"], row["fingerprint"], row["content_hash"], "adiciones_r2", row["language"],
                row["domain"], row["source"], FAMILY, row["group_id"], row["author"] or "", key,
                info["license"], content, p6.plan.input_tokens(content), content + 1, row["bytes"],
                max(v for v in p6.LENGTHS if content >= v)))
    db.close()
    return merged


def union():
    db = sqlite3.connect(INDEX.as_uri() + "?mode=ro", uri=True)
    db.execute("ATTACH DATABASE ? AS old", (P6_INDEX.as_uri() + "?mode=ro&immutable=1",))
    db.execute("CREATE TEMP VIEW docs AS SELECT * FROM old.docs UNION ALL SELECT * FROM main.docs")
    db.row_factory = sqlite3.Row
    return db


def cells_of(db, where="1"):
    cells = {lang: collections.defaultdict(int) for lang in m.LANGS}
    for lang, domain, family, n in db.execute(
            f"SELECT language,domain,family,SUM(inputs) FROM docs WHERE {where} GROUP BY 1,2,3"):
        cells[lang][domain, family] = n
    return cells


def inventory(db):
    out = {}
    for label, source in (("anterior", "old.docs"), ("adiciones_r2", "main.docs"), ("actualizado", "docs")):
        out[label] = {
            "totals": list(db.execute(f"SELECT COUNT(*),SUM(content),SUM(inputs),SUM(targets),SUM(bytes) FROM {source}").fetchone()),
            "domain": [list(r) for r in db.execute(f"SELECT language,domain,COUNT(*),SUM(content),SUM(inputs),SUM(targets) FROM {source} GROUP BY 1,2 ORDER BY 1,2")],
            "groups": db.execute(f"SELECT COUNT(DISTINCT group_id) FROM {source}").fetchone()[0],
            "authors": db.execute(f"SELECT COUNT(DISTINCT author_key) FROM {source} WHERE author_key<>''").fetchone()[0],
        }
    keys = ("id", "fingerprint", "content_hash")
    new = {key: {r[0] for r in db.execute(f"SELECT {key} FROM main.docs")} for key in keys}
    for row in db.execute("SELECT id,fingerprint,content_hash FROM old.docs"):
        assert not any(row[n] in new[key] for n, key in enumerate(keys)), "addition repeats the union"
    return out


def new_quality(db):
    """P6.1 heuristic classes on a fixed sample of the additions (not a validated utility measure)."""
    strata = collections.defaultdict(list)
    for r in db.execute("SELECT id,language,domain,inputs FROM main.docs"):
        strata[r["language"], r["domain"]].append(
            (blake2b(r["id"].encode(), key=p6q.SAMPLE_SEED, digest_size=8).digest(), r["id"], r["inputs"]))
    out = []
    for (lang, domain), rows in sorted(strata.items()):
        classes, weight, flags = collections.Counter(), collections.Counter(), collections.Counter()
        for _, identity, inputs in sorted(rows)[:60]:
            text = (ROOT / r2.DATASET / "blobs" / identity).read_text("utf-8")
            score = p6q.metrics(text, domain)
            classes[score["class"]] += 1
            weight[score["class"]] += inputs
            flags.update(score["flags"])
        total = sum(weight.values())
        out.append({"language": lang, "domain": domain, "family": FAMILY, "universe_docs": len(rows),
                    "universe_inputs": sum(x[2] for x in rows), "n": sum(classes.values()),
                    "classes": dict(classes), "flags": dict(flags),
                    "input_share_estimate": {g: weight[g] / total for g in "ABC"}})
    return out


def quality_prior(cells, strata):
    old = json.loads((CONTROL / "p6/quality.json").read_text())["strata"]
    q = {lang: collections.defaultdict(float) for lang in m.LANGS}
    for row in [*old, *strata]:
        lang, cell = row["language"], (row["domain"], row["family"])
        w = row["input_share_estimate"]
        q[lang][cell] += (w["A"] - .75 * w["C"]) * row["universe_inputs"] / cells[lang][cell]
    return q


def limited_flow(cells, wanted, caps, rule="B", quality=None, add_supply=False, margin=0, empirical_limits=None):
    limits = {cell: min(LIMIT * n, (empirical_limits or {}).get(cell, LIMIT * n)) for cell, n in cells.items()}
    return BASE_FLOW(cells, wanted, caps, rule, quality, add_supply, margin, limits)


def limited_allocate(buckets, quotas, half):
    selected = {}
    for lang in m.LANGS:
        used = collections.Counter()
        selected[lang] = {}
        for cell, wanted in sorted(quotas[lang].items()):
            remaining = wanted
            for exposure in range(1, LIMIT + 1):
                if not remaining:
                    break
                for d in buckets[(lang, *cell)]:
                    prev = selected[lang].get(d.id)
                    if (prev[1] if prev else 0) != exposure - 1 or d.inputs > remaining:
                        continue
                    if d.author and used[d.author] + d.inputs > math.floor(m.AUTHOR_CAP * (half - m.TAIL)):
                        continue
                    selected[lang][d.id] = d, exposure
                    remaining -= d.inputs
                    if d.author:
                        used[d.author] += d.inputs
                    if not remaining:
                        break
    return selected


m.cell_flow = limited_flow
m.allocate = limited_allocate


def bound(cells, caps, k):
    flat = {(lang, d, f): n for lang in m.LANGS for (d, f), n in cells[lang].items()}
    return m.wp0.solve(flat, Q(1, 2), domain_caps=caps, source_cap=m.FAMILY_CAP, exposures=k)


def attempt(total, caps, cells, q, buckets):
    m.CAPS["D"] = caps
    return m.suggest("D", total, cells, q, buckets)


def main(scope):
    global LIMIT
    started = time.time()
    merged = build_index()
    db = union()
    inv = inventory(db)
    cells = cells_of(db)
    previous = cells_of(db, "origin<>'adiciones_r2'")
    strata = new_quality(db)
    q = quality_prior(cells, strata)
    buckets, _ = m.load_groups(db)
    original = dict(m.CAPS["D"])
    result = {"inventory": inv, "authors_merged": dict(merged), "new_quality": strata, "variants": {}}
    for name, share in VARIANTS.items():
        caps = dict(original, encyclopedia=share)
        block = {"bounds": {}, "previous_bounds": {}, "budgets": [], "maximum_verified": {}}
        for k in EXPOSURES:
            LIMIT = k
            data = bound(cells, caps, k)
            block["bounds"][k] = {"total": int(data["total"]), "bottlenecks": data["bottlenecks"]}
            block["previous_bounds"][k] = int(bound(previous, caps, k)["total"])
            ceiling = int(data["total"])
            for margin in (65536, 262144, 1048576, 4194304, 16000000, 40000000):
                try:
                    metrics, witness = attempt((ceiling - margin) // 2 * 2, caps, cells, q, buckets)
                except (ValueError, AssertionError) as error:
                    print(name, k, "margen", margin, str(error)[:90], flush=True)
                    continue
                block["maximum_verified"][k] = metrics
                m.save_witness(witness, ROOT / f"witness-{name}-x{k}-max.tsv.gz")
                break
            print(name, k, "cota", ceiling, "max verificado",
                  block["maximum_verified"].get(k, {}).get("overall", {}).get("inputs_processed"),
                  f"{time.time()-started:.0f}s", flush=True)
        for wanted in m.BUDGETS:
            case = {"requested": wanted, "exposures": {}}
            for k in EXPOSURES:
                LIMIT = k
                item = {"continuous_bound": block["bounds"][k]["total"],
                        "feasible_continuous": wanted <= block["bounds"][k]["total"]}
                shortfall = {}
                for lang in m.LANGS:
                    # Minimum new unique input if every new document could be used k times.
                    saved, LIMIT = LIMIT, k
                    sent, _, addition = BASE_FLOW(cells[lang], wanted // 2, caps, add_supply=True,
                                                  empirical_limits={c: k * n for c, n in cells[lang].items()})
                    assert sent == wanted // 2
                    shortfall[lang] = {"processed_new": addition,
                                       "unique_input_minimum": math.ceil(sum(addition.values()) / k)}
                item["residual_deficit"] = shortfall
                if item["feasible_continuous"]:
                    try:
                        metrics, witness = attempt(wanted, caps, cells, q, buckets)
                        got = metrics["overall"]["inputs_processed"]
                        item["witness"] = metrics
                        item["witness_shortfall"] = wanted - got
                        m.save_witness(witness, ROOT / f"witness-{name}-x{k}-{wanted//1_000_000}m.tsv.gz")
                    except (ValueError, AssertionError) as error:
                        item["witness_error"] = str(error)
                case["exposures"][k] = item
                w = item.get("witness", {}).get("overall", {}).get("inputs_processed")
                print(name, wanted // 1_000_000, "x", k, "cota" if item["feasible_continuous"] else "inviable",
                      w, item.get("witness_error", "")[:80],
                      {l: v["unique_input_minimum"] for l, v in shortfall.items()}, flush=True)
            block["budgets"].append(case)
        result["variants"][name] = block
    m.CAPS["D"] = original
    with (ROOT / "mixtures-r2.json").open("w", encoding="utf-8") as out:
        json.dump(result, out, ensure_ascii=False, indent=1, default=m.wp0.serialize)
    for label in ("anterior", "adiciones_r2", "actualizado"):
        print(label, inv[label]["totals"], inv[label]["groups"], inv[label]["authors"])
    for row in inv["actualizado"]["domain"]:
        print(row)
    print("calidad", [(s["domain"], s["n"], s["classes"], s["flags"]) for s in strata], dict(merged))
    print("segundos", round(time.time() - started))


if __name__ == "__main__":
    main(sys.argv[1:])
