"""Deterministic TRAIN selection and blind/validation gates for adaptive acquisition."""

from collections import Counter, defaultdict
from fractions import Fraction

from g11_transfer import digest

LANGS = ("en", "es")


def target_plan(policy, percent):
    return {
        (lang, domain): quota * percent // 100
        for lang, domains in policy["quotas"].items()
        for domain, quota in domains.items()
    }


def conservative(tokens):
    return tokens * 894 // 1000


def readable_cell(row):
    return row["language"], row["domain"]


def rank(row, salt):
    return digest(f"{salt}|{row['id']}".encode())


def balanced_train(rows, targets, salt):
    bins = defaultdict(list)
    for row in rows:
        bins[readable_cell(row)].append(row)
    chosen = {lang: [] for lang in LANGS}
    raw = Counter()
    excess = Counter()
    for cell, quota in sorted(targets.items()):
        lang = cell[0]
        ordered = sorted(bins[cell], key=lambda r: rank(r, salt))
        if not quota:
            continue
        filled = 0
        for row in ordered:
            if conservative(filled) >= quota:
                break
            chosen[lang].append(row)
            filled += row["tokens"]
        raw[lang] += filled
        excess[cell] = filled

    # Search across removals only on the oversupplied language. Never change any split.
    high, low = sorted(LANGS, key=lambda lang: (-raw[lang], lang))
    priority = sorted(
        chosen[high],
        key=lambda row: (
            -conservative(excess[readable_cell(row)]) / targets[readable_cell(row)],
            rank(row, salt),
        ),
    )
    difference = raw[high] - raw[low]
    if difference <= sum(raw.values()) * 0.005:
        return [row for lane in LANGS for row in chosen[lane]]
    omitted = set()
    for row in priority:
        if row["tokens"] <= difference:
            omitted.add(row["id"])
            difference -= row["tokens"]
    best = min(
        (row for row in priority if row["id"] not in omitted),
        key=lambda row: (abs(difference - row["tokens"]), rank(row, salt)),
        default=None,
    )
    if best is not None and abs(difference - best["tokens"]) < difference:
        omitted.add(best["id"])
    return [row for lang in LANGS for row in chosen[lang] if row["id"] not in omitted]


def journal_key(value):
    label = (value or "").casefold().replace(" ", "-")
    return {"ciemar": "0185-3880", "recit": "2594-1925"}.get(label, label)


def limited_journal_capacity(catalog, registry, state, cells, concentration):
    """Prove infeasibility using unlimited capacity for every still eligible journal."""
    cap = Fraction(str(concentration))
    stock = defaultdict(Counter)
    for lang, journal, tokens in catalog.db.execute(
        "SELECT language,journal,sum(tokens) FROM documents"
        " WHERE domain='science' AND split='train' GROUP BY language,journal"
    ):
        stock[lang][journal_key(journal)] += tokens
    blocked = []
    for item in cells:
        if item["domain"] != "science":
            continue
        lang = item["language"]
        active = [
            lane
            for lane in registry
            if lane["domain"] == "science"
            and lane["language"] == lang
            and not state[lane["id"]]["closed"]
        ]
        labels = {journal_key(lane.get("issn") or lane.get("journal")) for lane in active}
        if "" in labels:
            continue  # An eligible catalog can still introduce journals of unknown identity.
        outside_fraction = 1 - cap * len(labels)
        if outside_fraction <= 0:
            continue
        target_raw = (item["target"] * 1000 + 893) // 894
        minimum_outside = -(
            -(target_raw * outside_fraction.numerator) // outside_fraction.denominator
        )
        outside = sum(tokens for journal, tokens in stock[lang].items() if journal not in labels)
        if outside < minimum_outside:
            blocked.append(
                {
                    "cell": f"{lang}:science",
                    "active_journals": sorted(labels),
                    "journal_share_ceiling": float(cap),
                    "minimum_other_journals_bpe8192": minimum_outside,
                    "stock_other_journals_bpe8192": outside,
                }
            )
    return blocked


def summary(rows):
    counts = Counter()
    groups = defaultdict(set)
    sources = Counter()
    authors = Counter()
    works = Counter()
    journals = Counter()
    regions = defaultdict(set)
    eras = defaultdict(set)
    for row in rows:
        lang, domain = cell = readable_cell(row)
        n = row["tokens"]
        counts[cell] += n
        groups[cell].add(row["group_id"])
        sources[row["source"]] += n
        works[lang, row["group_id"]] += n
        # Collaborative Wikimedia attributions are per work; the host is not one author.
        author = row["author"]
        if not author and row["source"] not in {
            "wikipedia",
            "en.wikibooks.org",
            "es.wikibooks.org",
        }:
            author = row["source"]
        if author:
            authors[lang, author] += n
        if row["journal"]:
            journals[lang, journal_key(row["journal"])] += n
        if row["region"] and row["region"] not in {"project", "multiregional"}:
            regions[lang].add(row["region"])
        if row["era"] and row["era"].strip("0"):
            eras[lang].add(row["era"][:3])
    return counts, groups, sources, authors, works, journals, regions, eras


def exhausted_cells(registry, state, report):
    available = {
        (lane["language"], lane["domain"]) for lane in registry if not state[lane["id"]]["closed"]
    }
    return [
        f"{item['language']}:{item['domain']}"
        for item in report["cells"]
        if (item["language"], item["domain"]) not in available
        and conservative(item["stock_train_bpe8192"]) < item["target"]
    ]


def project_acquisition(cells, baseline, stats, minimum_pages):
    """Optimistic additional charge at 115% of measured productive-page efficiency."""
    forecast = {}
    for item in cells:
        target = item["target"]
        cell = (item["language"], item["domain"])
        stock = item["stock_train_bpe8192"]
        gap = max(0, (target * 1000 + 893) // 894 - stock)
        if not gap:
            continue
        pages, productive_charge = stats.get(cell, (0, 0))
        gain = stock - baseline.get(cell, 0)
        if pages < minimum_pages or gain <= 0 or productive_charge <= 0:
            return None
        denom = gain * 115
        forecast[":".join(cell)] = (productive_charge * gap * 100 + denom - 1) // denom
    return forecast or None


def evaluate(catalog, policy, settings, milestone):
    sql = """
      SELECT id,split,language,domain,tokens,bytes,group_id,source,author,region,era,journal
        FROM documents
       WHERE split IN ('train','validation','blind') ORDER BY id
    """
    rows = list(catalog.db.execute(sql))
    stock = [row for row in rows if row["split"] == "train"]
    targets = target_plan(policy, milestone["percent"])
    fitted = balanced_train(stock, targets, settings["new_group_assignment_seed"])
    stocks = summary(stock)[0]
    counts, groups, sources, authors, works, journals, regions, eras = summary(fitted)
    held_groups = defaultdict(set)
    held_bytes = Counter()
    splits = defaultdict(Counter)
    selected = {x["id"] for x in fitted}
    for row in rows:
        split = row["split"]
        if split == "train" and row["id"] not in selected:
            split = "surplus_train"
        splits[split]["documents"] += 1
        splits[split]["bytes"] += row["bytes"]
        if split in {"validation", "blind"}:
            key = split, *readable_cell(row)
            held_groups[key].add(row["group_id"])
            held_bytes[key] += row["bytes"]

    gates = []
    demand = {}
    cells = []
    planned = settings["holdout"]
    diversity = policy["diversity"]
    for (lang, domain), target in sorted(targets.items()):
        cell = lang, domain
        unmet = max(0, target - conservative(counts[cell]))
        if unmet:
            gates.append(f"quota:{lang}:{domain}")
        if len(groups[cell]) < diversity["min_groups_per_cell"]:
            gates.append(f"groups:{lang}:{domain}")
        for part in ("validation", "blind"):
            key = part, lang, domain
            if (
                len(held_groups[key]) < planned["min_groups_per_language_domain"]
                or held_bytes[key] < planned["min_bytes_per_language_domain"]
            ):
                gates.append(f"{part}:{lang}:{domain}")
        # Stock deficits drive acquisition, avoiding unwanted English prose overproduction.
        need = max(0, target - conservative(stocks[cell])) / target
        fit_need = unmet / target
        if any(g.endswith(f":{lang}:{domain}") for g in gates):
            demand[cell] = max(need, fit_need * 0.25, 0.04)
        cells.append(
            {
                "language": lang,
                "domain": domain,
                "target": target,
                "stock_train_bpe8192": stocks[cell],
                "selected_train_bpe8192": counts[cell],
                "candidate_low": conservative(counts[cell]),
                "deficit": unmet,
                "selected_groups": len(groups[cell]),
                "validation_groups": len(held_groups["validation", lang, domain]),
                "blind_groups": len(held_groups["blind", lang, domain]),
                "validation_bytes": held_bytes["validation", lang, domain],
                "blind_bytes": held_bytes["blind", lang, domain],
            }
        )
    totals = {
        lang: sum(n for (language, _), n in counts.items() if language == lang) for lang in LANGS
    }
    overall = sum(totals.values())
    if (
        not overall
        or abs(totals["en"] - totals["es"])
        > overall * diversity["max_language_difference_fraction"]
    ):
        gates.append("bilingual_parity")
    if any(n > overall * diversity["source_max"] for n in sources.values()):
        gates.append("source_concentration")
    for lang in LANGS:
        if counts[lang, "encyclopedia"] > totals[lang] * diversity["encyclopedia_per_language_max"]:
            gates.append(f"encyclopedia_concentration:{lang}")
        for label, dimensions, denominator, threshold in (
            ("work", works, totals[lang], diversity["work_per_language_max"]),
            ("author", authors, totals[lang], diversity["author_per_language_max"]),
            (
                "journal",
                journals,
                counts[lang, "science"],
                diversity["science_journal_per_language_max"],
            ),
        ):
            if any(
                language == lang and n > denominator * threshold
                for (language, _), n in dimensions.items()
            ):
                gates.append(f"{label}_concentration:{lang}")
                if label == "journal":
                    demand[lang, "science"] = max(demand.get((lang, "science"), 0), 0.20)
                elif label in {"work", "author"}:
                    for domain in ("prose", "education", "mathematics"):
                        demand[lang, domain] = max(demand.get((lang, domain), 0), 0.07)
        if sum(language == lang for language, _journal in journals) < 2:
            gates.append(f"journal_diversity:{lang}")
            demand[lang, "science"] = max(demand.get((lang, "science"), 0), 0.20)
        if len(regions[lang]) < 2 or len(eras[lang]) < 2:
            gates.append(f"region_or_epoch_coverage:{lang}")
            for domain in ("prose", "science", "government"):
                demand[lang, domain] = max(demand.get((lang, domain), 0), 0.08)
    if "source_concentration" in gates:
        for cell in targets:
            if cell[1] != "prose":
                demand[cell] = max(demand.get(cell, 0), 0.08)
    fitted_procedural = Counter()
    for x in fitted:
        if x["source"] == "procedural":
            fitted_procedural[x["language"]] += x["tokens"]
    if any(n > diversity["procedural_max_per_language"] for n in fitted_procedural.values()):
        gates.append("procedural_cap")
    return {
        "cells": cells,
        "gates": sorted(gates),
        "demand": demand,
        "selected": selected,
        "selected_tokens": totals,
        "selected_source_bpe8192": dict(sources),
        "split_sizes": {k: dict(v) for k, v in splits.items()},
        "selected_regions": {k: sorted(v) for k, v in regions.items()},
        "selected_decades": {k: sorted(v) for k, v in eras.items()},
    }
