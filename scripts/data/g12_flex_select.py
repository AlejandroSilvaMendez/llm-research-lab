"""Balanced selection and evidence for the issue 13 corpus policy."""

from collections import Counter, defaultdict

from g12r_select import LANGS, conservative, journal_key, rank

WIKI = "encyclopedia"


def raw_tokens(candidate):
    return (candidate * 1000 + 893) // 894


def pick(rows, limit, used, key, token_cap=None):
    selected = []
    amount = 0
    seen = set()
    for row in rows:
        n = row["tokens"]
        if row["id"] in used or n > limit - amount:
            continue
        if row["source"] == "procedural" and n > key["remaining_procedural"]:
            continue
        selected.append(row)
        seen.add(row["group_id"])
        used.add(row["id"])
        amount += n
        if row["source"] == "procedural":
            key["remaining_procedural"] -= n
        if token_cap and amount >= token_cap[0] and len(seen) >= token_cap[1]:
            break
    return selected, amount


def selected_language(cells, budget, settings, language, old_policy):
    if not budget:
        return []
    used = set()
    key = {"remaining_procedural": old_policy["diversity"]["procedural_max_per_language"]}
    preferred = old_policy["quotas"][language]
    bins = {
        name: sorted(items, key=lambda row: (row["group_id"], rank(row, settings["seed"])))
        for name, items in cells.items()
        if name != WIKI
    }
    wiki = sorted(cells.get(WIKI, []), key=lambda row: rank(row, settings["seed"]))
    science_tokens = raw_tokens(settings["substantial_tokens"])
    minimum = (science_tokens, settings["substantial_groups"])
    result = []
    remaining = budget
    nonwiki = 0
    # Only choose a domain as substantial when both its group and token inventory support it.
    for name in sorted(bins, key=lambda n: (-preferred[n], n)):
        pool = bins[name]
        if (
            sum(x["tokens"] for x in pool) < minimum[0]
            or len({x["group_id"] for x in pool}) < minimum[1]
        ):
            continue
        one_per_group = {}
        for row in pool:
            one_per_group.setdefault(row["group_id"], row)
        first_groups = sorted(one_per_group.values(), key=lambda row: rank(row, settings["seed"]))
        order = first_groups[: minimum[1]] + sorted(
            pool, key=lambda row: rank(row, settings["seed"])
        )
        part, amount = pick(
            order,
            min(remaining, science_tokens + max(x["tokens"] for x in pool)),
            used,
            key,
            minimum,
        )
        remaining -= amount
        nonwiki += amount
        result.extend(part)
    wiki_stock = sum(row["tokens"] for row in wiki)
    goal_nonwiki = max(
        (budget * 2 + 4) // 5,
        budget - wiki_stock,
        budget * (75_000_000 - preferred[WIKI]) // 75_000_000,
    )
    for name in sorted(bins, key=lambda n: (-preferred[n], n)):
        if nonwiki >= goal_nonwiki or not remaining:
            break
        pool = sorted(bins[name], key=lambda row: rank(row, settings["seed"]))
        cap = min(remaining, goal_nonwiki - nonwiki)
        part, amount = pick(pool, cap, used, key)
        remaining -= amount
        nonwiki += amount
        result.extend(part)
    part, amount = pick(wiki, min(remaining, nonwiki * 3 // 2), used, key)
    remaining -= amount
    result.extend(part)
    for pool in bins.values():
        if not remaining:
            break
        part, amount = pick(pool, remaining, used, key)
        remaining -= amount
        nonwiki += amount
        result.extend(part)
    part, _ = pick(
        wiki,
        min(remaining, nonwiki * 3 // 2 - sum(r["tokens"] for r in result if r["domain"] == WIKI)),
        used,
        key,
    )
    return result + part


def evaluate(catalog, settings, policy):
    cells = defaultdict(lambda: defaultdict(list))
    stock = defaultdict(Counter)
    holding = defaultdict(lambda: {"groups": set(), "bytes": 0})
    held_domains = defaultdict(lambda: {"groups": set(), "bytes": 0})
    for row in catalog.db.execute(
        "SELECT id,split,language,domain,tokens,bytes,group_id,source,author,journal"
        " FROM documents WHERE split IN ('train','validation','blind') ORDER BY id"
    ):
        split, lang, domain = (row[k] for k in ("split", "language", "domain"))
        if split == "train":
            cells[lang][domain].append(row)
            stock[lang][domain] += row["tokens"]
        else:
            for bucket in (holding[split, lang], held_domains[split, lang, domain]):
                bucket["groups"].add(row["group_id"])
                bucket["bytes"] += row["bytes"]
    caps = {}
    for lang in LANGS:
        other = sum(stock[lang].values()) - stock[lang][WIKI]
        caps[lang] = other + min(stock[lang][WIKI], other * 3 // 2)
    # A small headroom accounts for indivisible documents at the target.
    cap = min(*caps.values(), raw_tokens(settings["target"] // 2) + 100_000)
    fitted = {lang: selected_language(cells[lang], cap, settings, lang, policy) for lang in LANGS}
    totals = {lang: sum(r["tokens"] for r in fitted[lang]) for lang in LANGS}
    if abs(totals["en"] - totals["es"]) * 100 > sum(totals.values()):
        cap = min(totals.values())
        fitted = {
            lang: selected_language(cells[lang], cap, settings, lang, policy) for lang in LANGS
        }
        totals = {lang: sum(r["tokens"] for r in fitted[lang]) for lang in LANGS}
    selected = set()
    domain_stat = {}
    mix = {}
    gates = []
    protected = {}
    for lang in LANGS:
        d = Counter()
        groups = defaultdict(set)
        indicator = {key: Counter() for key in ("source", "author", "work", "journal")}
        for r in fitted[lang]:
            selected.add(r["id"])
            n = r["tokens"]
            d[r["domain"]] += n
            groups[r["domain"]].add(r["group_id"])
            indicator["source"][r["source"]] += n
            if r["author"]:
                indicator["author"][r["author"]] += n
            indicator["work"][r["group_id"]] += n
            if r["domain"] == "science" and r["journal"]:
                indicator["journal"][journal_key(r["journal"])] += n
        mix[lang] = {
            "domains": dict(d),
            "stock": dict(stock[lang]),
            "by_source": dict(indicator["source"]),
            "top_author_tokens": max(indicator["author"].values(), default=0),
            "top_work_tokens": max(indicator["work"].values(), default=0),
            "science_by_journal": dict(indicator["journal"]),
        }
        domain_stat[lang] = {k: len(groups[k]) for k in policy["quotas"][lang]}
        if (
            sum(
                conservative(v) >= settings["substantial_tokens"]
                and len(groups[k]) >= settings["substantial_groups"]
                for k, v in d.items()
            )
            < 3
        ):
            gates.append(f"substantial_domains:{lang}")
        if d[WIKI] * 5 > totals[lang] * 3:
            gates.append(f"encyclopedia_ceiling:{lang}")
        for part in ("validation", "blind"):
            available = []
            by_domain = {}
            for domain in policy["quotas"][lang]:
                row = held_domains[part, lang, domain]
                by_domain[domain] = {"bytes": row["bytes"], "groups": len(row["groups"])}
                if (
                    row["bytes"] >= settings["holdout_domain_bytes"]
                    and len(row["groups"]) >= settings["holdout_domain_groups"]
                ):
                    available.append(domain)
            row = holding[part, lang]
            protected[f"{part}:{lang}"] = {
                "bytes": row["bytes"],
                "groups": len(row["groups"]),
                "domains": by_domain,
                "not_evaluable": sorted(set(by_domain) - set(available)),
            }
            if (
                row["bytes"] < settings["holdout_bytes"]
                or len(row["groups"]) < settings["holdout_groups"]
                or len(available) < settings["holdout_domains"]
            ):
                gates.append(f"{part}:{lang}")
    if not sum(totals.values()) or abs(totals["en"] - totals["es"]) * 100 > sum(totals.values()):
        gates.append("bilingual_parity")
    return {
        "selected": selected,
        "selected_tokens": totals,
        "conservative_tokens": {k: conservative(v) for k, v in totals.items()},
        "stock_capacity_bpe8192": caps,
        "mix": mix,
        "train_groups_by_domain": domain_stat,
        "holdout": protected,
        "gates": gates,
    }
