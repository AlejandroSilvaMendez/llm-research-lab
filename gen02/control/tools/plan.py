"""Group holdout, WP0-B ceiling and a deterministic whole-document exposure plan."""

import collections
import hashlib
import json
import sqlite3
import urllib.parse
from fractions import Fraction
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

from llm_lab.data.v2.g12_catalog import canonical, jaccard, unpack
from llm_lab.data.v2.sampling_plan import Document, interleave

BASE = Path.home() / "llm-lab-control"
WORK = BASE / "work"
OUT = BASE / "records"
HOLDOUT_SEED = "DATASET-0003/control-holdout/v1"
PLAN_SEED = b"DATASET-0003/control-exposure-plan/v1"
GEN01_INPUT = 432_606_618
CONTEXT = 512
LANGS = ("en", "es")
FAMILY_CAP = Fraction(3, 5)
MAX_EXPOSURES = 4
# The last incomplete optimizer step is never read: at most 8 fragments of 512 tokens.
TAIL_MARGIN = 8 * CONTEXT


def load_optimizer():
    spec = spec_from_file_location("optimizer", WORK / "extra/wp0/optimizer.py")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fragments(tokens):
    return -(-(tokens + 1) // (CONTEXT - 1))


def input_tokens(tokens):
    """BOS + content + EOS, plus the token shared by consecutive fragments."""
    return tokens + 1 + fragments(tokens)


def book_name(url):
    path = urllib.parse.unquote(urllib.parse.urlsplit(url).path)
    return path.removeprefix("/wiki/").split("/")[0].replace("_", " ").casefold()


def holdout_split(group):
    bucket = int(hashlib.sha256(f"{HOLDOUT_SEED}|{group}".encode()).hexdigest()[:16], 16) % 100
    return "validation" if bucket < 2 else "test_reserved" if bucket < 4 else "train"


def assign_holdout(docs, db):
    by_group = collections.defaultdict(list)
    for d in docs:
        by_group[d["group"]].append(d)
    previous_books = set()
    for d in docs:
        if d["gen01"] and d["source"].endswith(".wikibooks.org"):
            (info,) = db.execute("SELECT info FROM documents WHERE id=?", (d["id"],)).fetchone()
            info = json.loads(info)
            for key in info["aliases"]:
                if key.startswith("wikibook:"):
                    previous_books.add(tuple(key.split(":", 2)[1:]))
            if "/wiki/" in info.get("attribution", ""):
                host = urllib.parse.urlsplit(info["attribution"]).hostname
                previous_books.add((host, book_name(info["attribution"])))
    split_of = {}
    separable = 0
    for group, members in by_group.items():
        books = {tuple(d["book"].split(":", 2)[1:]) for d in members if d["book"]}
        independent = (
            all(d["source"] == "wikibooks-dump" and not d["gen01"] for d in members)
            and not books & previous_books
        )
        separable += independent
        split_of[group] = holdout_split(group) if independent else "train"
    return split_of, {"separable_groups": separable, "books_seen_by_gen01": len(previous_books)}


def holdout_leakage(docs, split_of, db, threshold):
    held = {d["id"]: split_of[d["group"]] for d in docs if split_of[d["group"]] != "train"}
    train = {d["id"] for d in docs if split_of[d["group"]] == "train"}
    wanted = collections.defaultdict(list)
    for band, identity in db.execute("SELECT band, document_id FROM bands"):
        if identity in held:
            wanted[band].append(identity)
    pairs = set()
    for band, identity in db.execute("SELECT band, document_id FROM bands"):
        if identity in train and band in wanted:
            pairs.update((identity, other) for other in wanted[band])

    def shingles(identity):
        return unpack(
            db.execute("SELECT shingles FROM documents WHERE id=?", (identity,)).fetchone()[0]
        )

    near = {a for a, b in pairs if jaccard(shingles(a), shingles(b)) >= threshold}
    return near, len(pairs)


def allocate(cells, total, caps):
    """Min-cost flow for one language: most unique tokens first, then non-encyclopedic text."""
    edges = []
    graph = collections.defaultdict(list)

    def add(u, v, capacity, cost, label=None):
        graph[u].append(len(edges))
        edges.append([u, v, capacity, cost, label])
        graph[v].append(len(edges))
        edges.append([v, u, 0, -cost, None])

    for domain in sorted({d for d, _ in cells}):
        add("s", ("d", domain), int(caps[domain] * total), 0)
    for (domain, family), unique in sorted(cells.items()):
        first = 1 if domain == "encyclopedia" else 0
        add(("d", domain), ("f", family), unique, first, (domain, family))
        # Any slack below the ceiling falls on the largest repeated cell, whose documents are
        # small enough to meet a partial target.
        repeat = 1001 if (domain, family) == ("education", "Wikibooks") else 1000
        add(("d", domain), ("f", family), (MAX_EXPOSURES - 1) * unique, repeat, (domain, family))
    for family in sorted({f for _, f in cells}):
        add(("f", family), "t", int(FAMILY_CAP * total), 0)
    flow = 0
    while flow < total:
        best, via = {"s": 0}, {}
        changed = True
        while changed:
            changed = False
            for node in list(best):
                for i in graph[node]:
                    _, v, capacity, cost, _ = edges[i]
                    if capacity > 0 and best[node] + cost < best.get(v, 10**9):
                        best[v], via[v], changed = best[node] + cost, i, True
        if "t" not in best:
            break
        path, node = [], "t"
        while node != "s":
            path.append(via[node])
            node = edges[via[node]][0]
        step = min(total - flow, *(edges[i][2] for i in path))
        for i in path:
            edges[i][2] -= step
            edges[i ^ 1][2] += step
        flow += step
    result = collections.Counter()
    for i in range(0, len(edges), 2):
        if edges[i][4]:
            result[edges[i][4]] += edges[i ^ 1][2]
    return flow, dict(result)


def realize(documents, targets):
    rows = []
    for cell, doc in interleave(documents, targets, PLAN_SEED):
        rows.append((cell, doc))
    return rows


def totals_of(rows):
    by_cell = collections.Counter()
    for cell, doc in rows:
        by_cell[cell] += doc.tokens
    return by_cell


def violations(by_cell, caps):
    found = []
    for lang in LANGS:
        mine = {tuple(c.split("|")[1:]): n for c, n in by_cell.items() if c.startswith(lang)}
        whole = sum(mine.values())
        for domain, cap in caps.items():
            used = sum(n for (d, _), n in mine.items() if d == domain)
            if used > cap * whole - TAIL_MARGIN:
                found.append((lang, "domain", domain, used - cap * whole + TAIL_MARGIN))
        for family in {f for _, f in mine}:
            used = sum(n for (_, f), n in mine.items() if f == family)
            if used > FAMILY_CAP * whole - TAIL_MARGIN:
                found.append((lang, "family", family, used - FAMILY_CAP * whole + TAIL_MARGIN))
    return found


def main():
    optimizer = load_optimizer()
    caps = optimizer.DOMAINS
    docs = [json.loads(x) for x in (OUT / "candidates.jsonl").read_text("utf-8").splitlines()]
    docs = [d for d in docs if not d["quality"]]
    db = sqlite3.connect(f"file:{WORK / 'catalog.sqlite'}?mode=ro", uri=True)
    policy = json.loads((WORK / "extra/config/gen01-g12-policy.json").read_text())
    split_of, holdout_info = assign_holdout(docs, db)
    near, pairs = holdout_leakage(docs, split_of, db, policy["lsh"]["threshold"])
    held = {"validation": [], "test_reserved": []}
    train = []
    for d in docs:
        split = split_of[d["group"]]
        if split == "train":
            if d["id"] not in near:
                train.append(d)
        else:
            held[split].append(d)
    held_fingerprints = {d["content"] for part in held.values() for d in part}
    if held_fingerprints & {d["content"] for d in train}:
        raise SystemExit("BLOCKED: identical content across new splits")

    inventory = {"content": collections.Counter(), "input": collections.Counter()}
    documents = collections.defaultdict(list)
    meta = {}
    for d in train:
        family = optimizer.FAMILIES[d["source"]]
        key = (d["language"], d["domain"], family)
        inventory["content"][key] += d["tokens"]
        inventory["input"][key] += input_tokens(d["tokens"])
        cell = "|".join(key)
        # The sampling unit is the whole document; all its fragments travel together.
        documents[cell].append(
            Document(d["id"], tuple(range(fragments(d["tokens"]))), input_tokens(d["tokens"]))
        )
        meta[d["id"]] = d
    ceilings = {}
    for unit, cells in inventory.items():
        solved = optimizer.solve(
            dict(cells), Fraction(1, 2), domain_caps=caps, source_cap=FAMILY_CAP,
            exposures=MAX_EXPOSURES,
        )
        ceilings[unit] = {
            "total": int(solved["total"]), "bottlenecks": solved["bottlenecks"],
            "unique_at_one_exposure": int(solved["unique_at_one_exposure"]),
            "languages": {
                lang: {
                    "ceiling": int(v["language_ceiling"]),
                    "cut": v["certificate"]["edges"],
                }
                for lang, v in solved["languages"].items()
            },
        }
    budget = min(GEN01_INPUT, ceilings["input"]["total"])
    per_language = budget // 2
    wanted = {lang: per_language for lang in LANGS}
    balancing = []
    for _ in range(12):
        targets = {}
        for lang in LANGS:
            cells = {(d, f): n for (x, d, f), n in inventory["input"].items() if x == lang}
            flow, allocation = allocate(cells, wanted[lang], caps)
            if wanted[lang] - flow > 64:
                raise SystemExit(f"BLOCKED: allocation for {lang} short by {wanted[lang] - flow}")
            for (domain, family), value in allocation.items():
                targets[f"{lang}|{domain}|{family}"] = value
        cells = {c: documents[c] for c in targets}
        attempts = []
        for _ in range(40):
            rows = realize(cells, targets)
            by_cell = totals_of(rows)
            found = violations(by_cell, caps)
            attempts.append(len(found))
            if not found:
                break
            # Whole documents leave a language slightly short; lower the capped cells to match.
            for lang, kind, name, excess in found:
                index = 1 if kind == "domain" else 2
                members = [
                    c for c in targets
                    if c.startswith(lang) and c.split("|")[index] == name and targets[c]
                ]
                largest = max(members, key=lambda c: (targets[c], c))
                targets[largest] = max(0, by_cell[largest] - int(excess) - 2000)
        else:
            raise SystemExit(f"BLOCKED: caps cannot be met with whole documents: {found}")
        realized = {
            lang: sum(n for c, n in by_cell.items() if c.startswith(lang)) for lang in LANGS
        }
        difference = realized["en"] - realized["es"]
        balancing.append({"wanted": dict(wanted), "realized": realized})
        if abs(difference) <= TAIL_MARGIN:
            break
        larger = "en" if difference > 0 else "es"
        wanted[larger] -= abs(difference)
    else:
        raise SystemExit(f"BLOCKED: languages cannot be balanced: {balancing[-1]}")

    exposure = collections.Counter()
    plan_digest = hashlib.sha256()
    with (OUT / "plan-rows.tsv").open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(
            "row\tdocument\texposure\tlanguage\tdomain\tfamily\tgroup\tcontent\tinput\tfragments\n"
        )
        for number, (cell, doc) in enumerate(rows):
            exposure[doc.key] += 1
            d = meta[doc.key]
            lang, domain, family = cell.split("|")
            line = "\t".join(map(str, (
                number, doc.key, exposure[doc.key], lang, domain, family, d["group"],
                d["tokens"], doc.tokens, len(doc.fragments))))
            plan_digest.update(line.encode() + b"\n")
            stream.write(line + "\n")
    if max(exposure.values()) > MAX_EXPOSURES:
        raise SystemExit("BLOCKED: exposure limit exceeded")

    summary_cells = []
    for cell in sorted(targets):
        mine = [doc for c, doc in rows if c == cell] if targets[cell] else []
        used = collections.Counter(doc.key for doc in mine)
        lang, domain, family = cell.split("|")
        available = inventory["input"][lang, domain, family]
        summary_cells.append({
            "language": lang, "domain": domain, "family": family,
            "available_unique_input": available,
            "target_input": targets[cell], "planned_input": sum(doc.tokens for doc in mine),
            "planned_content": sum(meta[doc.key]["tokens"] for doc in mine),
            "unique_input": sum(meta_input for meta_input in
                                (input_tokens(meta[k]["tokens"]) for k in used)),
            "unique_content": sum(meta[k]["tokens"] for k in used),
            "documents": len(used), "rows": len(mine),
            "documents_by_exposures": dict(sorted(collections.Counter(used.values()).items())),
        })

    concentration = {}
    for lang in LANGS:
        groups, books, authors = (collections.Counter() for _ in range(3))
        whole = 0
        for cell, doc in rows:
            if not cell.startswith(lang):
                continue
            d = meta[doc.key]
            whole += doc.tokens
            groups[d["group"]] += doc.tokens
            if d["book"]:
                books[d["book"]] += doc.tokens
            if d["author"] and d["author"] != "Wikibooks contributors by history":
                authors[d["author"]] += doc.tokens
        concentration[lang] = {
            name: {
                "distinct": len(c),
                "top": [[k[:90], round(n / whole, 5)] for k, n in c.most_common(5)],
                "over_3_percent": sum(n > 0.03 * whole for n in c.values()),
            }
            for name, c in (("group", groups), ("book", books), ("author", authors))
        }

    held_report = {}
    for split, part in held.items():
        cells_held = collections.defaultdict(collections.Counter)
        for d in part:
            c = cells_held[d["language"]]
            c["documents"] += 1
            c["content_tokens"] += d["tokens"]
            c["targets"] += d["tokens"] + 1
        books = collections.Counter()
        for d in part:
            books[d["book"]] += d["tokens"]
        held_report[split] = {
            "languages": {k: dict(v) for k, v in cells_held.items()},
            "groups": len({d["group"] for d in part}),
            "largest_books": [[k, n] for k, n in books.most_common(4)],
        }
        (OUT / f"{split}-ids.tsv").write_text(
            "".join(f"{d['id']}\t{d['group']}\t{d['content']}\t{d['language']}\n"
                    for d in sorted(part, key=lambda x: x["id"])), "utf-8")

    language = {
        lang: sum(c["planned_input"] for c in summary_cells if c["language"] == lang)
        for lang in LANGS
    }
    total = sum(language.values())
    content = sum(c["planned_content"] for c in summary_cells)
    report = {
        "holdout": {**holdout_info, "seed": HOLDOUT_SEED, "candidate_pairs": pairs,
                    "train_near_duplicates_removed": len(near), **held_report},
        "ceilings": ceilings,
        "gen01_input_budget": GEN01_INPUT,
        "requested_input": budget,
        "adjustment_rounds": attempts,
        "language_balancing": balancing,
        "planned": {
            "input_tokens": total, "content_tokens": content,
            "targets": content + len(rows), "rows": len(rows),
            "unique_documents": len(exposure),
            "unique_input": sum(c["unique_input"] for c in summary_cells),
            "unique_content": sum(c["unique_content"] for c in summary_cells),
            "fragments": sum(len(doc.fragments) for _, doc in rows),
            "language_input": language,
            "english_share": language["en"] / total,
            "max_exposures": max(exposure.values()),
            "documents_by_exposures": dict(sorted(collections.Counter(exposure.values()).items())),
        },
        "cells": summary_cells,
        "concentration": concentration,
        "plan_rows_sha256": plan_digest.hexdigest(),
    }
    (OUT / "plan.json").write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
