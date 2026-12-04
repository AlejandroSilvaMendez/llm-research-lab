"""Calculate the exact integer exposure ceiling of an inventory without opening text."""

import argparse
import json
import sqlite3
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

LANGUAGES = ("en", "es")
RATIOS = (Fraction(1, 2), Fraction(11, 20), Fraction(3, 5))
MAX_EXPOSURES = 4


def read_inventory(path):
    if path.suffix == ".json":
        return json.loads(path.read_text(encoding="utf-8"))["train"]
    with sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True) as db:
        db.row_factory = sqlite3.Row
        return [
            dict(row)
            for row in db.execute(
                """SELECT language, domain, source, SUM(tokens) AS reference_tokens
                   FROM documents WHERE split = 'train' AND tokens IS NOT NULL
                   GROUP BY language, domain, source"""
            )
        ]


def plan(rows, english_share):
    if not 0 < english_share < 1:
        raise ValueError("Both languages must receive exposure")
    inventory = defaultdict(int)
    for row in rows:
        lang, domain = row["language"], row["domain"]
        count = row["reference_tokens"]
        if lang not in LANGUAGES or not domain or type(count) is not int or count < 0:
            raise ValueError("Invalid inventory cell")
        inventory[lang, domain, row.get("source", "aggregate")] += count

    unique = {
        lang: {
            category: sum(
                n
                for (language, domain, _source), n in inventory.items()
                if language == lang and (domain == "encyclopedia") == (category == "encyclopedia")
            )
            for category in ("encyclopedia", "other")
        }
        for lang in LANGUAGES
    }
    share = {
        "en": english_share.numerator,
        "es": english_share.denominator - english_share.numerator,
    }
    # With 60% encyclopedic, every 2 other tokens support at most 3 encyclopedic tokens.
    ceiling = {
        lang: min(MAX_EXPOSURES * sum(u.values()), 10 * u["other"]) for lang, u in unique.items()
    }
    groups = min(ceiling[lang] // share[lang] for lang in LANGUAGES)
    per_language = {lang: groups * share[lang] for lang in LANGUAGES}
    cells = []
    languages = {}
    for lang in LANGUAGES:
        total = per_language[lang]
        wiki = min(3 * total // 5, MAX_EXPOSURES * unique[lang]["encyclopedia"])
        allocation = {"encyclopedia": wiki, "other": total - wiki}
        languages[lang] = {
            **unique[lang],
            "processed_tokens": total,
            "capacity": ceiling[lang],
            "capacity_slack_tokens": ceiling[lang] - total,
            "encyclopedia_slack_tokens": 3 * total // 5 - wiki,
        }
        for category, needed in allocation.items():
            keys = sorted(
                k
                for k in inventory
                if k[0] == lang and (k[1] == "encyclopedia") == (category == "encyclopedia")
            )
            available = unique[lang][category]
            allocations = {k: needed * inventory[k] // available if available else 0 for k in keys}
            remaining = needed - sum(allocations.values())
            if remaining:
                order = sorted(keys, key=lambda k: (-((needed * inventory[k]) % available), k))
                for k in order[:remaining]:
                    allocations[k] += 1
            for key, tokens in allocations.items():
                count = inventory[key]
                cells.append(
                    {
                        "language": lang,
                        "domain": key[1],
                        "source": key[2],
                        "unique_tokens": count,
                        "exposures": str(Fraction(tokens, count) if count else 0),
                        "processed_tokens": tokens,
                        "exposure_slack_tokens": MAX_EXPOSURES * count - tokens,
                    }
                )
    return {
        "mix_en_fraction": str(english_share),
        "processed_tokens": sum(per_language.values()),
        "languages": languages,
        "cells": cells,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inventory", type=Path, help="Catalog SQLite or worker status JSON")
    args = parser.parse_args()
    rows = read_inventory(args.inventory)
    print(json.dumps([plan(rows, share) for share in RATIOS], indent=2))


if __name__ == "__main__":
    main()
