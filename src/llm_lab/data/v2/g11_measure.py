"""Measure the frozen G1.1 samples and export aggregate evidence only."""

import collections
import hashlib
import json
import math
import re
import statistics
import urllib.parse
from pathlib import Path

from tokenizers import Tokenizer

from .g11_extract import (
    MODEL_DISCLOSURE,
    RIGHTS_ALERT,
    WORD,
    boe_documents,
    clean,
    intef_document,
    jats_document,
    language_guess,
    pii_flags,
    scielo_document,
    uk_documents,
    wiki_documents,
)
from .g11_select import ROOT, cache, payload, ranked
from .g11_transfer import Ledger, digest, save_json

TOKENIZER = Path("artifacts/tokenizer/EXP-TOK-002/bpe-8192/tokenizer.json")
TOKENIZER_SHA = "b87a13c52362d90ccb2d14744083c531458127a027c491e100ca9b6bc919c8c4"
CONFIG = Path("configs/data/g11-pilot-sources.json")
PUBLIC = Path("docs/reports/data/g1.1-results.json")
QUOTAS = {
    "en": {
        "encyclopedia": 40,
        "prose": 30,
        "science": 25,
        "education": 15,
        "government": 10,
        "mathematics": 5,
    },
    "es": {
        "encyclopedia": 55,
        "prose": 35,
        "science": 15,
        "education": 5,
        "government": 10,
        "mathematics": 5,
    },
}
PENDING = {
    ("en", "prose"): ("Common Pile", "en.wikisource.org"),
    ("es", "prose"): ("Common Corpus", "es.wikisource.org"),
    ("en", "mathematics"): ("Mathematics Dataset",),
    ("es", "mathematics"): ("generador procedural ES por evaluar",),
    ("en", "government"): ("USGPO/Hansard",),
    ("es", "government"): ("Parlamento Europeo",),
    ("es", "science"): ("Common Corpus", "CSIC"),
    ("en", "education"): ("LibreTexts", "Pressbooks", "OER Commons"),
}


def sha_file(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def score(document, tokenizer, seen):
    text = clean(document.pop("body"))
    words = WORD.findall(text.casefold())
    possible = pii_flags(text)
    guess, es, en = language_guess(text)
    fingerprint = digest(" ".join(re.findall(r"[^\W_]+", text.casefold())).encode())
    byte_count = len(text.encode())
    letters = sum(c.isalpha() for c in text)
    if document["reason"] is None:
        if any(possible.values()):
            document["reason"] = "possible_pii"
        elif RIGHTS_ALERT.search(text):
            document["reason"] = "third_party_rights"
        elif MODEL_DISCLOSURE.search(text):
            document["reason"] = "llm_disclosure_or_mention"
        elif not 400 <= byte_count <= 500_000 or len(words) < 65:
            document["reason"] = "length_or_incomplete"
        elif guess != document["language"]:
            document["reason"] = "language_mismatch_or_uncertain"
        elif document["ocr_flag"] or letters * 2 < len(text):
            document["reason"] = "ocr_or_low_letter_ratio"
        elif fingerprint in seen:
            document["reason"] = "duplicate_exact"
        else:
            seen.add(fingerprint)
    document.update(
        lang_guess=guess,
        es_stopwords=es,
        en_stopwords=en,
        post_filter_pii=possible,
        text_sha256=digest(text.encode()),
        normalized_sha256=fingerprint,
        clean_bytes=byte_count,
        proposed_format="plain text after removing non-body material",
        tokens=0
        if document["reason"]
        else len(tokenizer.encode(text, add_special_tokens=False).ids),
    )
    if document["reason"] or len(words) < 5:
        return document, set()
    shingles = {tuple(words[i : i + 5]) for i in range(len(words) - 4)}
    return document, shingles


def pair_metrics(scored):
    matches = []
    for i, (left, a) in enumerate(scored):
        if not a:
            continue
        for j in range(i):
            right, b = scored[j]
            if not b or left["language"] != right["language"]:
                continue
            if min(len(a), len(b)) < 0.80 * max(len(a), len(b)):
                continue
            similarity = len(a & b) / len(a | b)
            if similarity >= 0.80:
                matches.append((i, j, round(similarity, 5)))
    for i, _, _ in matches:
        scored[i][0]["reason"] = "duplicate_near"
        scored[i][0]["tokens"] = 0
    return matches


def selection_data(row):
    if row.get("local_payload_key"):
        path = ROOT / "http" / row["local_payload_key"]
        return path.read_bytes() if path.exists() else None
    return cache(row["url"])


def extract(rows):
    for row in rows:
        data = selection_data(row)
        if data is None:
            yield "unavailable", row
        elif row["kind"] == "metadata":
            yield (
                "metadata",
                {"row": row, "count": len(payload(row["url"]).get("query", {}).get("pages", []))},
            )
        elif row["kind"] == "wikisource-rights":
            pages = json.loads(data).get("query", {}).get("pages", [])
            pd_markers = 0
            for page in pages:
                revision = next(iter(page.get("revisions", [])), {})
                markup = revision.get("slots", {}).get("main", {}).get("content", "")
                pd_markers += bool(re.search(r"(?i)\{\{\s*(?:PD-old|dominio p.blico)\b", markup))
            yield (
                "metadata",
                {"row": row, "count": 0, "edition_checks": len(pages), "pd_markers": pd_markers},
            )
        elif row["kind"] == "license-control":
            text = data.decode("utf-8", "replace")
            noncommercial = bool(
                re.search(r"by-nc-nd|no\s*comercial.{0,6}sin\s*derivar", text, re.I | re.S)
            )
            yield "metadata", {"row": row, "count": 1, "restrictive_control": noncommercial}
        elif row["kind"] == "wiki":
            for doc in wiki_documents(row, json.loads(data)):
                yield "document", doc
        elif row["kind"] in {"boe", "uk"}:
            fn = boe_documents if row["kind"] == "boe" else uk_documents
            sections = list(fn(row, data))
            step = max(1, math.ceil(len(sections) / 4))
            for start in range(0, len(sections), step):
                items = ranked(
                    sections[start : start + step],
                    lambda d: d["url"],
                    row["group"] + str(start),
                )
                for doc in items[:4]:
                    yield "document", doc
        else:
            fn = {"intef": intef_document, "scielo-pdf": scielo_document, "jats": jats_document}[
                row["kind"]
            ]
            yield "document", fn(row, data)


def aggregate(scored, rows, unavailable, metadata, ledger):
    grouped = collections.defaultdict(list)
    for doc, _ in scored:
        grouped[doc["source"], doc["language"], doc["domain"]].append(doc)
    for row in rows:
        grouped[row["source"], row["language"], row["domain"]]
    base_urls = {rec["url"]: rec["source"] for rec in rows}
    for rec in rows:
        if rec.get("local_payload_key"):
            for a in ledger["attempts"]:
                if digest(a["url"].encode()) == rec["local_payload_key"]:
                    base_urls[a["url"]] = rec["source"]
    frames = {url: name for name, url, *_ in json.loads(CONFIG.read_text(encoding="utf-8"))}

    def source(url):
        if url in base_urls:
            return base_urls[url]
        host = urllib.parse.urlsplit(url).hostname or ""
        if host.endswith(("wikipedia.org", "wikibooks.org", "wikiversity.org", "wikisource.org")):
            return host
        if host in {"api.plos.org", "journals.plos.org"}:
            return "plos"
        if host.endswith("scielo.org.mx"):
            return "scielo-mx"
        if host.endswith("scielo.cl"):
            return "scielo-cl"
        if host.endswith("boe.es"):
            return "boe"
        if host.endswith("intef.es"):
            return "intef"
        if (
            host.endswith("legislation.gov.uk")
            or url == "https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/"
        ):
            return "uk-legislation"
        return frames.get(url, "exploration")

    widths = collections.defaultdict(list)
    for attempt in ledger["attempts"]:
        widths[source(attempt["url"])].append(attempt)

    metrics = []
    for (name, lang, domain), docs in sorted(grouped.items()):
        good = [d for d in docs if not d["reason"]]
        attempts = widths[name]
        years = collections.Counter(d["year"] or "unknown" for d in good)
        group_years = collections.Counter(
            dict((d["source_group"], d["year"] or "unknown") for d in good).values()
        )
        groups = collections.Counter(d["source_group"] for d in good)
        total_tokens = sum(d["tokens"] for d in good)
        group_tokens = collections.Counter()
        for d in good:
            group_tokens[d["source_group"]] += d["tokens"]
        sample_units = sorted(group_tokens.values())
        network_bytes = sum(a["body_bytes"] for a in attempts)
        network_charge = sum(a["charged"] for a in attempts)
        raw_bytes = sum(d["raw_bytes"] for d in docs)
        clean_bytes = sum(d["clean_bytes"] for d in good)
        rights = sorted({d["license_url"] for d in good if d["license_url"]})
        metrics.append(
            {
                "source": name,
                "language": lang,
                "domain": domain,
                "pilot_state": "admitted" if good else "pending",
                "admitted_licenses": rights,
                "processed_units": len(docs),
                "admitted_units": len(good),
                "admitted_origin_groups": len(groups),
                "metadata_only_candidates": sum(
                    m["count"] for m in metadata if m["row"]["source"] == name
                ),
                "edition_checks": sum(
                    m.get("edition_checks", 0) for m in metadata if m["row"]["source"] == name
                ),
                "pd_markers": sum(
                    m.get("pd_markers", 0) for m in metadata if m["row"]["source"] == name
                ),
                "unavailable_requests": sum(r["source"] == name for r in unavailable),
                "network_body_bytes": network_bytes,
                "charged_upper_bytes": network_charge,
                "raw_extracted_bytes": raw_bytes,
                "clean_bytes": clean_bytes,
                "tokens_bpe8192": total_tokens,
                "clean_yield_fraction": round(clean_bytes / raw_bytes, 5) if raw_bytes else None,
                "body_bytes_per_clean_token": round(network_bytes / total_tokens, 5)
                if total_tokens
                else None,
                "origin_group_tokens_p25_p75": [
                    sample_units[(len(sample_units) - 1) * p // 4] for p in (1, 3)
                ]
                if sample_units
                else None,
                "epoch_units": dict(sorted((str(k), v) for k, v in years.items())),
                "epoch_origin_groups": dict(sorted((str(k), v) for k, v in group_years.items())),
                "admitted_by_stratum": dict(collections.Counter(d["stratum"] for d in good)),
                "language_guess_all": dict(collections.Counter(d["lang_guess"] for d in docs)),
                "exclusions": dict(collections.Counter(d["reason"] for d in docs if d["reason"])),
                "ocr_flags": sum(d["ocr_flag"] for d in docs),
                "pii_raw_units_flagged": sum(any(d["raw_pii"].values()) for d in docs),
                "pii_candidate_body_units_flagged": sum(
                    any(d["post_filter_pii"].values()) for d in docs
                ),
            }
        )
    return metrics


def projections(sources, sample_factor):
    cases = {}
    for total in (250, 500):
        case = []
        for language, domains in QUOTAS.items():
            for domain, base in domains.items():
                target = base * (total // 250) * 1_000_000
                matching = [
                    s for s in sources if (s["language"], s["domain"]) == (language, domain)
                ]
                measured = [s for s in matching if s["tokens_bpe8192"]]
                per_source = []
                for s in measured:
                    count = s["tokens_bpe8192"]
                    low, high = s["origin_group_tokens_p25_p75"]
                    # F03 ratio maps the same text from BPE8192 to a hypothetical BPE16384.
                    groups = [math.ceil(target / (p * sample_factor)) for p in (high, low)]
                    net = s["network_body_bytes"] / (count * sample_factor)
                    disk = (s["network_body_bytes"] + s["clean_bytes"]) / (count * sample_factor)
                    per_source.append(
                        {
                            "source": s["source"],
                            "origin_groups_needed_if_only_source": groups,
                            "network_bytes_sensitivity_if_only_source": [
                                int(target * net * p) for p in (0.5, 2)
                            ],
                            "working_disk_bytes_sensitivity_if_only_source": [
                                int(target * (disk * p + 2)) for p in (0.5, 2)
                            ],
                            "eligible_inventory_verified": False,
                        }
                    )
                observed = sum(s["tokens_bpe8192"] for s in matching)
                case.append(
                    {
                        "language": language,
                        "domain": domain,
                        "target_tokens": target,
                        "observed_pilot_tokens_bpe8192": observed,
                        "gap_to_target_after_equal_text_factor": max(
                            0, target - round(observed * sample_factor)
                        ),
                        "source_options": per_source,
                        "pending_candidates": sorted(
                            {
                                *PENDING.get((language, domain), ()),
                                *(s["source"] for s in matching if not s["tokens_bpe8192"]),
                            }
                        ),
                    }
                )
        cases[str(total)] = case
    return cases


def main():
    selection = json.loads((ROOT / "selection.json").read_text(encoding="utf-8"))
    rows = selection["requests"]
    original_close = ROOT / "transfer-close-g1.1.json"
    ledger_path = original_close if original_close.exists() else ROOT / "transfer.json"
    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    expected_cache = {
        digest(a["url"].encode()): a["sha256"] for a in ledger["attempts"] if a["status"] == "ok"
    }
    for cache_key, checksum in expected_cache.items():
        if sha_file(ROOT / "http" / cache_key) != checksum:
            raise ValueError(f"Cached response does not match transfer ledger: {cache_key}")
    if sha_file(TOKENIZER) != TOKENIZER_SHA:
        raise ValueError("Frozen tokenizer integrity check failed")
    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    seen = set()
    scored, metadata, unavailable = [], [], []
    for kind, data in extract(rows):
        if kind == "document":
            scored.append(score(data, tokenizer, seen))
        elif kind == "metadata":
            metadata.append(data)
        else:
            unavailable.append(data)
    pairs = pair_metrics(scored)
    sources = aggregate(scored, rows, unavailable, metadata, ledger)
    good = [d for d, _ in scored if not d["reason"]]
    same_origin = collections.defaultdict(set)
    interlanguage_links = 0
    for d in good:
        if d["doi"]:
            same_origin["doi", d["doi"].lower()].add(d["language"])
        if d["linked_group"]:
            same_origin["wikidata_or_langlink", d["linked_group"]].add(d["language"])
            interlanguage_links += 1
    phase03 = json.loads(
        Path("docs/reports/tokenizer/phase-03-results.json").read_text(encoding="utf-8")
    )
    # Counts are the published validation totals. Assert their continued presence in evidence.
    counts = set(re.findall(r"\d+", json.dumps(phase03)))
    if not {"1584070", "1415710"} <= counts:
        raise ValueError("Phase 03 tokenizer evidence changed")
    factor = 1415710 / 1584070
    save_json(
        ROOT / "provenance.json",
        {
            "rows": [d for d, _ in scored],
            "metadata_only": metadata,
            "unavailable": unavailable,
            "near_pairs_indices": pairs,
        },
    )
    discovery = {
        url: {
            "http_status": state.get("http_status", 200 if state["status"] == "ok" else None),
            "body_sha256": state.get("sha256"),
            "utc": state["finished"],
        }
        for url in frozenset(
            [
                "https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use",
                "https://www.boe.es/informacion/aviso_legal/index.php",
                "https://old.scielo.org/es/sobre-el-scielo/declaracion-de-accesso-abierto/",
                "https://api.plos.org/text-and-data-mining.html",
                "https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/",
                "https://www.europarl.europa.eu/legal-notice/en/",
            ]
        )
        if (state := next((a for a in reversed(ledger["attempts"]) if a["url"] == url), None))
    }
    observed = sum(a["body_bytes"] for a in ledger["attempts"])
    charged = Ledger.charged(ledger)
    result = {
        "schema": 1,
        "phase": "G1.1",
        "seed": selection["seed"],
        "input_selection_sha256": sha_file(ROOT / "selection.json"),
        "local_provenance_sha256": sha_file(ROOT / "provenance.json"),
        "local_transfer_ledger_sha256": sha_file(ledger_path),
        "published_config_sha256": sha_file(CONFIG),
        "tokenizer_sha256": TOKENIZER_SHA,
        "candidate_16384_text_ratio_from_phase03_validation": factor,
        "limits": {"transfer_bytes_decimal": ledger["limit"], "gpu_seconds": 0, "paid_usd": 0},
        "transfer": {
            "attempts": len(ledger["attempts"]),
            "observed_body_bytes": observed,
            "charged_bytes": charged,
            "discovery_reserve_bytes": ledger["discovery_reserve"],
            "unsettled_or_failed_attempts": sum(a["status"] != "ok" for a in ledger["attempts"]),
        },
        "documents": {
            "processed_units": len(scored),
            "admitted_units": len(good),
            "tokens_bpe8192_by_language": {
                lang: sum(d["tokens"] for d in good if d["language"] == lang) for lang in QUOTAS
            },
            "median_admitted_bytes_per_token": round(
                statistics.median([d["clean_bytes"] / d["tokens"] for d in good]), 5
            )
            if good
            else None,
            "near_duplicate_pairs": len(pairs),
            "cross_source_near_pairs": sum(
                scored[i][0]["source"] != scored[j][0]["source"] for i, j, _ in pairs
            ),
            "exact_duplicate_exclusions": sum(d["reason"] == "duplicate_exact" for d, _ in scored),
            "wikipedia_wikimedia_link_candidates": interlanguage_links,
            "bilingual_layouts_admitted": sum(d["bilingual_layout"] for d in good),
            "linked_groups_observed_in_both_languages": sum(
                len(langs) > 1 for langs in same_origin.values()
            ),
        },
        "sources": sources,
        "discovery_evidence": discovery,
        "source_catalog_upper_bounds_unfiltered": {
            f"{lang}.{project}.org": payload(
                next(
                    url
                    for name, url, *_ in json.loads(CONFIG.read_text(encoding="utf-8"))
                    if name == f"meta-{lang}-{project}"
                )
            )
            .get("query", {})
            .get("statistics", {})
            .get("articles")
            for lang in QUOTAS
            for project in ("wikibooks", "wikiversity", "wikisource", "wikipedia")
        },
        "metadata_controls": [
            {
                "source": m["row"]["source"],
                "language": m["row"]["language"],
                "count": m["count"],
                **(
                    {"restrictive_license_detected": m["restrictive_control"]}
                    if "restrictive_control" in m
                    else {}
                ),
            }
            for m in metadata
            if "edition_checks" not in m
        ],
        "projection_unit_notes": "Source rows are alternative sole-source scenarios, not additive; "
        "0.5x–2x transfer/extraction sensitivity, plus two bytes/token for cache IDs. "
        "No performance estimate for missing cells and no proof of eligible inventory.",
        "coverage": projections(sources, factor),
    }
    PUBLIC.parent.mkdir(parents=True, exist_ok=True)
    save_json(PUBLIC, result)
    print(
        json.dumps(
            {
                "transfer": result["transfer"],
                "documents": result["documents"],
                "sources": [
                    {k: x[k] for k in ("source", "admitted_units", "tokens_bpe8192", "exclusions")}
                    for x in sources
                ],
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
