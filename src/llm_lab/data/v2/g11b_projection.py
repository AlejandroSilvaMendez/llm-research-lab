"""Planning calculations for G1.1b. Candidate inventories are not rights-cleared supply."""

import math

BYTES_PER_GB = 1_000_000_000
MODEL_PARAMETERS = 46_936_576
GROUPS = {
    ("en", "encyclopedia"): "Wikipedia, after old four shards and benchmark origins are excluded",
    ("es", "encyclopedia"): "Wikipedia, after old four shards and benchmark origins are excluded",
    ("en", "prose"): "Standard Ebooks plus separately verified Common Pile editions",
    ("es", "prose"): "Wikisource editions, Spanish-PD-Books and Biblioteca Nacional item records",
    ("en", "science"): "PLOS, Common Pile PubMed and arXiv with per-article rights",
    ("es", "science"): "SciELO article HTML, Spanish Science Pile only after upstream verification",
    ("en", "education"): "Wikibooks/Wikiversity, Pressbooks, LibreTexts and OER Commons",
    ("es", "education"): "Wikibooks/Wikiversity, CEDEC and individually verified INTEF resources",
    ("en", "government"): "Legislation.gov.uk and separately verified USGPO",
    ("es", "government"): "BOE; European Parliament is pending",
    ("en", "mathematics"): "Own procedural controls, with independent textbooks still pending",
    (
        "es",
        "mathematics",
    ): "Own procedural controls, with independently licensed texts still pending",
}
# The alternative retains 50/50 parity, and decreases scope in weak standalone mathematics.
ALTERNATIVE_150 = {
    "en": {
        "encyclopedia": 29,
        "prose": 19,
        "science": 16,
        "education": 6,
        "government": 4,
        "mathematics": 1,
    },
    "es": {
        "encyclopedia": 33,
        "prose": 20,
        "science": 10,
        "education": 7,
        "government": 4,
        "mathematics": 1,
    },
}


def case_quota_grid(previous, measured, procedural, charged):
    old_by_cell = {(c["language"], c["domain"]): c for c in previous["coverage"]["250"]}
    factor = previous["candidate_16384_text_ratio_from_phase03_validation"]
    outputs = {}
    for scenario in (150, 250, 500):
        reference = 250 if scenario == 150 else scenario
        rows = []
        for (lang, domain), original in old_by_cell.items():
            quota = (
                ALTERNATIVE_150[lang][domain] * 1_000_000
                if scenario == 150
                else original["target_tokens"] * (scenario // 250)
            )
            sources = [s for s in measured if (s["language"], s["domain"]) == (lang, domain)]
            old = original["observed_pilot_tokens_bpe8192"]
            docs = sum(s["bpe8192_tokens"] for s in sources)
            synthetic = (
                procedural["per_language"][lang]["bpe8192_tokens"] if domain == "mathematics" else 0
            )
            observed_sum = old + docs + synthetic
            options = []
            for s in sources:
                observed = s["bpe8192_tokens"]
                if not observed:
                    options.append(
                        {
                            "source": s["source"],
                            "admitted_measured_tokens": 0,
                            "eligible_inventory_upper": None,
                        }
                    )
                    continue
                p25, p75 = s["bpe8192_tokens_unit_p25_p75"]
                events = s["network_bytes_source"]
                body = s["admitted_clean_bytes"]
                net_per = events / (observed * factor)
                disk_per = (events + body) / (observed * factor)
                options.append(
                    {
                        "source": s["source"],
                        "admitted_measured_tokens": observed,
                        "eligible_inventory_upper": None,
                        "units_needed_if_only_source": [
                            math.ceil(quota / (p75 * factor)),
                            math.ceil(quota / (p25 * factor)),
                        ],
                        "network_bytes_if_only_source_sensitivity": (
                            [round(quota * net_per * m) for m in (0.5, 2.0)] if events else None
                        ),
                        "working_disk_bytes_if_only_source_sensitivity": (
                            [round(quota * (disk_per * m + 2)) for m in (0.5, 2.0)]
                            if events
                            else None
                        ),
                    }
                )
            rows.append(
                {
                    "language": lang,
                    "domain": domain,
                    "target_tokens": quota,
                    "observed_bpe8192": {
                        "pilot_g11": old,
                        "extension_text": docs,
                        "extension_procedural": synthetic,
                    },
                    "observed_sample_as_candidate_tokens_sensitivity": [
                        round(observed_sum * factor),
                        observed_sum,
                    ],
                    "gap_beyond_observed_sample_at_candidate_factor": (
                        quota - round(observed_sum * factor)
                    ),
                    "paths_to_validate": GROUPS[lang, domain],
                    "verified_population_lower_upper_tokens": [0, None],
                    "new_source_illustrations": options,
                    "g11_cost_illustrations_ref": f"coverage/{reference}",
                }
            )
        assert all(
            sum(c["target_tokens"] for c in rows if c["language"] == lang) == scenario * 500_000
            for lang in ("es", "en")
        )
        total = scenario * 1_000_000
        outputs[str(scenario)] = {
            "cells": rows,
            "tokens_per_parameter_unique": round(total / MODEL_PARAMETERS, 3),
            "exposure_tokens_at_three_epochs": total * 3,
            "exposure_tokens_per_parameter": round(3 * total / MODEL_PARAMETERS, 3),
            "epochs_needed_for_750m_exposure": 750_000_000 / total,
        }
    return {
        "scenarios": outputs,
        "phase03_factor_scenario_not_measured_for_these_domains": factor,
        "notes": "Observed totals are sample-only upper sums prior to global decontamination. "
        "Population quotas have no verified lower floor or closed upper bound.",
        "future_incremental_budget_proposal": {
            "global_bytes": 60 * BYTES_PER_GB,
            "pilot_conservative_bytes": charged,
            "evaluation_reserve_bytes": 3 * BYTES_PER_GB,
            "staged_acquisition_cap_bytes": 45 * BYTES_PER_GB,
            "unallocated_bytes": 12 * BYTES_PER_GB - charged,
            "future_working_disk_reserve_bytes": 120 * BYTES_PER_GB,
            "future_minimum_free_disk_bytes": 300 * BYTES_PER_GB,
            "milestones": [
                {"coverage_percent_per_cell": 10, "cumulative_transfer_cap_gb": 5},
                {"coverage_percent_per_cell": 50, "cumulative_transfer_cap_gb": 20},
                {"coverage_percent_per_cell": 100, "cumulative_transfer_cap_gb": 45},
            ],
        },
    }


def cc_scan_sensitivity(inventory, pilot_charge, ledger):
    source_words = inventory["spanish_collection_candidates"]["Spanish-PD-Books"]["source_words"]
    # Use the observed compressed text-column interval per tested file, not total repo capacity.
    mini, maxi = inventory["compressed_text_column_min_max_bytes"]
    n = inventory["files_accessed_via_range"]
    factor_words_to_bpe16384 = 1.30  # sensitivity assumption, not counted tokens
    target = 35_000_000
    return {
        "sample_mixed_text_scan_bytes_range_not_downloaded": [n * mini, n * maxi],
        "bytes_observed_in_all_range_requests": sum(
            a["body_bytes"] for a in ledger["attempts"] if a.get("requested_range")
        ),
        "candidate_bpe16384_tokens_per_source_word_assumption": factor_words_to_bpe16384,
        "whole_mixed_text_scan_for_35m_spanish_prose_sensitivity": [
            {
                "hypothetical_share_surviving_rights_quality_and_dedup": yield_fraction,
                "transfer_bytes_low_high": [
                    round(
                        target / (source_words * factor_words_to_bpe16384 * yield_fraction) * n * x
                    )
                    for x in (mini, maxi)
                ],
            }
            for yield_fraction in (0.10, 0.25, 0.50)
        ],
        "global_transfer_remaining_after_pilot_bytes": 60 * BYTES_PER_GB - pilot_charge,
    }
