"""CPU-only acceptance checks for group sealing, acquisition and stop gates."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from g11_transfer import WIRE_ALLOWANCE, BudgetError, Ledger
from g12_catalog import Catalog, bands, canonical, jaccard, minhash, split_for, word_shingles
from g12_engine import POLICY_FILE, read_json
from g12_sources import source_doc
from test_g11_pilot import FakeOpener, FakeResponse


class GuardedTokenizer:
    def __init__(self):
        self.inputs = []

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        assert "reserved" not in text
        self.inputs.append(text)
        return SimpleNamespace(ids=list(range(40)))


class EngineTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.catalog = Catalog(self.root)
        self.addCleanup(self.catalog.db.close)
        self.policy = read_json(POLICY_FILE)

    def doc(self, text, group, url="https://example.org/origin"):
        return source_doc(
            "procedural",
            "en",
            "mathematics",
            url,
            text,
            license="project-original",
            proof=["local evidence"],
            revision="fixture",
            attribution="project",
            alias=group,
        )

    def test_rejects_legacy_benchmark_or_unattributed_input(self):
        legacy = "example.org/old"
        self.catalog.db.execute("INSERT INTO excluded VALUES (?)", (legacy,))
        self.assertFalse(
            self.catalog.ingest(
                self.doc("what is 4 plus 5", "old", "https://www.example.org/old"), self.policy
            )
        )
        self.assertFalse(
            self.catalog.ingest(
                self.doc("what is XQuAD", "bench", "https://example.org/bench"), self.policy
            )
        )
        self.assertFalse(
            self.catalog.ingest(
                self.doc("ordinary prose", "wiki", "https://es.wikipedia.org/wiki/A"), self.policy
            )
        )
        candidate = self.doc("one plus two", "new")
        candidate["proof"] = []
        self.assertFalse(self.catalog.ingest(candidate, self.policy))
        self.assertEqual(
            canonical("https://en.m.wikipedia.org/wiki/Talk%20Page"),
            "en.wikipedia.org/wiki/talk_page",
        )

    def test_exact_duplicate_during_resume_and_doi_alias_group(self):
        first = self.doc("one two three four five six", "doi:10.1/a")
        self.assertTrue(self.catalog.ingest(first, self.policy))
        mirror = self.doc(
            "one two three four five six", "translation-group-1", "https://example.org/mirror"
        )
        self.assertFalse(self.catalog.ingest(mirror, self.policy))
        second = self.doc(
            "different text can share one record here",
            "translation-group-1",
            "https://example.org/translation",
        )
        self.assertTrue(self.catalog.ingest(second, self.policy))
        self.catalog.split_groups(self.policy, GuardedTokenizer())
        groups = self.catalog.db.execute("SELECT DISTINCT group_id FROM documents").fetchall()
        self.assertEqual(len(groups), 1)

    def test_shared_endpoint_keeps_document_identifier(self):
        first = canonical("https://www.boe.es/buscar/act.php?id=BOE-A-2020-10")
        second = canonical("https://www.boe.es/buscar/act.php?id=BOE-A-2020-11")
        self.assertNotEqual(first, second)
        self.assertEqual(
            canonical("https://www.scielo.org.mx/scielo.php?script=ignored&pid=S-25"),
            canonical("https://www.scielo.org.mx/scielo.php?pid=S-25&script=sci_arttext"),
        )

    def test_repair_splits_distinct_wiki_pages_without_retokenizing(self):
        old_shared = "en.wikibooks.org/w/index.php"
        for index, label in enumerate(("train", "validation"), 1):
            candidate = self.doc(
                label + " distinct pages without identical words",
                "origin:" + label,
                f"https://en.wikibooks.org/w/index.php?oldid={index}",
            )
            candidate["aliases"] = [old_shared, f"work:{label}"]
            self.assertTrue(self.catalog.ingest(candidate, self.policy))
            self.catalog.db.execute(
                "UPDATE documents SET split=?,tokens=? WHERE split IS NULL",
                (label, 40 if label == "train" else None),
            )
        self.catalog.repair_query_aliases()
        tokenizer = GuardedTokenizer()
        self.catalog.split_groups(self.policy, tokenizer)
        self.assertEqual(tokenizer.inputs, [])
        rows = self.catalog.db.execute("SELECT DISTINCT split,group_id FROM documents").fetchall()
        self.assertEqual({r[0] for r in rows}, {"train", "validation"})

    def test_minhash_has_128_permutations_and_jaccard_is_exact(self):
        a = word_shingles("one two three four five six seven eight nine ten eleven".split())
        self.assertEqual(len(minhash(a)), 128)
        self.assertEqual(len(set(bands(minhash(a)))), 32)
        self.assertEqual(jaccard(a, set(a)), 1)
        self.assertGreater(jaccard(a, set(sorted(a)[1:])), 0.8)
        self.assertEqual(jaccard(a, {0}), 0)

    def test_blind_never_tokenized_and_staging_recovers(self):
        from g11_transfer import digest

        def alias_for(split):
            return next(
                f"a:{i}"
                for i in range(1000)
                if split_for(digest(f"a:{i}".encode()), self.policy["seed"]) == split
            )

        for split, text in (
            ("train", "this is an ordinary training input for arithmetic"),
            ("validation", "reserved validation text for distinct numbers"),
            ("blind", "reserved blind example containing private information"),
        ):
            doc = self.doc(text, alias_for(split), "https://example.org/" + split)
            self.assertTrue(self.catalog.ingest(doc, self.policy))
        tokenizer = GuardedTokenizer()
        self.catalog.split_groups(self.policy, tokenizer)
        self.assertEqual(len(tokenizer.inputs), 1)
        with patch("g12_catalog.os.link", side_effect=InterruptedError):
            with self.assertRaises(InterruptedError):
                self.catalog.snapshot(self.policy, "blocked_milestone", "layout")
        saved = self.catalog.snapshot(self.policy, "blocked_milestone", "layout")
        path = self.root / "snapshots" / saved
        evidence = self.catalog.verify_snapshot(path)
        self.assertEqual(evidence["group_counts"], {"blind": 1, "train": 1, "validation": 1})
        self.assertTrue(saved.startswith("partial-"))
        self.assertEqual(len(list(self.catalog.sealed.iterdir())), 1)
        first = (path / "manifest.local.json").read_bytes()
        replay = self.catalog.snapshot(self.policy, "blocked_milestone", "layout")
        self.assertEqual(replay, saved)
        self.assertEqual((path / "manifest.local.json").read_bytes(), first)
        row = self.catalog.db.execute("SELECT tokens FROM documents WHERE split='blind'").fetchone()
        self.assertIsNone(row[0])

    def test_conflicting_prior_assignments_are_quarantined(self):
        for label in ("train", "validation"):
            candidate = self.doc(
                label + " from a source awaiting an origin link",
                "independent:" + label,
                "https://example.org/" + label,
            )
            self.assertTrue(self.catalog.ingest(candidate, self.policy))
            self.catalog.db.execute(
                "UPDATE documents SET split=?,tokens=? WHERE split IS NULL",
                (label, 40 if label == "train" else None),
            )
        groups = [r[0] for r in self.catalog.db.execute("SELECT group_id FROM documents")]
        self.catalog.merge(groups)
        tokenizer = GuardedTokenizer()
        self.catalog.split_groups(self.policy, tokenizer)
        rows = self.catalog.db.execute("SELECT split,tokens FROM documents").fetchall()
        self.assertEqual([tuple(r) for r in rows], [("quarantined", None)] * 2)
        self.assertFalse(tokenizer.inputs)

    def test_quota_deficit_is_an_explicit_stop(self):
        score = self.catalog.counts(self.policy, self.policy["milestones"][0])
        self.assertIn("quota:es:prose", score["gate_failures"])
        self.assertIn("quota:en:mathematics", score["gate_failures"])
        self.assertEqual(
            sum(c["stage_target_candidate_tokens"] for c in score["cells"]), 15_000_000
        )

    def test_active_horizon_budget_is_applied_before_opening(self):
        ledger = Ledger(self.root / "journal", limit=10 * WIRE_ALLOWANCE, reserve=25)
        ledger.opener = FakeOpener(FakeResponse([b"test"]))
        with self.assertRaises(BudgetError):
            ledger.fetch("https://example.org/content", 20, ceiling=WIRE_ALLOWANCE + 30)
        self.assertEqual(ledger.opener.calls, 0)


if __name__ == "__main__":
    unittest.main()
