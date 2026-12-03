"""Focused CPU tests of the extension's selectivity, accounting and math evidence."""

import random
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from g11_transfer import WIRE_ALLOWANCE, BudgetError, Ledger, cache_key
from g11b_hf import footer_metadata
from g11b_math import (
    DEVELOPMENT,
    HELD_OUT_FAMILIES,
    RESERVED,
    TEMPLATES,
    check,
    parameters,
    seed,
    solve,
)
from g11b_projection import ALTERNATIVE_150
from test_g11_pilot import FakeResponse


class RangeOpener:
    def __init__(self, response):
        self.response = response
        self.range_value = None

    def open(self, request, timeout):
        self.range_value = request.headers.get("Range")
        return self.response


class ExtensionTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.root = Path(self.dir.name)

    def test_named_reserve_preserves_prior_attempts_and_is_idempotent(self):
        ledger = Ledger(self.root, limit=500_000, reserve=50_000)
        state_before = ledger.load()
        ledger.reserve_external("more-discovery", 20_000)
        ledger.reserve_external("more-discovery", 20_000)
        new = ledger.load()
        self.assertEqual(new["attempts"], state_before["attempts"])
        self.assertEqual(Ledger.charged(new), 70_000)
        with self.assertRaises(BudgetError):
            ledger.reserve_external("more-discovery", 30_000)

    def test_exact_range_has_distinct_cache_and_wire_charge(self):
        ledger = Ledger(self.root)
        response = FakeResponse([b"bc"], {"Content-Range": "bytes 1-2/10", "Content-Length": "2"})
        response.status = 206
        ledger.opener = RangeOpener(response)
        url = "https://example.org/a.parquet"
        self.assertEqual(ledger.fetch(url, 2, byte_range=(1, 2)), b"bc")
        self.assertEqual(ledger.opener.range_value, "bytes=1-2")
        self.assertNotEqual(cache_key(url), cache_key(url, (1, 2)))
        self.assertEqual(ledger.load()["attempts"][0]["charged"], WIRE_ALLOWANCE + 4)

    def test_ignored_or_wrong_range_reads_no_body(self):
        for status, content_range in ((200, ""), (206, "bytes 2-3/10")):
            with self.subTest(status=status, boundary=content_range):
                ledger = Ledger(self.root)
                response = FakeResponse(
                    [AssertionError("must not read")],
                    {
                        "Content-Range": content_range,
                    },
                )
                response.status = status
                ledger.opener = RangeOpener(response)
                url = "https://example.org/x"
                self.assertIsNone(ledger.fetch(url, 2, byte_range=(1, 2)))
                entry = ledger.load()["attempts"][-1]
                self.assertEqual(entry["charged"], WIRE_ALLOWANCE + 6)
                self.assertEqual(entry["body_bytes"], 0)

    def test_sparse_footer_reads_file_metadata_without_text(self):
        miniature = self.root / "real.parquet"
        pq.write_table(
            pa.table({"language": ["Spanish", "English"], "text": ["uno", "two"]}), miniature
        )
        data = miniature.read_bytes()
        length = int.from_bytes(data[-8:-4], "little") + 8
        with tempfile.NamedTemporaryFile(dir=self.root) as sparse:
            frame = footer_metadata(sparse, len(data), data[-length:])
            self.assertEqual(frame.metadata.num_rows, 2)
            self.assertEqual(frame.schema.names, ["language", "text"])

    def test_math_oracles_reject_wrong_answers_and_namespaces_are_disjoint(self):
        self.assertFalse(set(TEMPLATES) & HELD_OUT_FAMILIES)
        for family in TEMPLATES:
            rng = random.Random(seed(DEVELOPMENT, "es", family, 0))
            args = parameters(family, rng)
            answer = solve(family, args)
            self.assertTrue(check(family, args, answer))
            self.assertFalse(check(family, args, answer + Fraction(1)))
            self.assertNotEqual(seed(DEVELOPMENT, "es", family, 0), seed(RESERVED, "es", family, 0))

    def test_reduced_scenario_keeps_bilingual_parity(self):
        self.assertEqual(sum(ALTERNATIVE_150["en"].values()), 75)
        self.assertEqual(sum(ALTERNATIVE_150["es"].values()), 75)
        self.assertEqual(set(ALTERNATIVE_150["en"]), set(ALTERNATIVE_150["es"]))


if __name__ == "__main__":
    unittest.main()
