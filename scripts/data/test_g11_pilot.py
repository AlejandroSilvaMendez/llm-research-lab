"""Offline checks for the bounded G1.1 pilot."""

import http.client
import tempfile
import unittest
from pathlib import Path

from g11_extract import clean, language_guess, pii_flags
from g11_measure import pair_metrics
from g11_select import ranked, wiki_request
from g11_transfer import WIRE_ALLOWANCE, BudgetError, Ledger


class FakeResponse:
    def __init__(self, blocks, headers=None):
        self.blocks = iter(blocks)
        self.headers = headers or {}

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def read1(self, size):
        next_block = next(self.blocks, b"")
        if isinstance(next_block, Exception):
            raise next_block
        assert len(next_block) <= size
        return next_block


class FakeOpener:
    def __init__(self, *responses):
        self.responses = iter(responses)
        self.calls = 0

    def open(self, request, timeout):
        self.calls += 1
        assert request.headers["Accept-encoding"] == "identity"
        assert timeout > 0
        response = next(self.responses)
        if isinstance(response, BaseException):
            raise response
        return response


class TransferTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.url = "https://example.org/document"
        self.ledger = Ledger(self.root, limit=10 * WIRE_ALLOWANCE, reserve=100)

    def test_success_accounts_for_wire_allowance_and_cache(self):
        self.ledger.opener = FakeOpener(FakeResponse([b"abc", b"de"]))
        self.assertEqual(self.ledger.fetch(self.url, 16), b"abcde")
        self.assertEqual(self.ledger.fetch(self.url, 16), b"abcde")
        state = self.ledger.load()
        self.assertEqual(len(state["attempts"]), 1)
        self.assertEqual(self.ledger.opener.calls, 1)
        self.assertEqual(Ledger.charged(state), 100 + WIRE_ALLOWANCE + 10)

    def test_partial_failure_charges_full_reservation_and_retry_counts(self):
        self.ledger.opener = FakeOpener(
            FakeResponse([b"abc", http.client.IncompleteRead(b"d", 4)]),
            FakeResponse([b"abcd"]),
        )
        self.assertIsNone(self.ledger.fetch(self.url, 16))
        self.assertEqual(self.ledger.fetch(self.url, 16), b"abcd")
        first, second = self.ledger.load()["attempts"]
        self.assertEqual(first["charged"], WIRE_ALLOWANCE + 34)
        self.assertEqual(first["body_bytes"], 3)
        self.assertEqual(second["charged"], WIRE_ALLOWANCE + 8)

    def test_cap_rejected_before_oversized_body(self):
        self.ledger.opener = FakeOpener(FakeResponse([], {"Content-Length": "20"}))
        self.assertIsNone(self.ledger.fetch(self.url, 16))
        self.assertEqual(self.ledger.load()["attempts"][0]["body_bytes"], 0)

    def test_stream_without_length_is_limited(self):
        self.ledger.opener = FakeOpener(FakeResponse([b"123456789"]))
        self.assertIsNone(self.ledger.fetch(self.url, 8))
        self.assertEqual(self.ledger.load()["attempts"][0]["body_bytes"], 9)

    def test_limit_is_enforced_before_opening(self):
        ledger = Ledger(self.root, limit=WIRE_ALLOWANCE + 11, reserve=10)
        ledger.opener = FakeOpener()
        with self.assertRaises(BudgetError):
            ledger.fetch(self.url, 2)
        self.assertEqual(ledger.opener.calls, 0)

    def test_interrupted_reservation_remains_charged_for_next_process(self):
        ledger = self.ledger
        ledger.opener = FakeOpener(KeyboardInterrupt())
        with self.assertRaises(KeyboardInterrupt):
            ledger.fetch(self.url, 16)
        state = Ledger(self.root, limit=ledger.limit, reserve=ledger.reserve).load()
        self.assertEqual(state["attempts"][0]["status"], "reserved")
        self.assertEqual(Ledger.charged(state), 100 + WIRE_ALLOWANCE + 34)

    def test_cached_response_is_verified(self):
        self.ledger.opener = FakeOpener(FakeResponse([b"abc"]))
        self.ledger.fetch(self.url, 16)
        next((self.root / "http").iterdir()).write_bytes(b"modified")
        with self.assertRaises(BudgetError):
            self.ledger.fetch(self.url, 16)


class MeasureTests(unittest.TestCase):
    def test_selection_is_order_independent(self):
        values = ["first", "second", "third", "fourth"]
        self.assertEqual(ranked(values, str, "scope"), ranked(reversed(values), str, "scope"))
        self.assertIn("pageids=42", wiki_request("es.wikibooks.org", [42]))

    def test_language_and_privacy_checks(self):
        self.assertEqual(
            language_guess(
                "Este es un ejemplo de la lengua de la "
                "clase y se usa para la práctica de las reglas."
            )[0],
            "es",
        )
        self.assertEqual(pii_flags("Email test@example.org")["email"], 1)
        self.assertEqual(clean("palabra  con \u00a0 espacios"), "palabra con espacios")

    def test_near_dup_removal_is_language_specific(self):
        pair = {("sample", i) for i in range(10)}
        row_a = {"language": "es", "source": "a", "reason": None, "tokens": 100}
        row_b = {"language": "es", "source": "b", "reason": None, "tokens": 80}
        row_c = {"language": "en", "source": "c", "reason": None, "tokens": 100}
        result = pair_metrics([(row_a, pair), (row_b, pair), (row_c, pair)])
        self.assertEqual(result, [(1, 0, 1)])
        self.assertEqual(row_b["reason"], "duplicate_near")
        self.assertIsNone(row_c["reason"])


if __name__ == "__main__":
    unittest.main()
