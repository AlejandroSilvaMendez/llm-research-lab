import sqlite3
import tempfile
import unittest
from pathlib import Path

from g11_transfer import Ledger
from g12_engine import POLICY_FILE, read_json
from g12_flex import CONFIG
from g12_flex_bulk import SOURCE
from g12_flex_select import evaluate, raw_tokens


class Response:
    headers = {"Content-Length": "4"}
    status = 200

    def __enter__(self):
        self.data = iter((b"ab", b"cd", b""))
        return self

    def __exit__(self, *_):
        return False

    def read1(self, _):
        return next(self.data)


class FlexTests(unittest.TestCase):
    def test_streaming_ledger_preserves_cached_body_and_charges_once(self):
        with tempfile.TemporaryDirectory() as directory:
            ledger = Ledger(Path(directory))
            ledger.opener.open = lambda *_a, **_kw: Response()
            url = "https://example.org/body"
            path = ledger.fetch(url, 4, as_path=True)
            self.assertEqual(path.read_bytes(), b"abcd")
            first = ledger.load()
            self.assertEqual(ledger.fetch(url, 4, as_path=True), path)
            self.assertEqual(ledger.fetch(url, 4), b"abcd")
            self.assertEqual(ledger.load(), first)
            self.assertEqual(first["attempts"][0]["body_bytes"], 4)

    def test_flexible_selection_caps_wiki_and_keeps_holdouts_independent(self):
        db = sqlite3.connect(":memory:")
        db.row_factory = sqlite3.Row
        db.execute(
            "CREATE TABLE documents (id,split,language,domain,tokens,bytes,group_id,"
            "source,author,journal)"
        )
        settings, policy = read_json(CONFIG), read_json(POLICY_FILE)
        rows = []
        for lang in ("es", "en"):
            for domain, size in (
                ("encyclopedia", 500),
                ("government", 120),
                ("prose", 100),
                ("education", 4),
            ):
                for k in range(size):
                    uid = f"{lang}{domain}{k}"
                    rows.append(
                        (
                            uid,
                            "train",
                            lang,
                            domain,
                            60_000,
                            200_000,
                            uid,
                            SOURCE if domain == "encyclopedia" else domain,
                            None,
                            None,
                        )
                    )
            for part in ("validation", "blind"):
                for domain in ("prose", "government"):
                    for k in range(15):
                        uid = f"{lang}{part}{domain}{k}"
                        rows.append(
                            (uid, part, lang, domain, None, 10_000, uid, "source", None, None)
                        )
        db.executemany("INSERT INTO documents VALUES (?,?,?,?,?,?,?,?,?,?)", rows)
        catalog = type("Fixture", (), {"db": db})
        score = evaluate(catalog, settings, policy)
        self.assertFalse(score["gates"])
        self.assertTrue(all(value >= 30_000_000 for value in score["conservative_tokens"].values()))
        self.assertFalse(any("blind" in item or "validation" in item for item in score["selected"]))
        self.assertEqual(score["holdout"]["blind:es"]["groups"], 30)
        for lang in ("en", "es"):
            capped = score["mix"][lang]["domains"]["encyclopedia"]
            self.assertLessEqual(5 * capped, 3 * score["selected_tokens"][lang])
        self.assertEqual(raw_tokens(30_000_000), 33_557_047)
        db.close()
