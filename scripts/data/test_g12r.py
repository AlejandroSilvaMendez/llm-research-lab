import tempfile
import unittest
from pathlib import Path

from g11_transfer import Ledger
from g12_catalog import Catalog
from g12_engine import POLICY_FILE, read_json
from g12r import SETTINGS, inherited_policy, route_queue
from g12r_select import (
    balanced_train,
    evaluate,
    exhausted_cells,
    limited_journal_capacity,
    project_acquisition,
    target_plan,
)
from g12r_sources import ScienceBlocks, jats_author, law_page, wikipedia_origin


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.settings = read_json(SETTINGS)
        self.policy = read_json(POLICY_FILE)

    def test_only_authorized_scientific_migration(self):
        new = inherited_policy(self.policy, self.settings)
        self.assertIn("openstax.org", new["blocked_hosts"])
        self.assertNotIn("wikipedia.org", new["blocked_hosts"])
        self.assertEqual(new["budgets"], self.policy["budgets"])
        self.assertEqual(new["quotas"], self.policy["quotas"])
        self.assertEqual(new["split_weights"], self.policy["split_weights"])
        self.assertIn("Belebele", new["deferred_benchmarks"])
        self.assertEqual(sum(target_plan(new, 10).values()), 15_000_000)

    def test_queue_deficits_span_languages_and_skip_satisfied_cell(self):
        registry = [
            {"id": "en-wiki", "language": "en", "domain": "encyclopedia"},
            {"id": "es-wiki", "language": "es", "domain": "encyclopedia"},
            {"id": "en-prose", "language": "en", "domain": "prose"},
            {"id": "es-wiki-old", "language": "es", "domain": "encyclopedia"},
        ]
        state = {x["id"]: {"closed": None, "pages": 0} for x in registry}
        state["es-wiki-old"]["pages"] = 4
        order = [
            x["id"]
            for x in route_queue(
                registry,
                state,
                {
                    ("en", "encyclopedia"): 1,
                    ("es", "encyclopedia"): 1,
                },
            )
        ]
        self.assertEqual(order, ["es-wiki", "en-wiki"])

    def test_queue_explores_spanish_science_while_retaining_other_cells(self):
        registry = [{"id": str(i), "language": "es", "domain": "science"} for i in range(4)] + [
            {"id": "en", "language": "en", "domain": "science"}
        ]
        state = {lane["id"]: {"closed": None, "pages": 0} for lane in registry}
        state["0"]["pages"] = 5
        demand = {("es", "science"): 1, ("en", "science"): 1}
        self.assertEqual(
            [lane["id"] for lane in route_queue(registry, state, demand)], ["1", "2", "3", "en"]
        )

    def test_explicit_wikipedia_origin_and_crosslanguage_group(self):
        keys, links = wikipedia_origin(
            {
                "pageid": 10,
                "fullurl": "https://en.wikipedia.org/wiki/Foo",
                "redirects": [{"title": "Old Foo", "pageid": 20}],
                "langlinks": [{"lang": "es", "title": "Fú"}],
                "pageprops": {"wikibase_item": "Q888"},
            },
            "en",
        )
        self.assertIn("wiki-id:en:10", keys)
        self.assertIn("wiki-id:en:20", keys)
        self.assertIn("en.wikipedia.org/wiki/old_foo", keys)
        self.assertIn("es.wikipedia.org/wiki/fú", links)
        self.assertIn("wikidata:Q888", links)

    def test_balanced_subset_never_selects_more_surplus_english(self):
        rows = [
            {"id": str(i), "language": "en", "domain": "prose", "tokens": 100} for i in range(30)
        ]
        rows += [{"id": "es1", "language": "es", "domain": "prose", "tokens": 100}]
        picked = balanced_train(rows, {("en", "prose"): 1000, ("es", "prose"): 1000}, "fixed")
        self.assertEqual(sum(r["tokens"] for r in picked if r["language"] == "en"), 100)
        self.assertEqual(sum(r["tokens"] for r in picked if r["language"] == "es"), 100)
        self.assertEqual(len(rows), 31)

    def test_holdout_gate_has_explicit_cell_deficits(self):
        with tempfile.TemporaryDirectory() as tmp:
            cat = Catalog(Path(tmp))
            result = evaluate(cat, self.policy, self.settings, self.policy["milestones"][0])
            self.assertIn("blind:es:science", result["gates"])
            self.assertIn("validation:en:education", result["gates"])
            self.assertIn("journal_diversity:es", result["gates"])
            self.assertFalse(result["selected"])
            cat.db.close()

    def test_unreachable_requires_exhausted_routes_and_actual_stock_shortfall(self):
        lane = {"id": "es-science", "language": "es", "domain": "science"}
        cell = {"language": "es", "domain": "science", "stock_train_bpe8192": 50, "target": 100}
        report = {"cells": [cell]}
        self.assertFalse(exhausted_cells([lane], {lane["id"]: {"closed": None}}, report))
        self.assertEqual(
            exhausted_cells([lane], {lane["id"]: {"closed": "catalog_exhausted"}}, report),
            ["es:science"],
        )
        cell["stock_train_bpe8192"] = 112
        self.assertFalse(exhausted_cells([lane], {lane["id"]: {"closed": "unavailable"}}, report))

    def test_two_eligible_journals_cannot_supply_science_under_a_third_each(self):
        data = [{"language": "es", "domain": "science", "target": 894}]
        registry = [
            {"language": "es", "domain": "science", "id": "a", "issn": "0185-3880"},
            {"language": "es", "domain": "science", "id": "b", "issn": "2594-1925"},
        ]
        state = {lane["id"]: {"closed": None} for lane in registry}
        with tempfile.TemporaryDirectory() as tmp:
            cat = Catalog(Path(tmp))
            proof = limited_journal_capacity(cat, registry, state, data, 0.33)
            self.assertEqual(proof[0]["minimum_other_journals_bpe8192"], 340)
            self.assertEqual(proof[0]["stock_other_journals_bpe8192"], 0)
            registry.append({"language": "es", "domain": "science", "id": "unknown"})
            state["unknown"] = {"closed": None}
            self.assertFalse(limited_journal_capacity(cat, registry, state, data, 0.33))
            cat.db.close()

    def test_projection_requires_measured_progress_and_assumes_better_efficiency(self):
        cell = ("es", "science")
        data = [{"language": "es", "domain": "science", "target": 894, "stock_train_bpe8192": 500}]
        baseline = {cell: 250}
        self.assertIsNone(project_acquisition(data, baseline, {cell: (7, 1150)}, 8))
        self.assertEqual(
            project_acquisition(data, baseline, {cell: (8, 1150)}, 8),
            {"es:science": 2000},
        )

    def test_boe_cursor_advances_by_raw_rows(self):
        class Index:
            def get(self, *args, **kwargs):
                item = "<item><identificador>BOE-A-2000-2</identificador></item>"
                return ("<response><data>" + item * 15 + "</data></response>").encode()

            def prior_origin(self, _keys):
                return True

        docs, cursor, _ = law_page(Index(), {"kind": "boe"}, 15)
        self.assertFalse(docs)
        self.assertEqual(cursor, 30)

    def test_scientific_author_metadata_has_common_identity(self):
        parser = ScienceBlocks()
        parser.feed('<meta name="citation_author" content="García, Ana">')
        parser.feed('<meta name="citation_author" content="Pérez, Juan">')
        jats = (
            b'<article><front><contrib-group><contrib contrib-type="author"><name>'
            b"<surname>Garc&#237;a</surname><given-names>Ana</given-names>"
            b"</name></contrib></contrib-group></front></article>"
        )
        self.assertIsNotNone(parser.author)
        self.assertEqual(parser.author, jats_author(jats))

    def test_additional_reserve_preserves_history(self):
        with tempfile.TemporaryDirectory() as tmp:
            ledger = Ledger(Path(tmp))
            recorded = ledger.load()["attempts"]
            ledger.reserve_external("recovery", 100_000)
            ledger.reserve_external("recovery", 100_000)
            self.assertEqual(ledger.load()["attempts"], recorded)
            self.assertEqual(Ledger.charged(ledger.load()), 100_100_000)
