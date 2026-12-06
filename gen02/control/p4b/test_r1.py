"""Synthetic CPU tests of the P4b recovery tool. No real corpus, page or catalog is read."""
import hashlib
import json
import random
import sqlite3
from pathlib import Path

import pytest

import r1
from llm_lab.data.v2.g12_catalog import (SCHEMA, bands, minhash, pack, token_words, word_shingles,
                                         works_key)
from llm_lab.data.v2.g12_sources import Blocks, chunks
from llm_lab.data.v2.gen02_sources import eligible

POLICY = json.loads((Path.home() / "llm-lab-control/work/extra/config/gen01-g12-policy.json").read_text())
WORDS = ("river garden letter window morning captain village silver harbour winter doctor "
         "orchard lantern carriage meadow island sister journey market tower").split()


def prose(seed, sentences=60):
    """Low-overlap English-like text: independent works must not share 5-grams by template."""
    rng = random.Random(seed)
    stop = "the of and to in that was he it his her with for on as had not".split()
    return " ".join(
        "The " + " ".join(rng.choice(stop) if n % 2 else f"{rng.choice(WORDS)}" for n in range(20))
        + f" {rng.randrange(900)}." for _ in range(sentences))


def make_pages(work, text, *, warning=True, extra=""):
    credits = (
        f'<link rel="canonical" href="{work}" /><h1 property="schema:name">Title</h1>'
        '<a property="schema:author"><span property="schema:name">Some Author</span></a>'
        + (f'<p class="us-pd-warning">{r1.US_WARNING} It may still be under copyright in other '
           'countries.</p>' if warning else "")
        + f'<p>Content produced by or for Standard Ebooks is dedicated via <a href="{r1.CC0}">CC0</a>.</p>'
        + extra)
    single = (
        f'<html><body><section id="chapter-1" epub:type="chapter"><p>{text}</p></section>'
        f'<section id="uncopyright"><p>The {r1.US_COLOPHON}. CC0 1.0 Universal Public Domain '
        'Dedication.</p></section></body></html>')
    return credits.encode(), single.encode()


def parsed(single):
    parser = Blocks("se")
    parser.feed(single.decode())
    return "".join(parser.text)


class World:
    def __init__(self, root):
        self.root = root
        (root / "blobs").mkdir()
        (root / "http").mkdir()
        (root / "out").mkdir()
        self.attempts = []
        self.gen01 = {}
        self.ids = {}
        for name in ("ds2", "ds3"):
            db = sqlite3.connect(root / f"{name}.sqlite")
            db.executescript(SCHEMA)
            db.close()

    def page(self, url, data):
        (self.root / "http" / hashlib.sha256(url.encode()).hexdigest()).write_bytes(data)
        self.attempts.append({"url": url, "status": "ok", "sha256": r1.digest(data)})

    def insert(self, db_name, row):
        db = sqlite3.connect(self.root / f"{db_name}.sqlite")
        with db:
            db.execute("INSERT INTO documents VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", row[0])
            db.execute("INSERT OR IGNORE INTO groups VALUES (?,?)", (row[0][2],) * 2)
            for alias in row[1]:
                db.execute("INSERT OR IGNORE INTO aliases VALUES (?,?)", (alias, row[0][2]))
            db.executemany("INSERT OR IGNORE INTO bands VALUES (?,?)",
                           ((k, row[0][0]) for k in row[2]))
        db.close()

    def row(self, work, text, split, label, revision, *, url=None, alias=(), group=None):
        words = token_words(text)
        fingerprint = r1.digest(" ".join(words).encode())
        identity = r1.digest((r1.SOURCE + "\n" + fingerprint).encode())
        url = url or work + "/text/single-page"
        aliases = ["origin:" + work, works_key(*work.split("/")[-2:]), r1.canonical(url), *alias]
        info = {"source": r1.SOURCE, "language": "en", "domain": "prose", "url": url,
                "license": label, "proof": [work], "revision": revision, "attribution": "x",
                "aliases": aliases, "author": work.split("/")[-2]}
        values = word_shingles(words)
        data = text.encode()
        record = (identity, fingerprint, group or r1.digest(min(aliases).encode()), r1.SOURCE, "en",
                  "prose", info["author"], None, None, None, json.dumps(info), pack(values),
                  len(data), r1.digest(data), split, None)
        return record, aliases, bands(minhash(values))

    def base_row(self, *args, **kwargs):
        record, aliases, keys = self.row(*args, **kwargs)
        return (*record[:3], "other-source", *record[4:]), aliases, keys

    def work(self, slug, seed, *, split="train", label=r1.COMPOSITE, warning=True, snapshot=True,
             text=None, cache=True, extra="", **options):
        work = r1.SE + slug
        credits, single = make_pages(work, text or prose(seed), warning=warning, extra=extra)
        body = parsed(single)
        fragment = next(iter(chunks(body)))
        revision = r1.digest(body.encode() if label == r1.CC0 else single)
        row = self.row(work, fragment, split, label, revision, **options)
        if cache:
            self.page(work, credits)
            self.page(work + "/text/single-page", single)
        self.insert("ds2", row)
        identity = row[0][0]
        (self.root / "blobs" / identity).write_bytes(fragment.encode())
        if split == "train" and snapshot:
            self.gen01[identity] = len(fragment.split())
        self.ids[slug] = identity
        return row, fragment

    def cfg(self):
        journal = self.root / "journal.json"
        journal.write_text(json.dumps({"attempts": self.attempts}))
        return {
            "base": self.root / "ds3.sqlite", "base_sha256": r1.sha_file(self.root / "ds3.sqlite"),
            "history": self.root / "ds2.sqlite",
            "history_sha256": r1.sha_file(self.root / "ds2.sqlite"),
            "blobs": self.root / "blobs", "pages": [(self.root / "http", journal)],
            "out": self.root / "out", "policy": POLICY, "count": lambda t: len(t.split()),
            "gen01_train": self.gen01,
        }


@pytest.fixture
def world(tmp_path):
    return World(tmp_path)


def ledger(world):
    db = r1.readonly(world.root / "out" / r1.DATASET / "additions.sqlite")
    names = {v: k for k, v in world.ids.items()}
    return {names[r["id"]]: (r["decision"], json.loads(r["reasons"]), r["recovery_group"])
            for r in db.execute("SELECT * FROM ledger")}


def run(world):
    cfg = world.cfg()
    return cfg, r1.build(cfg)


def test_minhash_matches_the_engine():
    values = word_shingles(token_words(prose(5, 20)))
    assert r1.fast_minhash(values) == minhash(values)


def test_accepts_both_groups_without_touching_global_eligibility(world):
    world.work("ann-author/first-book", 1)
    world.work("bob-author/second-book", 2, label=r1.CC0, snapshot=False)
    sources = {p: r1.sha_file(p) for p in (world.root / "blobs").iterdir()}
    cfg, manifest = run(world)
    result = ledger(world)
    assert result["ann-author/first-book"] == ("aceptado", [], "A")
    assert result["bob-author/second-book"] == ("aceptado", [], "B")
    assert manifest["counts"]["documents"] == 2
    assert not eligible({"license": r1.COMPOSITE, "aliases": ["a"], "attribution": "a",
                         "revision": "r", "proof": ["p"], "source": r1.SOURCE})
    assert {p: r1.sha_file(p) for p in (world.root / "blobs").iterdir()} == sources
    assert all(p.stat().st_nlink == 1 for p in (cfg["out"] / r1.DATASET / "blobs").iterdir())
    db = r1.combined(cfg["out"] / r1.DATASET)
    assert db.execute("SELECT count(*) FROM r1_train WHERE origin='adiciones'").fetchone()[0] == 2


def test_reserved_works_and_their_pages(world):
    held, text = world.work("cara-author/held-book", 3, split="validation")
    world.work("dan-author/sibling", 4, group=held[0][2])
    world.work("eve-author/copy", 5, text=text.replace("number", "number", 1) + " Added end.")
    world.work("fay-author/held-book", 6)
    world.work("gus-author/aliased", 7, alias=[held[1][0]])
    cfg, manifest = run(world)
    result = ledger(world)
    assert "cara-author/held-book" not in result  # never a candidate
    assert result["dan-author/sibling"][0] == "rechazado"
    assert "grupo_reservado" in result["dan-author/sibling"][1]
    assert "casi_duplicado_de_reservado" in result["eve-author/copy"][1]
    assert "contencion_con_reservado" in result["eve-author/copy"][1]
    assert result["fay-author/held-book"][:2] == ("pendiente", ["equivalencia_dudosa_titulo_igual_a_reservado"])
    assert "alias_reservado" in result["gus-author/aliased"][1]
    assert manifest["counts"]["reserved_fragments_excluded"] == 1
    pages = r1.Pages(cfg["pages"], [r1.SE + "cara-author/held-book/text/single-page"])
    with pytest.raises(r1.Refused):
        pages.get(r1.SE + "cara-author/held-book")


@pytest.mark.parametrize("options,reason", [
    ({"warning": False}, "derechos_pendientes"),
    ({"cache": False}, "derechos_pendientes"),
    ({"label": "all-rights-reserved"}, "licencia_no_admitida"),
])
def test_licence_without_evidence(world, options, reason):
    world.work("hal-author/book", 8, **options)
    run(world)
    decision, reasons, _ = ledger(world)["hal-author/book"]
    assert decision != "aceptado" and reason in reasons


def test_contradiction_is_pending_but_a_note_about_other_parts_is_not(world):
    world.work("ida-author/contradicted", 9,
               extra='<p class="us-pd-warning">This book is not in the United States public domain.</p>')
    world.work("jon-author/partial", 10, extra="<p>Two poems are not yet in the U.S. public domain.</p>")
    run(world)
    result = ledger(world)
    assert result["ida-author/contradicted"][0] == "pendiente"
    assert result["jon-author/partial"][0] == "aceptado"


def test_duplicates_against_base_and_among_additions(world):
    row, text = world.work("kim-author/exact", 11)
    world.insert("ds3", world.base_row(r1.SE + "other/exact-elsewhere", text, "train", r1.CC0, "r"))
    _, near = world.work("lee-author/near", 12)
    world.insert("ds3", world.base_row(r1.SE + "other/near-elsewhere", near + " Extra words.", "train",
                                  r1.CC0, "r"))
    _, twin = world.work("max-author/one", 13)
    world.work("ned-author/two", 14, text=twin + " Another ending here.")
    run(world)
    result = ledger(world)
    assert "duplicado_exacto_en_ds3" in result["kim-author/exact"][1]
    assert "casi_duplicado_en_ds3" in result["lee-author/near"][1]
    pair = [result["max-author/one"], result["ned-author/two"]]
    assert sorted(p[0] for p in pair) == ["aceptado", "rechazado"]
    assert any("casi_duplicado_entre_adiciones" in p[1] for p in pair)


def test_protected_alias_and_excluded_origin(world):
    row, _ = world.work("oli-author/shadowed", 15)
    shadow = world.base_row(r1.SE + "other/shadow", prose(99), "quarantined", r1.CC0, "r",
                       alias=[row[1][1]])
    world.insert("ds3", shadow)
    db = sqlite3.connect(world.root / "ds3.sqlite")
    with db:
        db.execute("UPDATE aliases SET group_id=? WHERE key=?", (shadow[0][2], row[1][1]))
    db.close()
    other, _ = world.work("pat-author/excluded", 16)
    db = sqlite3.connect(world.root / "ds3.sqlite")
    with db:
        db.execute("INSERT INTO excluded VALUES (?)", (other[1][2],))
    db.close()
    run(world)
    result = ledger(world)
    assert "alias_protegido_ds3" in result["oli-author/shadowed"][1]
    assert "origen_excluido" in result["pat-author/excluded"][1]


def test_altered_fragment_and_wrong_provenance(world):
    world.work("quy-author/altered", 17)
    path = world.root / "blobs" / world.ids["quy-author/altered"]
    path.write_bytes(path.read_bytes() + b" tampered")
    world.work("rex-author/elsewhere", 18, url="https://example.org/book")
    row, _ = world.work("sam-author/revision", 19)
    db = sqlite3.connect(world.root / "ds2.sqlite")
    with db:
        info = json.loads(row[0][10])
        info["revision"] = "0" * 64
        db.execute("UPDATE documents SET info=? WHERE id=?", (json.dumps(info), row[0][0]))
    db.close()
    run(world)
    result = ledger(world)
    assert "fragmento_alterado" in result["quy-author/altered"][1]
    assert result["rex-author/elsewhere"][0] == "rechazado"
    assert "procedencia_incorrecta" in result["rex-author/elsewhere"][1]
    assert result["sam-author/revision"][0] == "pendiente"


def test_every_candidate_is_accounted_for(world):
    world.work("tom-author/good", 20)
    world.work("uma-author/bad", 21, warning=False)
    world.work("vic-author/filtered", 22, text=prose(22) + " The squad was in the town.")
    _, manifest = run(world)
    decisions = manifest["counts"]["decisions"]
    assert decisions == {"aceptado": 1, "pendiente": 1, "rechazado": 1}
    assert sum(decisions.values()) == manifest["counts"]["candidates"] == 3


def test_second_insertion_is_refused(world):
    world.work("wes-author/book", 23)
    cfg, _ = run(world)
    with pytest.raises(r1.Refused, match="second insertion"):
        r1.build(cfg)


def test_interruption_leaves_nothing_certified(world):
    for n in range(4):
        world.work(f"xan-author/book-{n}", 30 + n)
    cfg = world.cfg()
    with pytest.raises(KeyboardInterrupt):
        r1.build(cfg, interrupt=2)
    assert not (cfg["out"] / r1.DATASET).exists()
    staging = cfg["out"] / (r1.DATASET + ".staging")
    with pytest.raises(r1.Refused, match="incomplete"):
        r1.load(staging)
    db = sqlite3.connect(staging / "additions.sqlite")
    assert db.execute("SELECT count(*) FROM documents").fetchone()[0] == 0  # rolled back
    db.close()
    manifest = r1.build(cfg)
    assert manifest["counts"]["documents"] == 4
    assert (cfg["out"] / (r1.DATASET + ".interrupted-1")).is_dir()


def test_alteration_after_certification_and_changed_base(world):
    world.work("yan-author/book", 40)
    cfg, _ = run(world)
    final = cfg["out"] / r1.DATASET
    assert r1.load(final)
    target = final / "additions.sqlite"
    target.chmod(0o600)
    target.write_bytes(target.read_bytes() + b"x")
    with pytest.raises(r1.Refused, match="altered"):
        r1.load(final)
    cfg["base_sha256"] = "0" * 64
    cfg["out"] = world.root / "out2"
    cfg["out"].mkdir()
    with pytest.raises(r1.Refused, match="certified"):
        r1.build(cfg)


def test_token_count_mismatch_is_not_certified(world):
    world.work("zed-author/book", 41)
    world.gen01[world.ids["zed-author/book"]] += 1
    cfg = world.cfg()
    with pytest.raises(r1.Refused, match="token counts"):
        r1.build(cfg)
    assert not (cfg["out"] / r1.DATASET).exists()


def selection(world, held_doc, flagged_doc, plain_doc):
    candidates = world.root / "candidates.jsonl"
    candidates.write_text("".join(
        json.dumps({"id": d[0], "group": d[2], "quality": q}) + "\n"
        for d, q in ((held_doc, None), (flagged_doc, "stub"), (plain_doc, None))))
    held = world.root / "held.tsv"
    held.write_text(f"{held_doc[0]}\t{held_doc[2]}\t{held_doc[13]}\ten\n")
    return {"candidates": (candidates, r1.sha_file(candidates)), "held": [(held, r1.sha_file(held))]}


def base_documents(world):
    rows = [world.base_row(r1.SE + f"other/base-{n}", prose(200 + n), "train", r1.CC0, "r")
            for n in range(3)]
    for row in rows:
        world.insert("ds3", row)
    return [row[0] for row in rows]


def test_combined_view_leaves_out_base_holdouts_and_flagged_rows(world):
    held, flagged, plain = base_documents(world)
    world.work("abe-author/book", 50)
    cfg = world.cfg()
    cfg["base_selection"] = selection(world, held, flagged, plain)
    r1.build(cfg)
    db = r1.combined(cfg["out"] / r1.DATASET)
    ids = {r[0] for r in db.execute("SELECT id FROM r1_train")}
    assert ids == {plain[0], world.ids["abe-author/book"]}


def test_candidate_in_a_base_holdout_group_is_rejected_and_altered_list_refused(world):
    held, flagged, plain = base_documents(world)
    world.work("bea-author/book", 51, group=held[2])
    cfg = world.cfg()
    cfg["base_selection"] = selection(world, held, flagged, plain)
    r1.build(cfg)
    assert "reservado_validacion_o_test_ds3" in ledger(world)["bea-author/book"][1]
    cfg["base_selection"]["held"][0][0].write_text("")
    with pytest.raises(r1.Refused, match="altered"):
        r1.combined(cfg["out"] / r1.DATASET)
