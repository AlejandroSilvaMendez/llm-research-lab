"""P6.2 synthetic CPU tests: bounded transfer, rights, screening, transaction, three-part reader."""
import io
import json
import random
import sqlite3
import time

import numpy as np
import pytest

import acquire_net
import pg
import process
import r1
import r2
from llm_lab.data.v2.g12_catalog import SCHEMA, pack


class Response(io.BytesIO):
    def __init__(self, body, headers=None):
        super().__init__(body)
        self.status, self.headers = 200, headers or {}


class Opener:
    def __init__(self, body):
        self.body, self.calls = body, 0

    def open(self, request, timeout):
        self.calls += 1
        assert "Silva" not in request.get_header("User-agent")
        return Response(self.body)


def net(tmp_path, opener, **kw):
    (tmp_path / "phase-start").write_text(str(int(time.time())))
    return acquire_net.Transfer(root=tmp_path, opener=opener, **kw)


URL = "https://gutenberg.pglaf.org/cache/epub/1/pg1.txt"


def test_transfer_is_bounded_and_resumes_from_cache(tmp_path):
    opener = Opener(b"x" * 100)
    t = net(tmp_path, opener)
    t.fetch(URL, source="s", kind="body", maximum=200)
    t.close()
    t = net(tmp_path, opener)
    t.fetch(URL, source="s", kind="body", maximum=200)
    assert opener.calls == 1
    with pytest.raises(ValueError):
        t.fetch(URL + "?big", source="s", kind="body", maximum=50)
    assert not list((tmp_path / "responses").glob(".attempt-*"))


def test_transfer_ceiling_and_deadline(tmp_path):
    t = net(tmp_path, Opener(b"x"), limit=1000)
    with pytest.raises(acquire_net.LimitReached):
        t.fetch(URL, source="s", kind="body", maximum=500)
    t.deadline = time.time() - 1
    with pytest.raises(acquire_net.LimitReached):
        t.fetch(URL, source="s", kind="body", maximum=500)


def row(authors, locc="PQ"):
    return {"Authors": authors, "LoCC": locc}


@pytest.mark.parametrize("authors,locc,ok", [
    ("Alas, Leopoldo, 1852-1901", "PQ", True),
    ("Alguien, Ana, 1900-1980", "PQ", False),
    ("Alguien, Ana", "PQ", False),
    ("", "PQ", False),
    ("Hugo, Victor, 1802-1885", "PR", False),
    ("Hugo, Victor, 1802-1885; Perez, Juan, 1850-1920 [Translator]", "PR", True),
    ("Hugo, Victor, 1802-1885; Perez, Juan [Translator]", "PR", False),
])
def test_catalog_rights(authors, locc, ok):
    assert (not pg.catalog_rights(row(authors, locc))[1]) is ok


def test_header_rights():
    good = "This ebook is for the use of anyone anywhere in the United States\nLanguage: Spanish\n"
    people = pg.contributors("Alas, Leopoldo, 1852-1901")
    assert pg.header_rights(good, "Capítulo uno. Traducida al francés.", people) == []
    assert pg.header_rights("Language: Spanish\n", "x", people)
    assert pg.header_rights(good, "**This is a COPYRIGHTED Project Gutenberg Etext**", people)
    assert pg.header_rights(good, "Versión castellana de la obra", people)
    assert pg.header_rights(good, "Copyright 1998 R. S. Rudder", people)


def test_extraction_drops_production_material():
    body = ("Nota del transcriptor\n\nse corrigieron erratas\n\nuno\n\ndos\n\ntres\n\n"
            "La casa era\ngrande y _vieja_.\n\n[Ilustración]\n\nProduced by volunteers")
    out = pg.extract(body)
    assert "La casa era grande y vieja." in out and "erratas" not in out and "Produced" not in out


WORDS = [f"w{n}" for n in range(4000)]


def prose(seed, n=300):
    return " ".join(random.Random(seed).choices(WORDS, k=n))


def candidate(seed, text=None, ebook=None, group=None):
    text = text or prose(seed)
    f = r2.fragment(process.SOURCE, text)
    ebook = ebook or str(seed)
    return {"ledger_id": f"{ebook}:{seed}", "ebook": ebook, "group_id": group or f"g{ebook}",
            "source": process.SOURCE, "language": "es", "domain": "prose", "author": "A",
            "info": {"ebook": ebook}, "text": text, "reasons": [], "tokens": 10}, f


def run(items, protected=(), training=()):
    cands, frags = [c for c, _ in items], [f for _, f in items]
    refs = lambda texts: [r2.fragment("x", t)["values"] for t in texts]  # noqa: E731
    index, screened, _ = r2.screen(frags, refs(protected), refs(training))
    return cands, index, screened


def states(items, **kw):
    cands, index, screened = run(items, **kw)
    return [r2.verdict(r) for r in r2.decide(cands, screened, index)]


def test_protected_containment_taints_the_whole_work():
    a, b = candidate(1, ebook="7"), candidate(2, ebook="7")
    got = states([a, b, candidate(3)], protected=[prose(1)])
    assert got[0] == ("rechazado", "contencion_con_protegido")
    assert got[1][0] == "rechazado" and got[2][0] == "aceptado"


def test_thirteen_word_window_is_pending_and_twelve_is_not():
    long_ = prose(10, 2000)
    quote = " ".join(long_.split()[:13])
    short = " ".join(long_.split()[:12])
    other = prose(11, 3000)
    with_quote = candidate(20, prose(20) + " " + quote)
    without = candidate(21, prose(21) + " " + short + " zzz")
    got = states([with_quote, without], protected=[quote + " " + other, short + " " + other])
    assert got[0] == ("pendiente", "posible_13gram_con_protegido")
    assert got[1][0] == "aceptado"


def test_training_and_edition_duplicates():
    got = states([candidate(1), candidate(2), candidate(3, prose(2) + " cola", "9")],
                 training=[prose(1)])
    assert got[0] == ("rechazado", "ya_presente_en_entrenamiento")
    assert got[1][0] == "aceptado"
    assert got[2][0] == "rechazado"


def rights_row(ebook, decision="admitida"):
    return (ebook, "g", "t", "a", "u", "[]", "x", "x", "x", "x", "x", "{}", decision, "")


def built(tmp_path, **kw):
    cands, index, screened = run([candidate(1), candidate(2), candidate(3)])
    parents = {"r1_manifest_sha256": "0"}
    return r2.build(tmp_path, parents, cands, index, screened,
                    [rights_row(c["ebook"]) for c in cands], {}, **kw)


def test_interruption_leaves_no_certified_catalog_and_second_build_is_refused(tmp_path):
    with pytest.raises(KeyboardInterrupt):
        built(tmp_path, interrupt=2)
    assert not (tmp_path / r2.DATASET).exists()
    with pytest.raises(r2.Refused):
        r2.load(tmp_path / (r2.DATASET + ".staging"))
    assert built(tmp_path)["counts"]["documents"] == 3
    with pytest.raises(r2.Refused):
        built(tmp_path)


def test_missing_rights_blocks_certification(tmp_path):
    cands, index, screened = run([candidate(1)])
    with pytest.raises(r2.Refused):
        r2.build(tmp_path, {}, cands, index, screened, [rights_row("1", "pendiente")], {})
    assert not (tmp_path / r2.DATASET).exists()


def test_altered_blob_is_detected(tmp_path):
    manifest = built(tmp_path)
    folder = tmp_path / r2.DATASET
    path = next((folder / "blobs").iterdir())
    path.chmod(0o600)
    path.write_bytes(path.read_bytes() + b"!")
    with pytest.raises(r2.Refused):
        r2.verify(folder, manifest)


def small(path, name, split="train"):
    db = sqlite3.connect(path)
    db.executescript(SCHEMA)
    db.execute("INSERT INTO documents(id,fingerprint,group_id,source,language,domain,author,info,shingles,"
               "bytes,content_hash,split,tokens) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
               (name, name, name, "s", "es", "prose", "", "{}", pack({1}), 1, name, split, 1))
    db.commit()
    db.close()


def test_reader_combines_three_components_and_pins_r1(tmp_path):
    small(tmp_path / "base.sqlite", "base")
    one = tmp_path / "r1"
    one.mkdir()
    small(one / "additions.sqlite", "one")
    spec = {"base": {"catalog": str(tmp_path / "base.sqlite"), "sha256": r1.sha_file(tmp_path / "base.sqlite"),
                     "selection": None},
            "additions": {"catalog": "additions.sqlite", "sha256": r1.sha_file(one / "additions.sqlite")}}
    (one / "manifest.json").write_text(json.dumps(spec))
    (one / "COMPLETE").write_text(r1.sha_file(one / "manifest.json"))
    cands, index, screened = run([candidate(1)])
    r2.build(tmp_path, {"r1_manifest_sha256": r1.sha_file(one / "manifest.json")}, cands, index,
             screened, [rights_row("1")], {})
    db = r2.combined(tmp_path / r2.DATASET, one)
    assert sorted(r["origin"] for r in db.execute("SELECT * FROM r2_train")) == \
        ["adiciones", "adiciones_r2", "base"]
    db.close()
    (one / "manifest.json").write_text(json.dumps(spec) + " ")
    with pytest.raises(r2.Refused):
        r2.combined(tmp_path / r2.DATASET, one)


def test_inverted_index_matches_set_arithmetic():
    items = [candidate(1), candidate(2)]
    ref = prose(1, 150) + " " + prose(2)
    _, index, screened = run(items, protected=[ref])
    other = set(r2.fragment("x", ref)["values"].tolist())
    for (c, f), s in zip(items, screened):
        mine = set(f["values"].tolist())
        assert np.isclose(s["protected_containment"], len(mine & other) / min(len(mine), len(other)))
