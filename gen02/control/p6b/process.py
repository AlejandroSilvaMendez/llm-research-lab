"""Real-data P6.2 processing of the downloaded Spanish Gutenberg books. CPU only.

Protected rows are read as metadata and stored shingle hashes; no reserved body is opened.
"""
import collections
import json
import re
import sys
import time
import unicodedata
import zlib
from contextlib import closing
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

import catalog as p6
import historical_metadata as extra
import pg
import r1
import r2
from llm_lab.data.v2.g11_extract import clean
from llm_lab.data.v2.g12_catalog import canonical, works_key
from llm_lab.data.v2.g12_sources import chunks

ROOT = Path(__file__).resolve().parent
CONTROL = ROOT.parent
SOURCE = "project-gutenberg"
URL = "https://www.gutenberg.org/ebooks/{}"
VOLUME = re.compile(r"(?i)[,:;\s(\[-]+(?:tomo|vol(?:umen|\.)?|parte|libro)\s+(?:\d+|[ivxlc]+|primer[oa]?|segund[oa]|tercer[oa]?|cuart[oa])\b.*$|\s+\((?:\d+|[ivx]+) de (?:\d+|[ivx]+)\).*$")


def plain(text):
    folded = unicodedata.normalize("NFKD", text.casefold())
    return " ".join(re.findall(r"[^\W_]+", "".join(c for c in folded if not unicodedata.combining(c))))


def display(name):
    name = re.sub(r"\s*\([^)]*\)", "", name)
    parts = [p.strip() for p in name.split(",")]
    return f"{parts[1]} {parts[0]}" if len(parts) > 1 and parts[1] else parts[0]


def domain_of(locc):
    first = locc.split(";")[0].strip()
    if first.startswith("QA"):
        return "mathematics"
    if first[:1] in "QRST":
        return "science"
    if first.startswith("L"):
        return "education"
    return "prose"


def table_like(text):
    lines = [x for x in text.splitlines() if x.strip()]
    return sum(bool(re.search(r"(?:\.{3,}|\s)\s*\d{1,4}\.?$", x)) for x in lines) > 0.35 * len(lines)


def gather():
    rows = {r["Text#"]: r for r in pg.spanish_rows()}
    downloads = {}
    for name in ("fetch-pilot.json", "fetch-full.json"):
        downloads.update(json.loads((ROOT / name).read_text()))
    books, rights = {}, []
    for ebook in sorted(rows, key=int):
        row = rows[ebook]
        people, problems = pg.catalog_rights(row)
        title = " ".join(row["Title"].split())
        authors = [p for p in people if p["role"] == "Author"] or people
        author = display(authors[0]["name"]) if authors else ""
        got = downloads.get(ebook)
        split = None
        if not problems:
            if not got or "digest" not in got:
                problems = ["no_descargado"]
            else:
                raw = (ROOT / "responses" / got["digest"]).read_bytes()
                if r1.digest(raw) != got["digest"]:
                    raise ValueError(f"response altered: {ebook}")
                split = pg.split_book(raw)
                problems = pg.header_rights(*split, people) if split else ["sin_marcadores_de_cuerpo"]
        hard = {"obra_con_derechos_reservados", "aviso_de_derechos_posterior_a_1930"}
        decision = "admitida" if not problems else "excluida" if hard & set(problems) else "pendiente"
        translated = any(p["role"] == "Translator" for p in people)
        evidence = {"catalogo": pg.CATALOG.name, "fichero": got.get("digest") if got else None,
                    "declaracion": "cabecera del fichero: uso libre en EE. UU." if split else None,
                    "corroboracion": "todas las personas catalogadas fallecidas hasta 1955"}
        rights.append((ebook, "", title, author, URL.format(ebook), json.dumps(people, ensure_ascii=False),
                       "dominio público en EE. UU. según el editor digital, corroborado por fechas"
                       if decision == "admitida" else "sin acreditar",
                       ("traducción con traductor identificado y fallecido hasta 1955" if translated
                        else "obra catalogada sin traducción") if decision == "admitida" else "sin acreditar",
                       "transcripción de Project Gutenberg; cabecera, pie, créditos y notas del "
                       "transcriptor retirados",
                       "licencia de Project Gutenberg sobre su marca y redistribución; sin redistribución",
                       "uso personal y entrenamiento local en EE. UU.; no es certificación jurídica",
                       json.dumps(evidence, ensure_ascii=False), decision, ";".join(problems)))
        if decision == "admitida":
            books[ebook] = {"row": row, "author": author, "title": title, "split": split,
                            "digest": got["digest"]}
    return books, rights


def candidates_from(books):
    out, fragments = [], []
    for ebook, book in books.items():
        row = book["row"]
        text = clean(pg.extract(book["split"][1]))
        base_title = VOLUME.sub("", book["title"]) or book["title"]
        group = r1.digest(f"p6.2/{plain(book['author'])}|{plain(base_title)}".encode())
        url = URL.format(ebook)
        aliases = [canonical(url), works_key(book["author"], book["title"]),
                   works_key(book["author"], base_title)]
        for part, piece in enumerate(chunks(text)):
            f = r2.fragment(SOURCE, piece)
            info = {"source": SOURCE, "language": "es", "domain": domain_of(row["LoCC"]), "url": url,
                    "ebook": ebook, "part": part, "title": book["title"], "locc": row["LoCC"],
                    "license": "public-domain-US:project-gutenberg+contributors-died-by-1955",
                    "proof": [url], "revision": book["digest"], "attribution": f"{book['author']}, "
                    f"«{book['title']}», Project Gutenberg #{ebook}", "aliases": aliases,
                    "author": book["author"]}
            out.append({"ledger_id": f"{ebook}:{part:03d}", "ebook": ebook, "group_id": group,
                        "source": SOURCE, "language": "es", "domain": info["domain"],
                        "author": book["author"], "info": info, "text": piece, "reasons": []})
            fragments.append(f)
    return out, fragments


def build_guard(source):
    guard = p6.Protection()
    for path, expected, scope in p6.protected_inputs():
        guard.registry(path, expected, scope)
    p6.historic_holds(source, guard)
    extra.load_extra(guard)
    return guard


def protected_ebooks(guard):
    """Gutenberg ebook numbers named by any protected alias or evaluation registry source."""
    found = set()
    texts = list(guard.exact["alias"])
    for path, expected, _ in p6.protected_inputs():
        for entry in json.loads(path.read_text("utf-8"))["entries"]:
            texts += [str(entry.get(k) or "") for k in ("source_url", "id", "group")]
            texts += list(entry.get("aliases") or [])
    for value in texts:
        if "gutenberg" in value.casefold():
            found.update(re.findall(r"(?:ebooks?|epub|files|gutenberg[:#/ -])[/:#]?\s*(\d{2,6})", value.casefold()))
    return found


def metadata_stage(candidates, fragments, source, history, policy):
    guard = build_guard(source)
    named = protected_ebooks(guard)
    base, old = r1.Index(r1.readonly(CONTROL / "work/catalog.sqlite")), r1.Index(history)
    held = set()
    for name in ("validation", "test_reserved"):
        for line in (CONTROL / f"records/{name}-ids.tsv").read_text().splitlines():
            held.add(line.split("\t")[1])
    for c, f in zip(candidates, fragments):
        row = {"id": f["id"], "group_id": c["group_id"], "content_hash": f["content_hash"],
               "fingerprint": f["fingerprint"]}
        if guard.metadata_matches(row, c["info"]) or c["ebook"] in named:
            c["reasons"].append(("rechazo", "grupo_protegido"))
        for key in c["info"]["aliases"]:
            for index in (base, old):
                if index.db.execute("SELECT 1 FROM excluded WHERE key=?", (key,)).fetchone():
                    c["reasons"].append(("rechazo", "origen_excluido"))
                root = index.alias_root(key)
                if root is None:
                    continue
                splits = index.group_splits(root)
                if splits - {"train"} or root in held:
                    c["reasons"].append(("rechazo", "alias_protegido"))
        text = c["text"]
        codes = r1.quality({"text": text, "url": c["info"]["url"], "language": "es"}, text, policy)
        if table_like(text):
            codes.append("indice_o_tabla")
        c["reasons"] += [("rechazo", code) for code in codes]
    return {"keys": {f"{a}|{b}": n for (a, b), n in guard.origins.items()},
            "protected_ebooks_named": len(named)}


def protected_stream(base, history, counts):
    """Stored shingle hashes of everything outside TRAIN, plus evaluation registries."""
    def unpacked(rows, label):
        for row in rows:
            if row[0]:
                counts[label] += 1
                yield np.frombuffer(zlib.decompress(row[0]), dtype=">u8").astype(np.uint64)
    yield from unpacked(base.execute("SELECT shingles FROM documents WHERE split IS NOT 'train'"), "ds3_no_train")
    for name in ("validation", "test_reserved"):
        for line in (CONTROL / f"records/{name}-ids.tsv").read_text().splitlines():
            identity = line.split("\t")[0]
            yield from unpacked(base.execute("SELECT shingles FROM documents WHERE id=?", (identity,)),
                                "ds3_" + name)
    yield from unpacked(history.execute("SELECT shingles FROM documents WHERE split IS NOT 'train'"), "ds2_no_train")
    for path in extra.DS2_EARLY:
        with closing(r1.readonly(path)) as db:
            yield from unpacked(db.execute("SELECT shingles FROM documents "
                                           "WHERE split IN ('validation','test','test_reserved','blind')"),
                                "ds2_anteriores")
    for path, expected, scope in p6.protected_inputs():
        for entry in json.loads(path.read_text("utf-8"))["entries"]:
            if entry.get("shingles"):
                counts[scope] += 1
                yield np.array(entry["shingles"], dtype=np.uint64)
            else:
                counts[scope + " sin shingles"] += 1


def training_stream(source, counts):
    for sql in ("SELECT shingles FROM main.documents WHERE split='train' AND id IN (SELECT id FROM base_eligible)",
                "SELECT shingles FROM add1.documents WHERE split='train'"):
        for row in source.execute(sql):
            counts["documentos_de_entrenamiento"] += 1
            yield np.frombuffer(zlib.decompress(row[0]), dtype=">u8").astype(np.uint64)


def main():
    started = time.time()
    run_build = __import__("run_build")
    policy = json.loads((CONTROL / "work/extra/config/gen01-g12-policy.json").read_text())
    tpath = run_build.TOKENIZER
    assert r1.sha_file(tpath) == "1f676a25f594728fcd2c13c8d764cdd9702f47274d96f1cd2d48f179605d7c42"
    tokenizer = Tokenizer.from_file(str(tpath))
    books, rights = gather()
    print("libros admitidos por derechos", len(books),
          collections.Counter(r[12] for r in rights), flush=True)
    candidates, fragments = candidates_from(books)
    print("fragmentos", len(candidates), f"{time.time()-started:.0f}s", flush=True)
    groups = {}
    for c in candidates:
        groups[c["ebook"]] = c["group_id"]
    rights = [(r[0], groups.get(r[0], ""), *r[2:]) for r in rights]
    counts = collections.Counter()
    history = r1.readonly(p6.DS2)
    with closing(r1.combined(p6.R1)) as source:
        meta_log = metadata_stage(candidates, fragments, source, history, policy)
        print("metadatos y calidad listos", f"{time.time()-started:.0f}s", flush=True)
        base = r1.readonly(CONTROL / "work/catalog.sqlite")
        index, screened, references = r2.screen(
            fragments, protected_stream(base, history, counts), training_stream(source, counts))
    print("cribado", references, dict(counts), f"{time.time()-started:.0f}s", flush=True)
    for batch in range(0, len(candidates), 256):
        part = candidates[batch:batch + 256]
        for c, enc in zip(part, tokenizer.encode_batch([c["text"] for c in part], add_special_tokens=False)):
            c["tokens"] = len(enc.ids)
    parents = {"base_catalog_sha256": p6.PINS[CONTROL / "work/catalog.sqlite"],
               "r1_manifest_sha256": p6.PINS[p6.R1 / "manifest.json"],
               "history_catalog_sha256": p6.PINS[p6.DS2],
               "gutenberg_catalog_sha256": r1.sha_file(pg.CATALOG),
               "code_sha256": {n: r1.sha_file(ROOT / n) for n in ("pg.py", "process.py", "r2.py")}}
    meta = {"proteccion": {"referencias": dict(counts), "metadatos": meta_log,
                           "reglas": {"contencion": r2.PROTECTED_CONTAINMENT, "jaccard": r2.JACCARD,
                                      "racha_5gramas": r2.RUN, "cubierto": r2.COVERED,
                                      "edicion_duplicada": r2.GROUP_DUPLICATE}}}
    manifest = r2.build(ROOT, parents, candidates, index, screened, rights, meta)
    print(json.dumps(manifest["counts"], ensure_ascii=False))
    print("segundos", round(time.time() - started))


if __name__ == "__main__":
    main()
