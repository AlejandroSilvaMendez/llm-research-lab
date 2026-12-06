"""P4b: certified recovery of Standard Ebooks TRAIN fragments into a separate additions catalog.

DATASET-0003-R1 = certified DATASET-0003 (read only, referenced by hash) + this catalog.
Sources are opened with mode=ro&immutable=1; blobs are copied, never linked. Candidates come
only from `split='train'` rows of the DATASET-0002 catalog; reserved rows contribute metadata
and stored shingle hashes only. The engine's global `eligible()` is not modified.
"""
import collections
import hashlib
import html
import json
import os
import re
import sqlite3
from pathlib import Path

import numpy as np

from llm_lab.data.v2.g11_extract import MODEL_DISCLOSURE, RIGHTS_ALERT, clean, language_guess, pii_flags
from llm_lab.data.v2.g12_catalog import (BENCHMARK, MASK, PERM, SCHEMA, Catalog, bands, canonical,
                                         jaccard, pack, token_words, unpack, word_shingles)
from llm_lab.data.v2.g12_sources import Blocks, chunks
from llm_lab.data.v2.gen02_sources import eligible

DATASET = "DATASET-0003-R1"
SOURCE = "standard-ebooks"
COMPOSITE = "primary-text-public-domain+edition-CC0"
CC0 = "https://creativecommons.org/publicdomain/zero/1.0/"
SE = "https://standardebooks.org/ebooks/"
CONTAINMENT_LIMIT = 0.10
US_WARNING = "This ebook is thought to be free of copyright restrictions in the United States."
US_COLOPHON = "writing and artwork in this ebook are believed to be in the United States public domain"
CONTRADICTION = re.compile(
    r"(?i)not (?:yet )?in the (?:U\.S\.|United States) public domain|"
    r"(?:is|remains) (?:still )?under copyright in the United States")
POLICY = {
    "decided": "2026-12, propietario del proyecto",
    "scope": "uso personal y entrenamiento local en Texas, Estados Unidos",
    "jurisdiction": "Estados Unidos",
    "evidence": "la declaración de Standard Ebooks basta para la admisión interna",
    "limits": "sin publicación de corpus, pesos ni checkpoints; distribuir o ampliar territorio "
              "exige revisión aparte; no es certificación jurídica; no se extiende a otras fuentes",
}
RIGHTS_SQL = """
CREATE TABLE rights(work TEXT PRIMARY KEY, group_id TEXT NOT NULL, title TEXT, author TEXT,
    url TEXT, publisher_status TEXT, jurisdiction TEXT NOT NULL, historical_label TEXT,
    original_text_status TEXT, editorial_license TEXT, evidence TEXT NOT NULL,
    decision TEXT NOT NULL, reason TEXT NOT NULL);
CREATE TABLE ledger(id TEXT PRIMARY KEY, group_id TEXT NOT NULL, work TEXT NOT NULL,
    recovery_group TEXT NOT NULL, tokens INTEGER, bytes INTEGER NOT NULL,
    historical_label TEXT NOT NULL, decision TEXT NOT NULL, primary_reason TEXT NOT NULL,
    reasons TEXT NOT NULL);
"""


class Refused(Exception):
    pass


def digest(data):
    return hashlib.sha256(data).hexdigest()


def sha_file(path):
    value = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 22), b""):
            value.update(block)
    return value.hexdigest()


def readonly(path):
    db = sqlite3.connect(f"file:{path}?mode=ro&immutable=1", uri=True)
    db.row_factory = sqlite3.Row
    return db


A = np.array([a for a, _ in PERM], dtype=np.uint64)[:, None]
B = np.array([b for _, b in PERM], dtype=np.uint64)[:, None]
assert MASK == 2**64 - 1


def fast_minhash(values):
    """Same result as the engine's `minhash` (uint64 arithmetic wraps modulo 2**64)."""
    v = np.fromiter(values, dtype=np.uint64, count=len(values))[None, :]
    with np.errstate(over="ignore"):
        return tuple(int(x) for x in (A * v + B).min(axis=1))


def strip(fragment):
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", fragment))).strip()


def work_of(url):
    return url.removesuffix("/text/single-page")


def title_slug(work):
    parts = work.removeprefix(SE).split("/")
    return parts[1] if len(parts) > 1 else parts[0]


class Pages:
    """Locally cached pages, checked against the transfer journal. Reserved URLs are refused."""

    def __init__(self, stores, denied):
        self.denied = {work_of(u) for u in denied}
        self.stores = []
        for folder, journal in stores:
            seen = collections.defaultdict(set)
            for attempt in json.loads(Path(journal).read_text("utf-8"))["attempts"]:
                if attempt.get("status") == "ok" and attempt.get("sha256"):
                    seen[attempt["url"]].add(attempt["sha256"])
            self.stores.append((Path(folder), seen))

    def get(self, url):
        if work_of(url) in self.denied:
            raise Refused("page of a reserved work requested")
        for folder, seen in self.stores:
            path = folder / digest(url.encode())
            if url in seen and path.is_file():
                data = path.read_bytes()
                value = digest(data)
                if value in seen[url]:
                    return data, value, str(path)
        return None


def parse_rights(work, credits, single):
    """Publisher statements found in the cached work page and the edition's uncopyright page."""
    page = credits.decode("utf-8", "replace")
    book = single.decode("utf-8", "replace")
    warning = " ".join(strip(x) for x in re.findall(r'<p class="us-pd-warning">(.*?)</p>', page, re.S))
    start = book.find('id="uncopyright"')
    colophon = ""
    if start >= 0:
        end = book.find("</section>", start)
        colophon = strip(book[start:end if end >= 0 else start + 8000])
    title = re.search(r'<h1 property="schema:name">(.*?)</h1>', page, re.S)
    author = re.search(r'property="schema:author".*?<span property="schema:name">([^<]+)<', page, re.S)
    found = {
        "canonical_matches": f'<link rel="canonical" href="{work}"' in page,
        "us_statement_work_page": US_WARNING in warning,
        "us_statement_edition": US_COLOPHON in colophon,
        "cc0_work_page": "Content produced by or for Standard Ebooks" in strip(page)
        and CC0 in page,
        "cc0_edition": "Universal Public Domain Dedication" in colophon,
    }
    contradiction = bool(CONTRADICTION.search(warning + " " + colophon))
    elsewhere = bool(CONTRADICTION.search(strip(page))) and not contradiction
    return {
        "checks": found, "contradiction": contradiction,
        "note": "la ficha menciona partes no incluidas en la edición que aún no son de dominio público"
        if elsewhere else "",
        "title": strip(title[1]) if title else None,
        "author": html.unescape(author[1]).strip() if author else None,
        "statement": warning,
    }


def edition(info, single):
    """Fingerprints of the cached edition, only if it is the revision the catalog recorded."""
    parser = Blocks("se")
    parser.feed(single.decode("utf-8", "replace"))
    body = "".join(parser.text)
    if info["license"] == CC0:
        matches = digest(body.encode()) == info["revision"]  # pilot import hashed parsed text
    else:
        matches = digest(single) == info["revision"]  # publisher adapter hashed the page
    if not matches:
        return None
    return {digest(" ".join(token_words(clean(part))).encode()) for part in chunks(body)}


def work_rights(work, rows, pages):
    """One registry entry per work. Returns (entry, edition fingerprints or None)."""
    infos = [json.loads(r["info"]) for r in rows]
    labels = sorted({i["license"] for i in infos})
    entry = {
        "work": work, "group_id": rows[0]["group_id"], "title": None, "author": None, "url": work,
        "publisher_status": None, "jurisdiction": POLICY["jurisdiction"],
        "historical_label": " | ".join(labels), "original_text_status": "sin determinar",
        "editorial_license": "sin determinar", "evidence": {},
    }
    problems = []
    fingerprints = None
    credits = pages.get(work)
    single = pages.get(work + "/text/single-page")
    if len({r["group_id"] for r in rows}) != 1:
        problems.append("obra_en_varios_grupos")
    if len(labels) != 1 or labels[0] not in (COMPOSITE, CC0):
        problems.append("etiqueta_historica_no_reconocida")
    if not credits or not single:
        problems.append("evidencia_local_ausente_o_alterada")
    else:
        parsed = parse_rights(work, credits[0], single[0])
        entry.update(title=parsed["title"], author=parsed["author"],
                     publisher_status=parsed["statement"] or None)
        entry["evidence"] = {
            "work_page": {"path": credits[2], "sha256": credits[1]},
            "edition_page": {"path": single[2], "sha256": single[1]},
            "revision": sorted({i["revision"] for i in infos}),
            "checks": parsed["checks"], "note": parsed["note"],
        }
        problems += [f"falta:{k}" for k, v in parsed["checks"].items() if not v]
        if parsed["contradiction"]:
            problems.append("evidencia_contradictoria")
        if not parsed["title"] or not parsed["author"]:
            problems.append("titulo_o_autor_no_identificado")
        if len(labels) == 1 and len({i["revision"] for i in infos}) == 1:
            fingerprints = edition(infos[0], single[0])
        if fingerprints is None:
            problems.append("edicion_no_determinable")
        if parsed["checks"]["us_statement_work_page"] and parsed["checks"]["us_statement_edition"]:
            entry["original_text_status"] = "dominio público en EE. UU. declarado por el editor"
        if parsed["checks"]["cc0_work_page"] and parsed["checks"]["cc0_edition"]:
            entry["editorial_license"] = "CC0 1.0 (contribuciones editoriales)"
    entry["decision"] = "pendiente" if problems else "admitida"
    entry["reason"] = ", ".join(problems) or "declaración del editor completa; política del propietario"
    return entry, fingerprints


def admitted_licence(info, entry):
    """Isolated to this recovery: the composite label counts only with an admitted registry entry."""
    if entry["decision"] != "admitida" or info.get("source") != SOURCE:
        return False
    if eligible(info):
        return True
    return info.get("license") == COMPOSITE and all(
        info.get(k) for k in ("aliases", "attribution", "revision", "proof"))


def base_selection(spec):
    """DATASET-0003 keeps its VALIDATION, TEST and quality decisions in records beside the
    catalog, where those rows still read `train`. Returns (eligible TRAIN ids, held keys)."""
    if not spec:
        return None, set()
    for path, expected in [spec["candidates"], *spec["held"]]:
        if sha_file(path) != expected:
            raise Refused(f"base selection record altered: {Path(path).name}")
    held = set()
    for path, _ in spec["held"]:
        for line in Path(path).read_text("utf-8").splitlines():
            identity, group, content, _ = line.split("\t")
            held |= {("id", identity), ("group", group), ("content", content)}
    eligible_ids = set()
    with open(spec["candidates"][0], encoding="utf-8") as stream:
        for line in stream:
            d = json.loads(line)
            if not d["quality"] and ("id", d["id"]) not in held and ("group", d["group"]) not in held:
                eligible_ids.add(d["id"])
    return eligible_ids, held


def touches_held(row, held):
    return bool({("id", row["id"]), ("group", row["group_id"]), ("content", row["content_hash"])} & held)


class Index:
    """Lookups in one source catalog."""

    def __init__(self, db):
        self.db = db

    def root(self, identity):
        while True:
            row = self.db.execute("SELECT parent FROM groups WHERE id=?", (identity,)).fetchone()
            if not row or row[0] == identity:
                return identity
            identity = row[0]

    def alias_root(self, key):
        row = self.db.execute("SELECT group_id FROM aliases WHERE key=?", (key,)).fetchone()
        return self.root(row[0]) if row else None

    def sharing_band(self, keys):
        found = set()
        for key in keys:
            found.update(r[0] for r in self.db.execute(
                "SELECT document_id FROM bands WHERE band=?", (key,)))
        return found

    def document(self, identity):
        return self.db.execute(
            "SELECT split,group_id,source,shingles FROM documents WHERE id=?", (identity,)).fetchone()

    def group_splits(self, group):
        return {r[0] for r in self.db.execute(
            "SELECT DISTINCT split FROM documents WHERE group_id=?", (group,))}


class Reserved:
    """Everything outside TRAIN in the DATASET-0002 catalog: metadata and stored hashes only."""

    def __init__(self, ds2):
        self.groups, self.fingerprints, self.ids = set(), set(), set()
        self.aliases, self.titles = set(), collections.defaultdict(set)
        self.shingles = {}
        self.se_urls = set()
        for r in ds2.execute("SELECT id,fingerprint,group_id,source,split,info FROM documents "
                             "WHERE split IS NOT 'train'"):
            self.ids.add(r["id"])
            self.groups.add(r["group_id"])
            self.fingerprints.add(r["fingerprint"])
            info = json.loads(r["info"]) if r["info"] else {}
            self.aliases.update(info.get("aliases", []))
            if r["source"] == SOURCE and info.get("url"):
                work = work_of(info["url"])
                self.se_urls.add(info["url"])
                self.titles[title_slug(work)].add(work)
        self.index = collections.defaultdict(list)
        for r in ds2.execute("SELECT id,shingles FROM documents WHERE source=? AND split IS NOT 'train'",
                             (SOURCE,)):
            values = unpack(r["shingles"])
            self.shingles[r["id"]] = len(values)
            for value in values:
                self.index[value].append(r["id"])

    def containment(self, values):
        hits = collections.Counter()
        for value in values:
            for identity in self.index.get(value, ()):
                hits[identity] += 1
        return max((max(n / len(values), n / self.shingles[i]) for i, n in hits.items()), default=0.0)


def quality(doc, text, policy):
    """The existing ingest checks, each evaluated so that concurrent causes are all recorded."""
    found = []
    words = token_words(text)
    data = text.encode()
    if BENCHMARK.search(doc["text"]) or BENCHMARK.search(doc["url"]):
        found.append("benchmark_reference")
    if MODEL_DISCLOSURE.search(doc["text"]) or RIGHTS_ALERT.search(doc["text"]):
        found.append("third_party_or_llm")
    if any(pii_flags(text).values()):
        found.append("possible_pii")
    if (not policy["min_document_bytes"] <= len(data) <= policy["max_document_bytes"]
            or len(words) < 65 or sum(c.isalpha() for c in text) < len(text) * 0.48):
        found.append("length_or_low_letter_ratio")
    elif language_guess(text)[0] != doc["language"]:
        found.append("language")
    if text.count("�") > 3 or len(re.findall(r"\w{44,}", text)) > 8:
        found.append("ocr_or_markup")
    return found


def evaluate(row, ctx):
    """All reasons for one candidate: list of (severity, code); severity 'rechazo' or 'pendiente'."""
    reasons = []
    reject = lambda code: reasons.append(("rechazo", code))  # noqa: E731
    pend = lambda code: reasons.append(("pendiente", code))  # noqa: E731
    info = json.loads(row["info"])
    work = work_of(info.get("url", ""))
    entry, fingerprints = ctx["rights"].get(work, (None, None))
    reserved, old, base = ctx["reserved"], ctx["old"], ctx["base"]
    policy = ctx["policy"]

    # integrity
    path = ctx["blobs"] / row["id"]
    text = data = None
    if not re.fullmatch(r"[a-f0-9]{64}", row["id"]) or not path.is_file():
        reject("blob_ausente")
    else:
        data = path.read_bytes()
        if len(data) != row["bytes"] or digest(data) != row["content_hash"]:
            reject("fragmento_alterado")
        text = data.decode("utf-8", "replace")
    values = unpack(row["shingles"])
    if text is not None:
        words = token_words(text)
        if digest(" ".join(words).encode()) != row["fingerprint"]:
            reject("huella_no_coincide")
        if row["id"] != digest((row["source"] + "\n" + row["fingerprint"]).encode()):
            reject("identidad_no_coincide")
        if word_shingles(words) != values:
            reject("shingles_no_coinciden")
    keys = bands(fast_minhash(values)) if values else []
    stored = sum(bool(old.db.execute("SELECT 1 FROM bands WHERE band=? AND document_id=?",
                                     (k, row["id"])).fetchone()) for k in set(keys))
    if not keys or stored != len(set(keys)):
        reject("minhash_no_coincide")

    # provenance, edition and rights
    url = info.get("url", "")
    aliases = info.get("aliases") or []
    if (info.get("source") != SOURCE or row["source"] != SOURCE or not url.startswith(SE)
            or not url.endswith("/text/single-page") or canonical(url) not in aliases
            or info.get("proof") != [work]):
        reject("procedencia_incorrecta")
    if entry is None:
        pend("sin_registro_de_derechos")
    else:
        if entry["decision"] != "admitida":
            pend("derechos_pendientes")
        elif not admitted_licence(info, entry):
            reject("licencia_no_admitida")
        if fingerprints is not None and row["fingerprint"] not in fingerprints:
            pend("fragmento_no_presente_en_la_edicion")
    if info.get("license") not in (COMPOSITE, CC0):
        reject("licencia_no_admitida")

    # protected sets (DATASET-0002 reserved, DATASET-0003 quarantine, excluded origins)
    keys_all = {*aliases, canonical(url)} - {""}
    if touches_held(row, ctx["held"]):
        reject("reservado_validacion_o_test_ds3")
    if row["id"] in reserved.ids or row["group_id"] in reserved.groups:
        reject("grupo_reservado")
    if keys_all & reserved.aliases or any(old.alias_root(k) in reserved.groups for k in keys_all):
        reject("alias_reservado")
    if row["fingerprint"] in reserved.fingerprints:
        reject("huella_reservada")
    for other in old.sharing_band(keys):
        match = old.document(other)
        if match and match["split"] != "train" and \
                jaccard(values, unpack(match["shingles"])) >= policy["lsh"]["threshold"]:
            reject("casi_duplicado_de_reservado")
            break
    contained = reserved.containment(values) if values else 0.0
    if contained >= CONTAINMENT_LIMIT:
        reject("contencion_con_reservado")
    twins = reserved.titles.get(title_slug(work), set()) - {work}
    if twins:
        pend("equivalencia_dudosa_titulo_igual_a_reservado")
    if any(base.db.execute("SELECT 1 FROM excluded WHERE key=?", (k,)).fetchone() for k in keys_all):
        reject("origen_excluido")
    if "quarantined" in base.group_splits(row["group_id"]):
        reject("grupo_en_cuarentena_ds3")
    for key in keys_all:
        root = base.alias_root(key)
        if root is None:
            continue
        if "quarantined" in base.group_splits(root):
            reject("alias_protegido_ds3")
        elif root != row["group_id"]:
            reject("alias_en_otro_grupo_ds3")

    # duplicates against the certified base and against additions already accepted
    if base.db.execute("SELECT 1 FROM documents WHERE id=? OR fingerprint=?",
                       (row["id"], row["fingerprint"])).fetchone():
        reject("duplicado_exacto_en_ds3")
    for other in base.sharing_band(keys):
        match = base.document(other)
        if match and jaccard(values, unpack(match["shingles"])) >= policy["lsh"]["threshold"]:
            reject("casi_duplicado_en_ds3")
            break
    if row["fingerprint"] in ctx["new_fingerprints"]:
        reject("duplicado_exacto_entre_adiciones")
    for other in {x for k in keys for x in ctx["new_bands"].get(k, ())}:
        if jaccard(values, ctx["new_shingles"][other]) >= policy["lsh"]["threshold"]:
            reject("casi_duplicado_entre_adiciones")
            break

    # existing quality filters
    if text is not None:
        origin = Catalog.validate_candidate(
            type("View", (), {"db": base.db})(), {**info, "text": text}, policy)
        found = quality({**info, "text": text}, clean(text), policy)
        if origin and origin != "legacy_origin" and origin not in found:
            found.append(origin)
        for code in found:
            reject(code)
    reasons = list(dict.fromkeys(reasons))
    return reasons, {"info": info, "work": work, "text": text, "data": data, "values": values,
                     "keys": keys, "containment": contained}


def private_write(path, data):
    with open(path, "xb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    os.chmod(path, 0o400)


def fsync_dir(path):
    handle = os.open(path, os.O_RDONLY)
    try:
        os.fsync(handle)
    finally:
        os.close(handle)


def build(cfg, interrupt=None):
    """Build, check and atomically publish the additions catalog. Never overwrites a result."""
    root = Path(cfg["out"])
    final, staging = root / DATASET, root / (DATASET + ".staging")
    if final.exists():
        raise Refused("DATASET-0003-R1 already exists; a second insertion is not allowed")
    if sha_file(cfg["base"]) != cfg["base_sha256"]:
        raise Refused("the certified DATASET-0003 catalog does not match its hash")
    if sha_file(cfg["history"]) != cfg["history_sha256"]:
        raise Refused("the DATASET-0002 catalog does not match its hash")
    if staging.exists():
        n = 1
        while (kept := root / f"{DATASET}.interrupted-{n}").exists():
            n += 1
        staging.rename(kept)
    staging.mkdir(mode=0o700)
    (staging / "blobs").mkdir(mode=0o700)

    ds2, ds3 = readonly(cfg["history"]), readonly(cfg["base"])
    old, base = Index(ds2), Index(ds3)
    reserved = Reserved(ds2)
    pages = Pages(cfg["pages"], reserved.se_urls)
    train = list(ds2.execute("SELECT * FROM documents WHERE source=? AND split='train' ORDER BY id",
                             (SOURCE,)))
    present = {r[0] for r in ds3.execute(
        "SELECT id FROM documents WHERE source=? AND split='train'", (SOURCE,))}
    if not present <= {r["id"] for r in train}:
        raise Refused("DATASET-0003 holds Standard Ebooks rows outside the historical TRAIN")
    seen_gen01 = cfg["gen01_train"]  # id -> content tokens counted by the GEN-01 cache
    works = collections.defaultdict(list)
    for r in train:
        works[work_of(json.loads(r["info"])["url"])].append(r)
    rights = {w: work_rights(w, rows, pages) for w, rows in sorted(works.items())}

    candidates = sorted((r for r in train if r["id"] not in present),
                        key=lambda r: (r["id"] not in seen_gen01, r["id"]))
    _, held_ds3 = base_selection(cfg.get("base_selection"))
    ctx = {"held": held_ds3, "rights": rights, "reserved": reserved, "old": old, "base": base, "policy": cfg["policy"],
           "blobs": Path(cfg["blobs"]), "new_fingerprints": set(),
           "new_bands": collections.defaultdict(list), "new_shingles": {}}

    db = sqlite3.connect(staging / "additions.sqlite")
    db.executescript(SCHEMA + RIGHTS_SQL)
    count_mismatch = []
    worst_containment = 0.0
    inserted = 0
    try:
        with db:  # one transaction: all candidates or none
            for row in candidates:
                reasons, seen = evaluate(row, ctx)
                bucket = "A" if row["id"] in seen_gen01 else "B"
                tokens = cfg["count"](seen["text"]) if seen["text"] is not None else None
                worst_containment = max(worst_containment, seen["containment"])
                severities = {s for s, _ in reasons}
                decision = "rechazado" if "rechazo" in severities else \
                    "pendiente" if "pendiente" in severities else "aceptado"
                ordered = sorted(reasons, key=lambda x: x[0] != "rechazo")
                db.execute("INSERT INTO ledger VALUES (?,?,?,?,?,?,?,?,?,?)", (
                    row["id"], row["group_id"], seen["work"], bucket, tokens, row["bytes"],
                    seen["info"].get("license", ""), decision,
                    ordered[0][1] if ordered else "cumple_todas_las_comprobaciones",
                    json.dumps([c for _, c in ordered])))
                if decision != "aceptado":
                    continue
                if bucket == "A" and tokens != seen_gen01[row["id"]]:
                    count_mismatch.append(row["id"])
                private_write(staging / "blobs" / row["id"], seen["data"])
                record = dict(row)
                record.update(split="train", tokens=tokens)
                db.execute("INSERT INTO documents VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                           tuple(record[k] for k in (
                               "id", "fingerprint", "group_id", "source", "language", "domain",
                               "author", "region", "era", "journal", "info", "shingles", "bytes",
                               "content_hash", "split", "tokens")))
                db.execute("INSERT OR IGNORE INTO groups VALUES (?,?)", (row["group_id"],) * 2)
                for alias in sorted({*seen["info"]["aliases"]}):
                    db.execute("INSERT OR IGNORE INTO aliases VALUES (?,?)", (alias, row["group_id"]))
                db.executemany("INSERT OR IGNORE INTO bands VALUES (?,?)",
                               ((k, row["id"]) for k in seen["keys"]))
                ctx["new_fingerprints"].add(row["fingerprint"])
                ctx["new_shingles"][row["id"]] = seen["values"]
                for key in set(seen["keys"]):
                    ctx["new_bands"][key].append(row["id"])
                inserted += 1
                if interrupt is not None and inserted >= interrupt:
                    raise KeyboardInterrupt("synthetic interruption")
            for work, (entry, _) in rights.items():
                db.execute("INSERT INTO rights VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)", tuple(
                    json.dumps(entry[k], ensure_ascii=False, sort_keys=True) if k == "evidence"
                    else entry[k] for k in (
                        "work", "group_id", "title", "author", "url", "publisher_status",
                        "jurisdiction", "historical_label", "original_text_status",
                        "editorial_license", "evidence", "decision", "reason")))
            held = collections.Counter(
                (r["group_id"], r["split"]) for r in ds2.execute(
                    "SELECT group_id,split FROM documents WHERE source=? AND split IS NOT 'train'",
                    (SOURCE,)))
            for (group, split), fragments in sorted(held.items()):
                db.execute("INSERT INTO rights VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)", (
                    "reservada:" + group, group, None, None, None, None, POLICY["jurisdiction"],
                    None, "no examinado", "no examinado",
                    json.dumps({"split": split, "fragments": fragments}), "excluida",
                    "obra reservada del DATASET-0002"))
            summary = {
                "candidates": len(candidates), "accepted": inserted,
                "present_in_base": len(present), "reserved_fragments": sum(held.values()),
                "reserved_works": len({g for g, _ in held}),
                "gen01_token_mismatches": len(count_mismatch),
                "max_containment_with_reserved": worst_containment,
            }
            for key, value in (("dataset", DATASET), ("policy", POLICY), ("summary", summary),
                               ("base_catalog_sha256", cfg["base_sha256"]),
                               ("history_catalog_sha256", cfg["history_sha256"])):
                db.execute("INSERT INTO meta VALUES (?,?)", (key, json.dumps(value, ensure_ascii=False)))
    except BaseException:
        db.close()
        raise
    db.close()
    if count_mismatch:
        raise Refused("token counts differ from the GEN-01 cache; not certified")
    os.chmod(staging / "additions.sqlite", 0o400)
    manifest = {
        "dataset_id": DATASET, "status": "provisional; no es una instantánea de entrenamiento",
        "composition": "TRAIN = TRAIN del catálogo base (sin modificar) ∪ TRAIN del catálogo de "
                       "adiciones; las exclusiones, cuarentenas y reservas del base siguen vigentes",
        "base": {"dataset_id": "DATASET-0003", "catalog": str(cfg["base"]),
                 "sha256": cfg["base_sha256"], "blobs": cfg.get("base_blobs"),
                 "selection": None if not cfg.get("base_selection") else {
                     "rule": "TRAIN del base = filas de candidates sin marca de calidad, fuera de "
                             "los grupos e ids de las listas held; la etiqueta split del catálogo "
                             "base no basta",
                     "candidates": [str(x) for x in cfg["base_selection"]["candidates"]],
                     "held": [[str(x) for x in pair] for pair in cfg["base_selection"]["held"]]}},
        "additions": {"catalog": "additions.sqlite",
                      "sha256": sha_file(staging / "additions.sqlite")},
        "history": {"catalog": str(cfg["history"]), "sha256": cfg["history_sha256"],
                    "gen01_snapshot_manifest_sha256": cfg.get("snapshot_sha256")},
        "code_sha256": sha_file(__file__), "policy": POLICY,
    }
    checked = verify(cfg, staging, manifest)
    manifest["counts"] = checked
    private_write(staging / "manifest.json",
                  (json.dumps(manifest, ensure_ascii=False, indent=1) + "\n").encode())
    private_write(staging / "COMPLETE", (sha_file(staging / "manifest.json") + "\n").encode())
    fsync_dir(staging / "blobs")
    fsync_dir(staging)
    staging.rename(final)
    fsync_dir(root)
    return manifest


def verify(cfg, folder, manifest):
    """Re-read what was written and repeat protection, duplicate and reconciliation checks."""
    def need(condition, message):
        if not condition:
            raise Refused("verification failed: " + message)

    path = Path(folder) / manifest["additions"]["catalog"]
    need(sha_file(path) == manifest["additions"]["sha256"], "additions catalog hash")
    need(sha_file(cfg["base"]) == manifest["base"]["sha256"], "base catalog hash")
    db, ds2, ds3 = readonly(path), readonly(cfg["history"]), readonly(cfg["base"])
    need(db.execute("PRAGMA integrity_check").fetchone()[0] == "ok", "sqlite integrity")
    old, base = Index(ds2), Index(ds3)
    reserved = Reserved(ds2)
    threshold = cfg["policy"]["lsh"]["threshold"]
    rows = list(db.execute("SELECT * FROM documents ORDER BY id"))
    ledger = {r["id"]: r for r in db.execute("SELECT * FROM ledger")}
    rights = {r["group_id"]: r for r in db.execute("SELECT * FROM rights")}
    need({r["id"] for r in rows} == {i for i, r in ledger.items() if r["decision"] == "aceptado"},
         "ledger and documents differ")
    need(sorted(p.name for p in (Path(folder) / "blobs").iterdir()) == [r["id"] for r in rows],
         "blob set differs from documents")
    _, held_ds3 = base_selection(cfg.get("base_selection"))
    shingles = {}
    index = collections.defaultdict(list)
    blob_lines = []
    for r in rows:
        data = (Path(folder) / "blobs" / r["id"]).read_bytes()
        need(len(data) == r["bytes"] and digest(data) == r["content_hash"], "blob hash or size")
        need(digest(" ".join(token_words(data.decode())).encode()) == r["fingerprint"], "fingerprint")
        need(r["split"] == "train" and r["source"] == SOURCE and r["tokens"] > 0, "row fields")
        original = ds2.execute("SELECT split,info,group_id,content_hash FROM documents WHERE id=?",
                               (r["id"],)).fetchone()
        need(original and original["split"] == "train" and original["info"] == r["info"]
             and original["group_id"] == r["group_id"]
             and original["content_hash"] == r["content_hash"], "differs from historical TRAIN row")
        need(r["id"] not in reserved.ids and r["group_id"] not in reserved.groups
             and r["fingerprint"] not in reserved.fingerprints
             and not set(json.loads(r["info"])["aliases"]) & reserved.aliases, "reserved document")
        need(not touches_held(r, held_ds3), "DATASET-0003 VALIDATION or TEST")
        entry = rights.get(r["group_id"])
        need(entry and entry["decision"] == "admitida"
             and entry["work"] == work_of(json.loads(r["info"])["url"]), "rights entry")
        need(not ds3.execute("SELECT 1 FROM documents WHERE id=? OR fingerprint=?",
                             (r["id"], r["fingerprint"])).fetchone(), "duplicate of the base")
        values = shingles[r["id"]] = unpack(r["shingles"])
        keys = bands(fast_minhash(values))
        for source, kind in ((base, "base"), (old, "history")):
            for other in source.sharing_band(keys):
                match = source.document(other)
                if not match or other == r["id"] or (kind == "history" and match["split"] == "train"):
                    continue
                need(jaccard(values, unpack(match["shingles"])) < threshold, "near duplicate: " + kind)
        for other in {x for k in keys for x in index.get(k, ())}:
            need(jaccard(values, shingles[other]) < threshold, "near duplicate among additions")
        for key in set(keys):
            index[key].append(r["id"])
        need(reserved.containment(values) < CONTAINMENT_LIMIT, "containment with reserved")
        blob_lines.append(f"{r['id']}\t{r['bytes']}\t{r['content_hash']}\n")
    decisions = collections.Counter(r["decision"] for r in ledger.values())
    summary = json.loads(db.execute("SELECT value FROM meta WHERE key='summary'").fetchone()[0])
    need(sum(decisions.values()) == summary["candidates"], "candidate reconciliation")
    train = ds2.execute("SELECT count(*) FROM documents WHERE source=? AND split='train'",
                        (SOURCE,)).fetchone()[0]
    need(train == summary["candidates"] + summary["present_in_base"], "inventory reconciliation")
    return {
        "candidates": summary["candidates"], "decisions": dict(decisions),
        "documents": len(rows), "works": len({r["group_id"] for r in rows}),
        "tokens": sum(r["tokens"] for r in rows), "bytes": sum(r["bytes"] for r in rows),
        "blob_list_sha256": digest("".join(blob_lines).encode()),
        "present_in_base": summary["present_in_base"],
        "reserved_fragments_excluded": summary["reserved_fragments"],
    }


def load(folder):
    """Consumers must go through this: refuses anything incomplete or altered."""
    folder = Path(folder)
    if not (folder / "COMPLETE").is_file() or not (folder / "manifest.json").is_file():
        raise Refused("incomplete catalog: no COMPLETE marker")
    if (folder / "COMPLETE").read_text().strip() != sha_file(folder / "manifest.json"):
        raise Refused("manifest does not match COMPLETE")
    manifest = json.loads((folder / "manifest.json").read_text("utf-8"))
    if sha_file(folder / manifest["additions"]["catalog"]) != manifest["additions"]["sha256"]:
        raise Refused("additions catalog altered")
    return manifest


def combined(folder):
    """Read-only connection exposing base + additions as the view `r1_train`."""
    manifest = load(folder)
    if sha_file(manifest["base"]["catalog"]) != manifest["base"]["sha256"]:
        raise Refused("base catalog altered")
    db = sqlite3.connect(f"file:{manifest['base']['catalog']}?mode=ro&immutable=1", uri=True)
    db.execute("ATTACH DATABASE ? AS add1",
               (f"file:{Path(folder) / manifest['additions']['catalog']}?mode=ro&immutable=1",))
    columns = "id,fingerprint,group_id,source,language,domain,author,info,bytes,content_hash,tokens"
    where = "split='train'"
    selection = manifest["base"]["selection"]
    if selection:
        eligible_ids, _ = base_selection(selection)
        db.execute("CREATE TEMP TABLE base_eligible(id TEXT PRIMARY KEY) WITHOUT ROWID")
        db.executemany("INSERT INTO base_eligible VALUES (?)", ((i,) for i in eligible_ids))
        where += " AND id IN (SELECT id FROM base_eligible)"
    db.execute(f"CREATE TEMP VIEW r1_train AS "
               f"SELECT {columns},'base' AS origin FROM main.documents WHERE {where} UNION ALL "
               f"SELECT {columns},'adiciones' FROM add1.documents WHERE split='train'")
    return db
