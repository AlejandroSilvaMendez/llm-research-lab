"""DATASET-0003-R2 (provisional) = certified DATASET-0003 + R1 additions + P6.2 additions.

Pure screening and transactional building. Protected rows contribute metadata and stored
shingle hashes only. A shared 13-word window needs nine consecutive shared 5-gram shingles, so
the absence of such a run rules a 13-gram out; a run is treated as a possible 13-gram.
"""
import collections
import hashlib
import json
import os
import shutil
import sqlite3
from pathlib import Path

import numpy as np

import r1
from llm_lab.data.v2.g12_catalog import SCHEMA, bands, pack, token_words

DATASET = "DATASET-0003-R2"
RUN = 9                    # consecutive shared shingles equivalent to a 13-word window
PROTECTED_CONTAINMENT = 0.10
JACCARD = 0.80
COVERED = 0.20             # share of a fragment already present in training or earlier additions
GROUP_DUPLICATE = 0.50     # share of a work's fragments duplicated before the whole work is one
EXTRA_SQL = """
CREATE TABLE rights(ebook TEXT PRIMARY KEY, group_id TEXT NOT NULL, title TEXT, author TEXT,
    url TEXT, contributors TEXT NOT NULL, original_text_status TEXT NOT NULL,
    translation_status TEXT NOT NULL, edition_status TEXT NOT NULL, collection_terms TEXT NOT NULL,
    local_use TEXT NOT NULL, evidence TEXT NOT NULL, decision TEXT NOT NULL, reason TEXT NOT NULL);
CREATE TABLE ledger(id TEXT PRIMARY KEY, group_id TEXT NOT NULL, ebook TEXT NOT NULL,
    tokens INTEGER, bytes INTEGER NOT NULL, decision TEXT NOT NULL, primary_reason TEXT NOT NULL,
    reasons TEXT NOT NULL, covered_by_training REAL NOT NULL, protected_containment REAL NOT NULL,
    training_13gram_bound REAL NOT NULL);
"""


class Refused(Exception):
    pass


def ordered_shingles(words):
    return np.fromiter(
        (int.from_bytes(hashlib.blake2b(" ".join(words[i:i + 5]).encode(), digest_size=8).digest(),
                        "big") for i in range(len(words) - 4)),
        dtype=np.uint64, count=max(0, len(words) - 4))


def fragment(source, text):
    words = token_words(text)
    data = text.encode()
    fingerprint = r1.digest(" ".join(words).encode())
    order = ordered_shingles(words)
    return {"id": r1.digest((source + "\n" + fingerprint).encode()), "fingerprint": fingerprint,
            "data": data, "content_hash": r1.digest(data), "order": order,
            "values": np.unique(order)}


def has_run(mask, length=RUN):
    if len(mask) < length:
        return np.zeros(0, dtype=bool)
    total = np.concatenate(([0], np.cumsum(mask, dtype=np.int64)))
    return (total[length:] - total[:-length]) == length


class Candidates:
    """Inverted index over the candidate fragments' distinct shingles."""

    def __init__(self, fragments):
        self.fragments = fragments
        sizes = np.array([len(f["values"]) for f in fragments], dtype=np.int64)
        self.sizes = sizes
        values = np.concatenate([f["values"] for f in fragments])
        owners = np.repeat(np.arange(len(fragments), dtype=np.int32), sizes)
        order = np.argsort(values, kind="stable")
        self.sorted = values[order]
        self.owners = owners[order]
        del values, owners, order
        self.unique = np.unique(self.sorted)

    def present(self, values):
        """Positions in `unique` of the given hashes that some candidate holds."""
        at = np.searchsorted(self.unique, values)
        at[at == len(self.unique)] = 0
        return at[self.unique[at] == values]

    def overlaps(self, values):
        """(fragment index, shared shingle count) against one reference document."""
        found = values[np.isin(values, self.unique[self.present(values)])] if len(values) else values
        if not len(found):
            return ()
        left = np.searchsorted(self.sorted, found, "left")
        right = np.searchsorted(self.sorted, found, "right")
        hit = np.concatenate([self.owners[a:b] for a, b in zip(left, right)])
        index, count = np.unique(hit, return_counts=True)
        return zip(index.tolist(), count.tolist())

    def mark(self, stream, batch=4_000_000):
        """Boolean over `unique`: hashes appearing in any document of a reference stream."""
        seen = np.zeros(len(self.unique), dtype=bool)
        pending, size = [], 0
        for values in stream:
            pending.append(values)
            size += len(values)
            if size >= batch:
                seen[self.present(np.sort(np.concatenate(pending)))] = True
                pending, size = [], 0
        if pending:
            seen[self.present(np.sort(np.concatenate(pending)))] = True
        return seen

    def mask(self, seen, fragment_):
        order = fragment_["order"]
        if not len(order):
            return np.zeros(0, dtype=bool)
        return seen[np.searchsorted(self.unique, order)]


def screen(fragments, protected, training):
    """Verdict inputs per fragment: protected containment, 13-gram bounds, training coverage.

    `protected` and `training` yield sorted-or-unsorted uint64 arrays of reference documents."""
    index = Candidates(fragments)
    containment = np.zeros(len(fragments))
    similarity = np.zeros(len(fragments))
    protected_seen = np.zeros(len(index.unique), dtype=bool)
    references = 0
    for values in protected:
        if not len(values):
            continue
        references += 1
        values = np.unique(values)
        protected_seen[index.present(values)] = True
        for n, common in index.overlaps(values):
            containment[n] = max(containment[n], common / min(index.sizes[n], len(values)))
            similarity[n] = max(similarity[n], common / (index.sizes[n] + len(values) - common))
    trained = index.mark(training)
    out = []
    for n, f in enumerate(fragments):
        guarded = index.mask(protected_seen, f)
        known = index.mask(trained, f)
        runs = has_run(known)
        out.append({"protected_containment": float(containment[n]),
                    "protected_jaccard": float(similarity[n]),
                    "protected_13gram": bool(has_run(guarded).any()),
                    "covered": float(index.mask(trained, f).mean()) if len(known) else 1.0,
                    "training_13gram_bound": float(runs.mean()) if len(runs) else 0.0})
    return index, out, references


def decide(candidates, screened, index):
    """All reasons per candidate; additions are compared in order against earlier accepted ones."""
    reasons = [list(c["reasons"]) for c in candidates]
    for n, s in enumerate(screened):
        if s["protected_containment"] >= PROTECTED_CONTAINMENT or s["protected_jaccard"] >= JACCARD:
            reasons[n].append(("rechazo", "contencion_con_protegido"))
        elif s["protected_13gram"]:
            reasons[n].append(("pendiente", "posible_13gram_con_protegido"))
        if s["covered"] >= COVERED:
            reasons[n].append(("rechazo", "ya_presente_en_entrenamiento"))
    # A protected hit taints the whole work.
    tainted = {candidates[n]["group_id"] for n, r in enumerate(reasons)
               if any(code in ("contencion_con_protegido", "grupo_protegido", "alias_protegido")
                      for _, code in r)}
    for n, c in enumerate(candidates):
        if c["group_id"] in tainted and not any(code.endswith("protegido") for _, code in reasons[n]):
            reasons[n].append(("rechazo", "obra_con_otro_fragmento_protegido"))
    seen = np.zeros(len(index.unique), dtype=bool)
    fingerprints, hashes = set(), set()
    for n, c in enumerate(candidates):
        f = index.fragments[n]
        if reasons[n]:
            continue
        positions = np.searchsorted(index.unique, f["values"])
        if f["fingerprint"] in fingerprints or f["content_hash"] in hashes:
            reasons[n].append(("rechazo", "duplicado_exacto_entre_adiciones"))
        elif len(positions) and seen[positions].mean() >= COVERED:
            reasons[n].append(("rechazo", "duplicado_de_otra_obra_o_edicion"))
        else:
            seen[positions] = True
            fingerprints.add(f["fingerprint"])
            hashes.add(f["content_hash"])
    total, repeated = collections.Counter(), collections.Counter()
    for n, c in enumerate(candidates):
        total[c["ebook"]] += 1
        repeated[c["ebook"]] += any(code in ("ya_presente_en_entrenamiento",
                                             "duplicado_de_otra_obra_o_edicion",
                                             "duplicado_exacto_entre_adiciones")
                                    for _, code in reasons[n])
    for n, c in enumerate(candidates):
        if not reasons[n] and repeated[c["ebook"]] >= GROUP_DUPLICATE * total[c["ebook"]]:
            reasons[n].append(("rechazo", "edicion_mayoritariamente_duplicada"))
    return [list(dict.fromkeys(r)) for r in reasons]


def verdict(reasons):
    for severity, name in (("rechazo", "rechazado"), ("pendiente", "pendiente")):
        for found, code in reasons:
            if found == severity:
                return name, code
    return "aceptado", ""


def blob_list_sha(db):
    return r1.digest("".join(
        f"{r[0]}\t{r[1]}\t{r[2]}\n"
        for r in db.execute("SELECT id,bytes,content_hash FROM documents ORDER BY id")).encode())


def build(out, parents, candidates, index, screened, rights, meta, interrupt=None):
    """One transaction into a staging folder; only a verified folder receives the final name."""
    final = Path(out) / DATASET
    staging = Path(out) / (DATASET + ".staging")
    if final.exists():
        raise Refused("DATASET-0003-R2 already exists")
    if staging.exists():
        n = 1
        while (old := Path(f"{staging}.interrupted-{n}")).exists():
            n += 1
        staging.rename(old)
    (staging / "blobs").mkdir(parents=True, mode=0o700)
    decisions = decide(candidates, screened, index)
    db = sqlite3.connect(staging / "additions.sqlite")
    try:
        db.executescript(SCHEMA + EXTRA_SQL)
        with db:
            counts = collections.Counter()
            for n, (c, reasons) in enumerate(zip(candidates, decisions)):
                f, s = index.fragments[n], screened[n]
                state, primary = verdict(reasons)
                counts[state] += 1
                db.execute("INSERT INTO ledger VALUES (?,?,?,?,?,?,?,?,?,?,?)", (
                    c["ledger_id"], c["group_id"], c["ebook"], c["tokens"], len(f["data"]), state,
                    primary, json.dumps(reasons), s["covered"], s["protected_containment"],
                    s["training_13gram_bound"]))
                if state != "aceptado":
                    continue
                values = set(f["values"].tolist())
                db.execute(
                    "INSERT INTO documents(id,fingerprint,group_id,source,language,domain,author,"
                    "info,shingles,bytes,content_hash,split,tokens) "
                    "VALUES (?,?,?,?,?,?,?,?,?,?,?,'train',?)",
                    (f["id"], f["fingerprint"], c["group_id"], c["source"], c["language"],
                     c["domain"], c["author"], json.dumps(c["info"], ensure_ascii=False),
                     pack(values), len(f["data"]), f["content_hash"], c["tokens"]))
                db.executemany("INSERT OR IGNORE INTO bands VALUES (?,?)",
                               ((k, f["id"]) for k in bands(r1.fast_minhash(values))))
                path = staging / "blobs" / f["id"]
                with open(path, "xb") as stream:
                    stream.write(f["data"])
                path.chmod(0o400)
                if interrupt and counts["aceptado"] >= interrupt:
                    raise KeyboardInterrupt("synthetic interruption")
            db.executemany("INSERT INTO rights VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)", rights)
            for key, value in meta.items():
                db.execute("INSERT INTO meta VALUES (?,?)", (key, json.dumps(value)))
        if db.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            raise Refused("SQLite integrity")
        listing = blob_list_sha(db)
        totals = db.execute("SELECT count(*),coalesce(sum(tokens),0),coalesce(sum(bytes),0),"
                            "count(DISTINCT group_id) FROM documents").fetchone()
    finally:
        db.close()
    os.sync()
    manifest = {
        "dataset_id": DATASET, "status": "provisional; no es un corpus de entrenamiento autorizado",
        "relation": "DATASET-0003 certificado + adiciones R1 certificadas + adiciones R2",
        "parents": parents,
        "additions": {"catalog": "additions.sqlite", "sha256": r1.sha_file(staging / "additions.sqlite"),
                      "blobs": "blobs", "blob_list_sha256": listing},
        "counts": {"candidates": len(candidates), "decisions": dict(counts), "documents": totals[0],
                   "tokens": totals[1], "bytes": totals[2], "groups": totals[3]},
    }
    text = json.dumps(manifest, ensure_ascii=False, indent=1) + "\n"
    (staging / "manifest.json").write_text(text, encoding="utf-8")
    verify(staging, manifest)
    (staging / "COMPLETE").write_text(r1.sha_file(staging / "manifest.json") + "\n")
    os.sync()
    staging.rename(final)
    return manifest


def verify(folder, manifest):
    folder = Path(folder)

    def need(ok, message):
        if not ok:
            raise Refused(message)

    db = r1.readonly(folder / "additions.sqlite")
    try:
        need(db.execute("PRAGMA integrity_check").fetchone()[0] == "ok", "SQLite integrity")
        rows = list(db.execute("SELECT * FROM documents"))
        need(len(rows) == manifest["counts"]["documents"], "document count")
        need(sum(r["tokens"] for r in rows) == manifest["counts"]["tokens"], "token total")
        need(blob_list_sha(db) == manifest["additions"]["blob_list_sha256"], "blob list")
        need({p.name for p in (folder / "blobs").iterdir()} == {r["id"] for r in rows}, "blob set")
        for r in rows:
            path = folder / "blobs" / r["id"]
            data = path.read_bytes()
            need(len(data) == r["bytes"] and r1.digest(data) == r["content_hash"], "blob bytes")
            need(path.stat().st_nlink == 1, "blob linked elsewhere")
            need(r1.digest(" ".join(token_words(data.decode())).encode()) == r["fingerprint"],
                 "fingerprint")
        admitted = {r[0] for r in db.execute("SELECT ebook FROM rights WHERE decision='admitida'")}
        need(all(json.loads(r["info"])["ebook"] in admitted for r in rows), "document without rights")
        accepted = db.execute("SELECT count(*) FROM ledger WHERE decision='aceptado'").fetchone()[0]
        need(accepted == len(rows), "ledger mismatch")
        need(db.execute("SELECT count(*) FROM ledger").fetchone()[0]
             == manifest["counts"]["candidates"], "candidates unaccounted")
    finally:
        db.close()


def load(folder):
    folder = Path(folder)
    if not (folder / "COMPLETE").is_file():
        raise Refused("incomplete catalog: no COMPLETE marker")
    if (folder / "COMPLETE").read_text().strip() != r1.sha_file(folder / "manifest.json"):
        raise Refused("manifest does not match COMPLETE")
    manifest = json.loads((folder / "manifest.json").read_text("utf-8"))
    if r1.sha_file(folder / manifest["additions"]["catalog"]) != manifest["additions"]["sha256"]:
        raise Refused("additions catalog altered")
    return manifest


def combined(folder, r1_folder):
    """Three components, read only, as the view `r2_train`."""
    manifest = load(folder)
    if r1.sha_file(Path(r1_folder) / "manifest.json") != manifest["parents"]["r1_manifest_sha256"]:
        raise Refused("R1 manifest differs from the one pinned by R2")
    db = r1.combined(r1_folder)
    db.row_factory = sqlite3.Row
    db.execute("ATTACH DATABASE ? AS add2",
               (f"file:{Path(folder) / 'additions.sqlite'}?mode=ro&immutable=1",))
    columns = "id,fingerprint,group_id,source,language,domain,author,info,bytes,content_hash,tokens"
    db.execute(f"CREATE TEMP VIEW r2_train AS SELECT {columns},origin FROM r1_train UNION ALL "
               f"SELECT {columns},'adiciones_r2' FROM add2.documents WHERE split='train'")
    return db


def free_bytes(path):
    return shutil.disk_usage(path).free
