"""GEN-02 operational data route over DATASET-0003 certified + R1 + R2. CPU only.

Order of work, which the route enforces: component identities and the rights ratification, then the
exclusion records, then the selection, and only then document bytes. A cache is written only under
an owner approval that names this exact plan; without it the route stops after verification.
"""
import collections
import gzip
import json
import sqlite3
from array import array
from contextlib import closing
from hashlib import sha256
from itertools import batched
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
CONTEXT = 512
MICROBATCH = 8
ACCUMULATION = 2
PLAN_SEED = "GEN-02/plan/v1"
TOKENIZER_SHA = "1f676a25f594728fcd2c13c8d764cdd9702f47274d96f1cd2d48f179605d7c42"
APPROVAL = ROOT / "aprobacion-referencias.json"
DECISIONS = ("aceptar-riesgo-residual-ds1", "pasada-mecanica-ds1-completada")


class Refused(RuntimeError):
    pass


def require(condition, message):
    if not condition:
        raise Refused(message)


def digest_file(path):
    with Path(path).open("rb") as stream:
        value = sha256()
        while block := stream.read(1 << 22):
            value.update(block)
    return value.hexdigest()


def read_ids(path):
    with gzip.open(path, "rt", encoding="ascii") as stream:
        return {line.split("\t")[0].strip() for line in stream}


def read_selection(path):
    rows = {}
    with gzip.open(path, "rt", encoding="ascii") as stream:
        for line in stream:
            lang, identity, exposures = line.split("\t")
            require(identity not in rows, "document repeated in the selection")
            rows[identity] = lang, int(exposures)
    return rows


def admit(selection, documents, excluded, guard_matches):
    """Every selected document must be known, eligible and free of protected metadata.

    selection: id -> (language, exposures); documents: id -> mapping with language, origin,
    content_hash, license, content, family, group, author; excluded: name -> set of ids;
    guard_matches: id -> list of reasons. Runs on metadata only."""
    require(selection, "empty selection")
    for identity, (language, exposures) in selection.items():
        item = documents.get(identity)
        require(item is not None, "selected document outside the eligible union")
        require(item["language"] == language, "language differs from the catalog")
        require(1 <= exposures <= 4, "exposures outside 1..4")
        require(item["license"], "document without a recorded licence")
        require(not guard_matches.get(identity), f"protected metadata: {identity[:12]}")
    for name, ids in excluded.items():
        hit = sum(i in selection for i in ids)
        require(not hit, f"selection holds {hit} documents excluded by {name}")
    return len(selection)


def input_tokens(content, context=CONTEXT):
    """BOS + content + EOS, plus the token shared by consecutive fragments."""
    return content + 1 + -(-(content + 1) // (context - 1))


def input_tokens(content, context=CONTEXT):
    """BOS + content + EOS, plus the token shared by consecutive fragments."""
    return content + 1 + -(-(content + 1) // (context - 1))


def plan_rows(selection, seed=PLAN_SEED):
    """One row per exposure, in an order that depends only on identity and exposure number."""
    rows = [(sha256(f"{seed}|{identity}|{k}".encode()).digest(), identity, k)
            for identity, (_, n) in selection.items() for k in range(1, n + 1)]
    rows.sort()
    return [(identity, k) for _, identity, k in rows]


def fragment_lengths(contents, context=CONTEXT):
    """Fragment lengths in cache order, exactly as the engine's FragmentSet derives them."""
    stored = np.asarray(contents, dtype=np.int64) + 2
    stride = context - 1
    per = -(-(stored - 1) // stride)
    document = np.repeat(np.arange(len(stored)), per)
    within = (np.arange(per.sum()) - (np.cumsum(per) - per)[document]) * stride
    return np.minimum(context, stored[document] - within)


def schedule_counters(lengths, seed, pool_batches, microbatch=MICROBATCH, accumulation=ACCUMULATION,
                      pad_multiple=64, context=CONTEXT):
    from llm_lab.train.batching import epoch_plan, plan_digest

    plan = epoch_plan(lengths, microbatch, seed, 0, pool_batches)
    steps = len(plan) // accumulation
    used = plan[:steps * accumulation]
    inputs = np.array([lengths[b].sum() for b in used], dtype=np.int64)
    positions = sum(min(context, -(-int(lengths[b].max()) // pad_multiple) * pad_multiple) * len(b) for b in used)
    return {"fragments": int(len(lengths)), "batches_per_epoch": len(plan), "updates": steps,
            "input_tokens": int(inputs.sum()), "targets": int(inputs.sum() - sum(len(b) for b in used)),
            "padded_positions": int(positions), "padding_fraction": round(1 - float(inputs.sum()) / positions, 6),
            "inputs_per_update_mean": round(float(inputs.sum()) / steps, 2),
            "unread_batches": len(plan) - steps * accumulation, "plan_sha256": plan_digest(plan)}


def encoded_rows(rows, documents, reader, encode, batch=2048, keep=None):
    """Yield (key, ids) in plan order. Bytes pass through the verifying reader; token counts must
    equal the catalog's. `keep` caches encodings of documents that appear more than once."""
    repeated = collections.Counter(identity for identity, _ in rows)
    keep = {} if keep is None else keep
    for part in batched(rows, batch):
        pending = list(dict.fromkeys(i for i, _ in part if i not in keep))
        texts = [reader(i).decode("utf-8") for i in pending]
        fresh = {}
        for identity, ids in zip(pending, encode(texts), strict=True):
            require(len(ids) == documents[identity]["content"], f"token count differs: {identity[:12]}")
            fresh[identity] = array("H", ids)
        for identity, k in part:
            ids = keep.get(identity, fresh.get(identity))
            yield f"{identity}:{documents[identity]['content_hash']}:x{k}", ids
        keep.update((i, v) for i, v in fresh.items() if repeated[i] > 1)


def require_approval(path, plan_sha256, selection_sha256):
    """The owner's decision about the unresolved references, bound to this plan and selection."""
    require(Path(path).is_file(), "no owner approval for the unresolved references: cache not built")
    record = json.loads(Path(path).read_text("utf-8"))
    require(record.get("decision") in DECISIONS, "unknown approval decision")
    require(record.get("owner_statement"), "approval without the owner's statement")
    require(record.get("plan_rows_sha256") == plan_sha256, "approval names another plan")
    require(record.get("selection_sha256") == selection_sha256, "approval names another selection")
    return record


def write_plan(path, rows):
    data = "".join(f"{identity}\t{k}\n" for identity, k in rows).encode("ascii")
    Path(path).write_bytes(gzip.compress(data, 6, mtime=0))
    return sha256(data).hexdigest()


def build_cache(output, rows, documents, reader, encode, validation, *, approval, plan_sha256,
                selection_sha256, vocab_size, provenance, kind="corpus"):
    from llm_lab.train.cache import write_cache

    if kind == "corpus":
        require_approval(approval, plan_sha256, selection_sha256)
    return write_cache(
        output, {"train": encoded_rows(rows, documents, reader, encode), "validation": validation},
        vocab_size=vocab_size, kind=kind,
        provenance={**provenance, "plan_rows_sha256": plan_sha256, "selection_sha256": selection_sha256})


def verify_built(directory, rows, documents, *, context=CONTEXT):
    """Independent pass over a finished cache: engine integrity plus the plan's own promises."""
    from llm_lab.train.batching import FragmentSet
    from llm_lab.train.cache import BOS, EOS, PAD, verify_cache

    manifest = verify_cache(directory)
    train = FragmentSet(directory, "train", context)
    offsets = np.fromfile(Path(directory) / "train.offsets.bin", dtype="<u8").astype(np.int64)
    require(len(offsets) == len(rows) + 1, "rows differ from the plan")
    contents = np.array([documents[i]["content"] for i, _ in rows], dtype=np.int64)
    require(np.array_equal(np.diff(offsets), contents + 2), "row lengths differ from the catalog")
    ids = train.ids
    require((ids[offsets[:-1]] == BOS).all() and (ids[offsets[1:] - 1] == EOS).all(), "BOS/EOS")
    require(int((ids == BOS).sum()) == len(rows) and int((ids == EOS).sum()) == len(rows), "stray controls")
    require(not (ids == PAD).any() and int(ids.max()) < manifest["vocab_size"], "invalid token id")
    require(train.transitions == int((contents + 1).sum()), "targets differ")
    require(np.array_equal(train.lengths, fragment_lengths(contents, context)), "windows differ")
    order = sha256()
    seen = collections.Counter()
    language = collections.Counter()
    for identity, k in rows:
        order.update(f"{identity}:{documents[identity]['content_hash']}:x{k}\n".encode("ascii"))
        seen[identity] += 1
        language[documents[identity]["language"]] += int(documents[identity]["content"])
    require(order.hexdigest() == manifest["splits"]["train"]["order_sha256"], "order differs")
    require(max(seen.values()) <= 4, "exposures above 4")
    return {"rows": len(rows), "fragments": len(train), "targets": train.transitions,
            "content_by_language": dict(language)}


# ---------------------------------------------------------------- real components

def real_components():
    """Identities of the three components and of the ratification bound to them. Metadata only."""
    import catalog as p6
    import r1
    import r2
    import union

    for path, expected in p6.PINS.items():
        require(r1.sha_file(path) == expected, f"component identity differs: {path.name}")
    r1.load(p6.R1)
    manifest = r2.load(union.R2)
    ratification = json.loads((union.P6B / "ratificacion-derechos-gutenberg.json").read_text())
    r2_sha = r1.sha_file(union.R2 / "manifest.json")
    require(ratification["manifiesto_r2_sha256"] == r2_sha, "ratification names another R2")
    require(ratification["respuesta_literal"], "ratification without the owner's answer")
    require(r1.sha_file(union.R2 / "additions.sqlite") == manifest["additions"]["sha256"], "R2 additions differ")
    return {"r2_manifest_sha256": r2_sha, "r2_additions_sha256": manifest["additions"]["sha256"],
            "r1_manifest_sha256": p6.PINS[p6.R1 / "manifest.json"],
            "base_catalog_sha256": p6.PINS[p6.CONTROL / "work/catalog.sqlite"],
            "ratification_sha256": r1.sha_file(union.P6B / "ratificacion-derechos-gutenberg.json")}


def real_metadata(selection):
    """Catalog rows of the selection, live protection records applied to each, and R2 rights."""
    import catalog as p6
    import process
    import r1
    import r2
    import union

    db = union.open_union()
    documents = {r["id"]: {"language": r["language"], "origin": r["origin"], "content_hash": r["content_hash"],
                           "license": r["license"], "content": r["content"], "domain": r["domain"],
                           "source": r["source"], "bytes": r["bytes"]}
                 for r in db.execute("SELECT * FROM docs") if r["id"] in selection}
    db.close()
    matches, rights = {}, collections.Counter()
    with closing(r2.combined(union.R2, p6.R1)) as combined:
        guard = process.build_guard(combined)
    for origin, path in union.SHINGLE_SOURCES:
        wanted = [i for i, d in documents.items() if d["origin"] == origin]
        source = r1.readonly(path)
        source.row_factory = sqlite3.Row
        found = 0
        for part in batched(wanted, 900):
            marks = ",".join("?" * len(part))
            for row in source.execute(f"SELECT id,group_id,content_hash,fingerprint,info,split FROM documents WHERE id IN ({marks})", part):
                found += 1
                require(row["content_hash"] == documents[row["id"]]["content_hash"], "catalog hash differs")
                require(origin == "adiciones_r2" or row["split"] == "train", "non-TRAIN row selected")
                reason = guard.metadata_matches(row, json.loads(row["info"] or "{}"))
                if reason:
                    matches[row["id"]] = reason
            if origin == "adiciones_r2":
                ledger = {r[0]: (r[1], r[2], r[3]) for r in source.execute(
                    "SELECT l.id,l.ebook,l.decision,r.decision FROM ledger l JOIN rights r ON r.ebook=l.ebook")}
                for identity, info in source.execute(f"SELECT id,info FROM documents WHERE id IN ({marks})", part):
                    item = json.loads(info)
                    key = f"{item['ebook']}:{int(item['part']):03d}"
                    require(ledger.get(key) == (str(item["ebook"]), "aceptado", "admitida"), "R2 document without admission")
                    rights["r2_admitted"] += 1
        require(found == len(wanted), f"{origin}: selected documents missing from their component")
        source.close()
    require(rights["r2_admitted"] == sum(d["origin"] == "adiciones_r2" for d in documents.values()), "R2 rights incomplete")
    return documents, matches, dict(rights)


def real_reader(documents, roots=None):
    if roots is None:
        import union

        roots = union.blob_roots()

    def read(identity):
        item = documents.get(identity)
        require(item is not None, "document outside the admitted selection")
        path = roots[item["origin"]] / identity
        require(not path.is_symlink() and path.stat().st_size == item["bytes"], "blob size or type differs")
        data = path.read_bytes()
        require(sha256(data).hexdigest() == item["content_hash"], "blob digest differs")
        return data

    return read


def real_tokenizer():
    from llm_lab.tokenizer.core import ByteLevelBPE

    import union

    tokenizer, metadata = ByteLevelBPE.load(union.CONTROL / "work/extra/tokenizer")
    require(metadata["tokenizer_sha256"] == TOKENIZER_SHA, "tokenizer identity")
    return tokenizer


def control_validation():
    """The existing DATASET-0003 development holdout, copied as token rows from its certified
    cache. No text is opened or decoded."""
    import union
    from llm_lab.train.cache import sha256_file

    cache = union.CONTROL / "cache/DATASET-0003-control"
    require(sha256_file(cache / "manifest.json") == "306840b132dc7370cb19cb0963284bd297f8a1a8c30d7e89303b6d19bbc1b81c", "control cache")
    ids = np.memmap(cache / "validation.ids.bin", dtype="<u2", mode="r")
    offsets = np.fromfile(cache / "validation.offsets.bin", dtype="<u8").astype(np.int64)
    for n in range(len(offsets) - 1):
        yield f"control-validation:{n}", ids[offsets[n] + 1:offsets[n + 1] - 1].tolist()
