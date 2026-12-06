"""P6.3 option B: one mechanical, sealed pass over the DATASET-0001 VALIDATION and TEST text.

Owner authorization of 2026-12-05. Reference text exists only in this process's memory while its
hashes are computed. Nothing printed or written contains reference text, and no pairing between a
reference and a training document is kept. Eligible TRAIN is then compared with the stored hashes.

  sealed_pass.py rehearsal   same code over two DATASET-0001 TRAIN shards (already authorized)
  sealed_pass.py real        the single authorized access; a second one is refused
  sealed_pass.py rescan      repeats only the TRAIN comparison from the sealed hashes
"""
import collections
import gzip
import json
import multiprocessing as mp
import os
import sys
import time
from datetime import datetime
from hashlib import blake2b, sha256
from pathlib import Path

import numpy as np

import r2
from llm_lab.data.v2.g12_catalog import token_words

ROOT = Path(__file__).resolve().parent
DS1 = Path.home() / "src/llm-research-lab/datasets/data-engine/DATASET-0001"
COLUMNS = ("text", "language")
LANGUAGES = ("en", "es", "other")
SPLITS = ("train", "validation", "test")
WINDOW = 13
CONTAINMENT, JACCARD, RUN = r2.PROTECTED_CONTAINMENT, r2.JACCARD, r2.RUN
CRITERIA = ("containment_or_jaccard", "shared_13_words", "identical_text")
SHARED = {}


class Refused(RuntimeError):
    pass


def require(condition, message):
    if not condition:
        raise Refused(message)


def h8(text):
    return int.from_bytes(blake2b(text.encode(), digest_size=8).digest(), "big")


def digest_file(path):
    value = sha256()
    with Path(path).open("rb") as stream:
        while block := stream.read(1 << 22):
            value.update(block)
    return value.hexdigest()


def reference_shards(root, allowed):
    """Shard entries of the allowed splits, taken from the dataset's own manifest."""
    manifest = json.loads((Path(root) / "manifest.json").read_text())
    shards = [s for s in manifest["shards"] if s["split"] in allowed]
    require(shards, "no shards for the allowed splits")
    for s in shards:
        require(s["path"].startswith(s["split"] + "/") and ".." not in s["path"], "unexpected shard path")
    return shards


def features(text):
    words = token_words(text)
    five = np.unique(r2.ordered_shingles(words))
    count = max(0, len(words) - WINDOW + 1)
    thirteen = np.unique(np.fromiter((h8(" ".join(words[i:i + WINDOW])) for i in range(count)), np.uint64, count))
    return (len(words), five, thirteen, sha256(" ".join(words).encode()).hexdigest(),
            sha256(text.encode()).hexdigest())


def read_shards(root, shards):
    import pyarrow as pa
    import pyarrow.parquet as pq

    rows, files = [], []
    for shard in shards:
        data = (Path(root) / shard["path"]).read_bytes()
        require(sha256(data).hexdigest() == shard["sha256"], "shard digest differs")
        table = pq.read_table(pa.BufferReader(data), columns=list(COLUMNS))
        require(table.num_rows == shard["rows"], "shard row count differs")
        for text, language in zip(table.column("text"), table.column("language")):
            code = language.as_py() if language.as_py() in LANGUAGES else "other"
            rows.append((*features(text.as_py()), SPLITS.index(shard["split"]), LANGUAGES.index(code)))
        files.append({"path": shard["path"], "split": shard["split"], "sha256": shard["sha256"],
                      "bytes": len(data), "rows": shard["rows"]})
        del data, table
    return rows, files


def access(root, folder, allowed):
    """Open the reference shards once and keep only hashes. The marker is created first, so any
    later call, including one after a failure, is refused."""
    shards = reference_shards(root, allowed)
    folder = Path(folder)
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    marker = folder / "ACCESS.json"
    record = {"started": datetime.now().astimezone().isoformat(timespec="seconds"), "state": "started",
              "allowed_splits": list(allowed), "columns_read": list(COLUMNS),
              "manifest_sha256": digest_file(Path(root) / "manifest.json")}
    try:
        with open(marker, "x", encoding="utf-8") as out:
            json.dump(record, out, indent=1)
    except FileExistsError:
        raise Refused("the reference text was already accessed: no second pass") from None
    try:
        rows, files = read_shards(root, shards)
        sealed = folder / "fingerprints.npz"
        with open(sealed, "xb") as out:
            np.savez(out,
                     words=np.array([r[0] for r in rows], np.int64),
                     five=np.concatenate([r[1] for r in rows]),
                     five_sizes=np.array([len(r[1]) for r in rows], np.int64),
                     thirteen=np.concatenate([r[2] for r in rows]),
                     thirteen_sizes=np.array([len(r[2]) for r in rows], np.int64),
                     normalized=np.array([r[3] for r in rows], "S64"),
                     raw=np.array([r[4] for r in rows], "S64"),
                     split=np.array([r[5] for r in rows], np.int8),
                     language=np.array([r[6] for r in rows], np.int8))
        os.chmod(sealed, 0o600)
        record.update(state="completed", files=files, references=len(rows), sealed_sha256=digest_file(sealed))
    except BaseException as error:  # the message could quote data: only the type is kept
        record.update(state="failed", error_type=type(error).__name__)
        marker.write_text(json.dumps(record, indent=1) + "\n")
        raise Refused(f"reference access failed: {type(error).__name__}") from None
    finally:
        rows = None
    record["finished"] = datetime.now().astimezone().isoformat(timespec="seconds")
    marker.write_text(json.dumps(record, indent=1) + "\n")
    return record


def load(folder):
    folder = Path(folder)
    record = json.loads((folder / "ACCESS.json").read_text())
    require(record["state"] == "completed", "the reference access did not complete")
    require(digest_file(folder / "fingerprints.npz") == record["sealed_sha256"], "sealed hashes differ")
    z = dict(np.load(folder / "fingerprints.npz"))
    sizes = z["five_sizes"]
    parts = np.split(z["five"], np.cumsum(sizes)[:-1])
    usable = np.flatnonzero(sizes > 0)
    index = r2.Candidates([{"values": parts[n], "order": parts[n]} for n in usable])
    owners = np.repeat(np.arange(len(sizes)), z["thirteen_sizes"])
    order = np.argsort(z["thirteen"], kind="stable")
    exact = collections.defaultdict(set)
    for kind in ("normalized", "raw"):
        for n, value in enumerate(z[kind]):
            exact[kind, value.decode()].add(n)
    return {"index": index, "usable": usable, "thirteen": z["thirteen"][order], "owners": owners[order],
            "exact": dict(exact), "split": z["split"], "language": z["language"], "words": z["words"]}


def compare(data, content_hash, ref):
    """Reference positions matched by one training document, per criterion."""
    words = token_words(data.decode("utf-8"))
    found = [set(), set(), set()]
    found[2] |= ref["exact"].get(("normalized", sha256(" ".join(words).encode()).hexdigest()), set())
    found[2] |= ref["exact"].get(("raw", content_hash), set())
    order = r2.ordered_shingles(words)
    if not len(order):
        return found
    index, values = ref["index"], np.unique(order)
    if not len(index.present(values)):
        return found
    for n, common in index.overlaps(values):
        small = min(index.sizes[n], len(values))
        if common / small >= CONTAINMENT or common / (index.sizes[n] + len(values) - common) >= JACCARD:
            found[0].add(int(ref["usable"][n]))
    at = np.minimum(np.searchsorted(index.unique, order), len(index.unique) - 1)
    # A shared 13-word window needs its nine 5-word shingles present: only those are hashed.
    for i in np.flatnonzero(r2.has_run(index.unique[at] == order, RUN)):
        value = np.uint64(h8(" ".join(words[i:i + WINDOW])))
        left = np.searchsorted(ref["thirteen"], value, "left")
        right = np.searchsorted(ref["thirteen"], value, "right")
        found[1].update(ref["owners"][left:right].tolist())
    return found


def work(batch):
    ref, roots = SHARED["ref"], SHARED["roots"]
    out, matched = [], [set(), set(), set()]
    for identity, origin, content_hash in batch:
        data = (roots[origin] / identity).read_bytes()
        require(sha256(data).hexdigest() == content_hash, "TRAIN blob digest mismatch")
        found = compare(data, content_hash, ref)
        if any(found):
            out.append((identity, [bool(f) for f in found]))
            for total, f in zip(matched, found):
                total |= f
    return out, matched, len(batch)


def scan(folder, documents, roots, processes=14):
    """documents: id -> dict(origin, content_hash, language, source, inputs, group). Writes only
    affected TRAIN ids and aggregate counts."""
    folder = Path(folder)
    SHARED.update(ref=load(folder), roots=roots)
    rows = [(i, d["origin"], d["content_hash"]) for i, d in sorted(documents.items())]
    chunks = [rows[n:n + 400] for n in range(0, len(rows), 400)]
    affected, matched, seen = {}, [set(), set(), set()], 0
    with mp.get_context("fork").Pool(processes) as pool:
        for out, found, count in pool.imap_unordered(work, chunks):
            affected.update(out)
            for total, f in zip(matched, found):
                total |= f
            seen += count
    require(seen == len(documents), "documents missed")
    groups = {documents[i]["group"] for i in affected}
    require(all(groups), "affected document without a group")
    excluded = {i for i, d in documents.items() if d["group"] in groups}
    for name, ids in (("affected-train-ids.tsv.gz", affected), ("excluded-train-ids.tsv.gz", excluded)):
        data = "".join(i + "\n" for i in sorted(ids)).encode("ascii")
        (folder / name).write_bytes(gzip.compress(data, 6, mtime=0))
    ref = SHARED["ref"]
    totals = collections.Counter()
    references = collections.defaultdict(collections.Counter)
    any_ref = set().union(*matched)
    for n, (split, language, words) in enumerate(zip(ref["split"], ref["language"], ref["words"])):
        key = f"{SPLITS[split]}|{LANGUAGES[language]}"
        references[key]["references"] += 1
        references[key]["shorter_than_5_words"] += int(words < 5)
        references[key]["shorter_than_13_words"] += int(words < WINDOW)
        references[key]["with_any_match"] += int(n in any_ref)
        for name, found in zip(CRITERIA, matched):
            references[key]["with_" + name] += int(n in found)
    for label, ids in (("direct", affected), ("excluded_with_groups", excluded)):
        for i in ids:
            d = documents[i]
            for key in (("all",), ("language", d["language"]), ("source", d["source"])):
                totals["|".join((label, *key, "docs"))] += 1
                totals["|".join((label, *key, "inputs"))] += int(d["inputs"])
    for i, flags in affected.items():
        for name, flag in zip(CRITERIA, flags):
            if flag:
                totals[f"criterion|{name}|docs"] += 1
                totals[f"criterion|{name}|inputs"] += int(documents[i]["inputs"])
    summary = {"train_documents_compared": seen, "affected_groups": len(groups),
               "affected_documents": len(affected), "excluded_documents": len(excluded),
               "references": {k: dict(v) for k, v in sorted(references.items())},
               "totals": dict(sorted(totals.items())),
               "affected_sha256": digest_file(folder / "affected-train-ids.tsv.gz"),
               "excluded_sha256": digest_file(folder / "excluded-train-ids.tsv.gz")}
    (folder / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    return summary


def eligible():
    import union

    db = union.open_union()
    documents = {r["id"]: {"origin": r["origin"], "content_hash": r["content_hash"], "language": r["language"],
                           "source": r["source"], "inputs": r["inputs"], "group": r["group_id"]}
                 for r in db.execute("SELECT * FROM docs")}
    db.close()
    return documents, union.blob_roots()


def check_registration(name):
    registration = json.loads((ROOT / name).read_text())
    for file, expected in registration["files"].items():
        require(digest_file(ROOT / file) == expected, f"changed after the criteria were fixed: {file}")


def quiet(kind, error, trace):
    place = []
    while trace:
        place.append(f"{Path(trace.tb_frame.f_code.co_filename).name}:{trace.tb_lineno}")
        trace = trace.tb_next
    detail = str(error) if kind is Refused else ""
    sys.stderr.write(f"{kind.__name__} {detail} at {' > '.join(place[-4:])}\n")


def main(mode):
    sys.excepthook = quiet
    started = time.time()
    check_registration("criterios-b.json")
    folder = ROOT / ("ensayo-b" if mode == "rehearsal" else "sellado-b")
    if mode == "rehearsal":
        shards = reference_shards(DS1, ("train",))
        # Two TRAIN shards: about the size of the held-out sets.
        subset = ROOT / "ensayo-b-fuente"
        subset.mkdir(exist_ok=True)
        (subset / "manifest.json").write_text(json.dumps({"shards": shards[:2]}))
        if not (subset / "train").exists():
            (subset / "train").symlink_to(DS1 / "train")
        record = access(subset, folder, ("train",))
    elif mode == "real":
        require((ROOT / "ensayo-b/summary.json").is_file(), "no rehearsal")
        record = access(DS1, folder, ("validation", "test"))
    else:
        require(mode == "rescan", "unknown mode")
        record = json.loads((folder / "ACCESS.json").read_text())
    print("referencias", record["references"], f"{time.time() - started:.0f}s", flush=True)
    documents, roots = eligible()
    summary = scan(folder, documents, roots)
    print(json.dumps(summary, indent=1))
    print("segundos", round(time.time() - started))


if __name__ == "__main__":
    main(sys.argv[1])
