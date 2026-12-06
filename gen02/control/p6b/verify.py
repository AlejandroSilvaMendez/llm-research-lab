"""Independent second pass over P6.2: catalog, three-part reader, selections, budgets, originals."""
import collections
import gzip
import json
import random
import sqlite3
import time
from contextlib import closing
from hashlib import sha256
from pathlib import Path

import catalog as p6
import mix
import mixtures as m
import process
import r1
import r2

ROOT = Path(__file__).resolve().parent
CONTROL = ROOT.parent


def read_witness(path, docs):
    selection = {lang: {} for lang in m.LANGS}
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            lang, identity, exposures = line.split("\t")
            assert identity not in selection[lang]
            d = docs[identity]
            assert d.language == lang
            selection[lang][identity] = d, int(exposures)
    return selection


def main():
    started = time.time()
    out = {}
    manifest = r2.load(ROOT / r2.DATASET)
    r2.verify(ROOT / r2.DATASET, manifest)
    out["r2"] = {"manifest_sha256": r1.sha_file(ROOT / r2.DATASET / "manifest.json"),
                 "additions_sha256": manifest["additions"]["sha256"], "counts": manifest["counts"]}
    with closing(r2.combined(ROOT / r2.DATASET, p6.R1)) as db:
        out["combined"] = [list(r) for r in db.execute(
            "SELECT origin,count(*),sum(tokens) FROM r2_train GROUP BY 1 ORDER BY 1")]
        guard = process.build_guard(db)
        rows = list(db.execute("SELECT * FROM add2.documents"))
        out["additions_matching_protected_metadata"] = sum(
            bool(guard.metadata_matches(r, json.loads(r["info"]))) for r in rows)
    union = mix.union()
    _, docs = m.load_groups(union)
    results = json.loads((ROOT / "mixtures-r2.json").read_text())
    checked = {}
    for name, block in results["variants"].items():
        caps = {k: m.Q(v) if isinstance(v, str) else v for k, v in m.CAPS["D"].items()}
        caps["encyclopedia"] = mix.VARIANTS[name]
        expected = {f"witness-{name}-x{k}-max.tsv.gz": (int(k), v) for k, v in block["maximum_verified"].items()}
        for case in block["budgets"]:
            for k, item in case["exposures"].items():
                if "witness" in item:
                    expected[f"witness-{name}-x{k}-{case['requested']//1_000_000}m.tsv.gz"] = (int(k), item["witness"])
        for file, (k, metrics) in sorted(expected.items()):
            again = m.describe(read_witness(ROOT / file, docs), caps)
            assert again["witness_sha256"] == metrics["witness_sha256"]
            assert again["overall"] == metrics["overall"] and again["max_exposures"] <= k
            checked[file] = {"sha256": r1.sha_file(ROOT / file), "inputs": again["overall"]["inputs_processed"]}
    out["selections_rechecked"] = checked
    # Byte-level read of every document in the 1000 M selection through the whitelist reader.
    spec = json.loads((p6.R1 / "manifest.json").read_text())
    roots = {"base": Path(spec["base"]["blobs"]), "adiciones": p6.R1 / "blobs",
             "adiciones_r2": ROOT / r2.DATASET / "blobs"}
    reader = p6.Reader(union, roots)
    wanted = set()
    for name in ("witness-D45-x4-1000m.tsv.gz", "witness-D45-x2-500m.tsv.gz"):
        for lang, rows_ in read_witness(ROOT / name, docs).items():
            wanted |= set(rows_)
    for identity in sorted(wanted):
        reader.bytes_for(identity)
    out["blobs_read_and_hashed"] = len(wanted)
    from tokenizers import Tokenizer
    run_build = __import__("run_build")
    tokenizer = Tokenizer.from_file(str(run_build.TOKENIZER))
    sample = random.Random(620).sample(sorted(i for i in wanted if docs[i].source == process.SOURCE), 200)
    out["token_recount_mismatches"] = sum(
        len(tokenizer.encode(reader.bytes_for(i).decode(), add_special_tokens=False).ids) != docs[i].content
        for i in sample)
    union.close()
    pins = {str(k.relative_to(Path.home())): r1.sha_file(k) == v for k, v in p6.PINS.items()}
    pins["records"] = all(r1.sha_file(CONTROL / "records" / n).startswith(v) for n, v in (
        ("validation-ids.tsv", "e282956c5d83e23f"), ("test_reserved-ids.tsv", "1c1199a9cc89e8d8")))
    pins["p6 index"] = r1.sha_file(mix.P6_INDEX).startswith("f638ac3f41b4f998")
    pins["R1 additions"] = r1.sha_file(p6.R1 / "additions.sqlite").startswith("cbd56c144e571026")
    relay = json.loads((ROOT / "relevo.json").read_text())
    pins["codex files unchanged"] = all(
        r1.sha_file(ROOT / name) == value for name, value in relay["estado_heredado"].items()
        if name not in ("transfer.sqlite",))
    pins["P6.1 and P4b reports"] = all(r1.sha_file(CONTROL / n) == relay["verificados"][n]
                                       for n in ("P6.1-report.md", "P4b-report.md"))
    out["originals_match"] = pins
    ledger = sqlite3.connect(f"file:{ROOT/'transfer.sqlite'}?mode=ro", uri=True)
    out["transfer"] = {
        "total": ledger.execute("SELECT count(*),sum(actual),sum(charged) FROM requests").fetchone(),
        "by_source": ledger.execute("SELECT source,kind,outcome,count(*),sum(actual),sum(charged) "
                                    "FROM requests GROUP BY 1,2,3").fetchall()}
    ids = {}
    for name in ("fetch-pilot.json", "fetch-full.json"):
        ids.update(json.loads((ROOT / name).read_text()))
    out["downloads"] = {"ok": sum("bytes" in v for v in ids.values()),
                        "failed": {k: v["error"] for k, v in ids.items() if "error" in v},
                        "bytes": sum(v.get("bytes", 0) for v in ids.values())}
    out["storage_bytes"] = sum(p.stat().st_size for p in ROOT.rglob("*") if p.is_file() and not p.is_symlink())
    started_phase = int((ROOT / "phase-start").read_text())
    src = Path.home() / "src"
    changed = []
    for p in src.rglob("*"):
        if "/.git/" not in str(p) and p.is_file() and not p.is_symlink() and p.stat().st_mtime > started_phase:
            changed.append(str(p))
    out["src_files_modified_since_phase_start"] = changed[:20]
    out["seconds"] = round(time.time() - started)
    (ROOT / "verification.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "selections_rechecked"}, ensure_ascii=False))
    print("selecciones", len(checked))


if __name__ == "__main__":
    main()
