"""Supplemental metadata-only audit of protected historic releases."""
from collections import Counter
from contextlib import closing
from pathlib import Path
import json
import sqlite3

from pyarrow.parquet import ParquetFile

from catalog import CONTROL, DS2, LAB, ROOT, R1, Protection, alias_keys, digest, load, require_digest, r1

DS1 = LAB / "datasets/data-engine/DATASET-0001"
DS2_WORK = DS2.parent.parent
DS2_EARLY = (DS2_WORK / "catalog.sqlite", DS2_WORK / "recovery/original/catalog.sqlite",
             DS2_WORK / "offline-reconstruction/catalog.sqlite")


def load_extra(protection):
    pins = load(CONTROL/"p5/local-audit.json")["reference_files"]
    manifest = DS1/"manifest.json"
    verified = {str(manifest):require_digest(manifest,pins["ds1"]["sha256"])}
    d1 = load(manifest)
    for shard in d1["shards"]:
        if shard["split"] not in {"validation","test"}:
            continue
        path = DS1/shard["path"]
        if path.stat().st_size != shard["bytes"]:
            raise ValueError("historical parquet size mismatch")
        # Never request the text column or open a protected document blob.
        parquet = ParquetFile(path)
        if parquet.metadata.num_rows != shard["rows"]:
            raise ValueError("historical parquet row-count mismatch")
        origin = f"DS1/{shard['split']}"
        for batch in parquet.iter_batches(columns=["document_id","content_sha256","source_url"]):
            for row in batch.to_pylist():
                protection.add("id",row["document_id"],origin)
                protection.add("sha256",row["content_sha256"],origin)
                for alias in alias_keys({"url":row["source_url"]}):
                    protection.add("alias",alias,origin)
    for path in DS2_EARLY:
        verified[str(path)]=digest(path)
        with closing(r1.readonly(path)) as db:
            protection.add_held(db.execute("SELECT id,group_id,content_hash,fingerprint,info FROM documents "
                                           "WHERE split IN ('validation','test','test_reserved')"),
                                str(path.relative_to(DS2_WORK)))
    historical=CONTROL/"p4a/protected.json"
    verified[str(historical)]=require_digest(historical,pins["p4a_protected"]["sha256"])
    p4a=load(historical)
    for group in p4a["blind_group_ids"]:
        protection.add("group",group,"P4a/blind")
    for url,group in p4a["validation_works"]:
        protection.add("group",group,"P4a/validation")
        for alias in alias_keys({"url":url}):
            protection.add("alias",alias,"P4a/validation")
    return verified


def run():
    guard=Protection()
    hashes=load_extra(guard)
    counts=Counter()
    matches=[]
    with closing(r1.combined(R1)) as db:
        db.row_factory=sqlite3.Row
        for row in db.execute("SELECT id,group_id,content_hash,fingerprint,info,origin,language,domain FROM r1_train"):
            reasons=guard.metadata_matches(row,json.loads(row["info"]))
            if reasons:
                matches.append([row["id"],row["origin"],row["language"],row["domain"],reasons])
                counts.update(reasons)
    artifact={"sha256_checked_or_recorded":hashes,
              "scope":"DS1 Parquet only ID/SHA-256/source URL, no text column. P4a groups and aliases. "
                      "DS2 original/initial/offline only protected metadata.",
              "included_metadata_by_scope":{f"{name}|{field}":n for (name,field),n in guard.origins.items()},
              "matches_by_reason":dict(counts),"matches":matches}
    with (ROOT/"historical-metadata-supplement.json").open("x",encoding="utf-8") as out:
        json.dump(artifact,out,ensure_ascii=False,indent=2)
    print("historical supplemental mirrors/protected evidence",len(hashes),"matching TRAIN documents",len(matches),dict(counts))


if __name__=="__main__":
    run()
