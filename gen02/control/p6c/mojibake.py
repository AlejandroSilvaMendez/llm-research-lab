"""Exact defect search: UTF-8 text decoded once as Latin-1/Windows-1252 (mojibake). TRAIN only."""
import collections, gzip, json, re, multiprocessing as mp
from pathlib import Path
import union

ROOT = Path(__file__).resolve().parent
# "Ã" or "Â" followed by what a UTF-8 continuation byte becomes in Latin-1 / Windows-1252.
PATTERN = re.compile("Ã[\u0080-¿‘-„†-•ŒœŠšŸŽžˆ˜–—…‰‹›€™ƒ]")
MIN_HITS, MIN_RATE = 5, 1.0   # hits and hits per 1000 words
ROOTS = {}


def work(batch):
    out = []
    for identity, origin, language, source, inputs in batch:
        text = (ROOTS[origin] / identity).read_text("utf-8")
        hits = len(PATTERN.findall(text))
        if hits >= MIN_HITS and 1000 * hits / max(1, len(text.split())) >= MIN_RATE:
            out.append((identity, origin, language, source, inputs, hits))
    return out


def main():
    ROOTS.update(union.blob_roots())
    db = union.open_union()
    rows = [tuple(r) for r in db.execute("SELECT id,origin,language,source,inputs FROM docs")]
    db.close()
    found = []
    with mp.get_context("fork").Pool(14) as pool:
        for part in pool.imap_unordered(work, [rows[i:i + 500] for i in range(0, len(rows), 500)]):
            found += part
    with gzip.open(ROOT / "mojibake.tsv.gz", "wt", encoding="ascii") as out:
        for r in sorted(found):
            out.write("\t".join(map(str, r)) + "\n")
    count = collections.Counter()
    for r in found:
        for key in (r[1], r[3]):
            count[key + "|docs"] += 1
            count[key + "|inputs"] += r[4]
    result = {"scanned": len(rows), "documents": len(found), "inputs": sum(r[4] for r in found), "by": dict(sorted(count.items()))}
    (ROOT / "mojibake.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
