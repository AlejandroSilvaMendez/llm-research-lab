"""Bounded Hugging Face Parquet metadata probes for G1.1b."""

import argparse
import json
import struct
import tempfile
import urllib.parse
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
from g11_transfer import ROOT, Ledger, cache_key, digest, save_json

WORK = ROOT.parent / "g1.1b"
CONFIG = Path("configs/data/g11b-source-probes.json")
CC = "PleIAs/common_corpus"
HF = "https://huggingface.co"
MAX_FOOTER = 512_000
COLUMNS = {"collection", "language", "open_type", "license"}
MAX_SAMPLE_CHUNK = 900_000
META_FIELDS = ("collection", "language", "open_type", "license", "word_count")


def cached(url):
    file = ROOT / "http" / cache_key(url)
    return file.read_bytes() if file.exists() else None


def load_probe(label):
    url = next(url for name, url, *_ in json.loads(CONFIG.read_text()) if name == label)
    return json.loads(cached(url))


def http_range(ledger, url, start, end):
    byte_range = (start, end)
    cap = end - start + 1
    entries = ledger.load()["attempts"]
    previous = next(
        (
            x
            for x in reversed(entries)
            if x["url"] == url and x.get("requested_range") == [start, end]
        ),
        None,
    )
    data = (
        ledger.fetch(url, cap, byte_range=byte_range)
        if previous is None or previous["status"] == "ok"
        else None
    )
    if data is not None:
        return data
    previous = next(
        x
        for x in reversed(ledger.load()["attempts"])
        if x["url"] == url and x.get("requested_range") == [start, end]
    )
    if previous.get("http_status") not in (302, 303, 307, 308):
        return None
    signed = previous.get("redirect_location") or ""
    parts = urllib.parse.urlsplit(signed)
    host = parts.hostname or ""
    allowed = host in {
        "cas-bridge.xethub.hf.co",
        "cdn-lfs.huggingface.co",
        "cdn-lfs-us-1.huggingface.co",
        "cdn-lfs-eu-1.huggingface.co",
        "us.aws.cdn.hf.co",
        "eu.aws.cdn.hf.co",
    }
    route = parts.path.startswith("/") and bool(parts.query)
    if parts.scheme != "https" or parts.netloc != host or not allowed or not route:
        return None
    return ledger.fetch(signed, cap, byte_range=byte_range)


def parquet_footer(ledger, url, size):
    if size < 9:
        return None
    tail_start = max(0, size - 8192)
    tail = http_range(ledger, url, tail_start, size - 1)
    if tail is None or tail[-4:] != b"PAR1":
        return None
    length = struct.unpack("<I", tail[-8:-4])[0] + 8
    if not 8 <= length <= min(MAX_FOOTER, size - 4):
        return None
    return (
        tail[-length:]
        if length <= len(tail)
        else http_range(
            ledger,
            url,
            size - length,
            size - 1,
        )
    )


def footer_metadata(file, size, footer):
    file.truncate(size)
    file.seek(0)
    file.write(b"PAR1")
    file.seek(size - len(footer))
    file.write(footer)
    file.flush()
    return pq.ParquetFile(file.name)


def parquet_metadata(ledger, url, size):
    footer = parquet_footer(ledger, url, size)
    if footer is None:
        return None
    with tempfile.NamedTemporaryFile(dir=WORK) as file:
        parquet = footer_metadata(file, size, footer)
        meta = parquet.metadata
        groups = []
        for i in range(meta.num_row_groups):
            group = meta.row_group(i)
            columns = {}
            for j in range(group.num_columns):
                column = group.column(j)
                name = column.path_in_schema
                if name not in COLUMNS and name not in {"text", "word_count"}:
                    continue
                stats = column.statistics
                minimum, maximum = (
                    (str(stats.min), str(stats.max))
                    if stats and stats.has_min_max and name in COLUMNS
                    else (None, None)
                )
                columns[name] = {
                    "min": minimum,
                    "max": maximum,
                    "null_count": stats.null_count if stats and name in COLUMNS else None,
                    "compressed_bytes": column.total_compressed_size,
                    "offset": min(
                        x
                        for x in (column.data_page_offset, column.dictionary_page_offset)
                        if x and x > 0
                    ),
                }
            groups.append({"rows": group.num_rows, "columns": columns})
        return {
            "rows": meta.num_rows,
            "row_groups": groups,
            "column_names": parquet.schema.names,
            "footer_bytes": len(footer),
            "footer_sha256": digest(footer),
        }


def common_corpus(ledger):
    revision = load_probe("cc-pinned")["sha"]
    folders = (1, 3, 5, 7, 9, 10)
    records = []
    for folder in folders:
        tree = load_probe(f"cc-tree-{folder}")
        files = [e for e in tree if e["path"].endswith(".parquet")]
        selected = (files[0], files[len(files) // 2]) if len(files) > 1 else files
        for node in selected:
            url = f"{HF}/datasets/{CC}/resolve/{revision}/{node['path']}?download=true"
            meta = parquet_metadata(ledger, url, node["size"])
            records.append(
                {
                    "path": node["path"],
                    "size_bytes": node["size"],
                    "oid": node.get("lfs", {}).get("oid"),
                    "revision": revision,
                    "metadata": meta,
                    "url": url,
                }
            )
            print(
                folder,
                node["path"].split("/")[-1],
                node["size"],
                (meta["rows"], len(meta["row_groups"])) if meta else "range unavailable",
                flush=True,
            )
    return records


def skim_metadata(ledger, records):
    results = []
    for record in records:
        source = record["metadata"]
        if not source:
            continue
        url, size = record["url"], record["size_bytes"]
        footer = parquet_footer(ledger, url, size)
        if footer is None:
            continue
        counts = Counter()
        words = Counter()
        problems = 0
        with tempfile.NamedTemporaryFile(dir=WORK) as file:
            parquet = footer_metadata(file, size, footer)
            for i, group in enumerate(source["row_groups"]):
                for name in META_FIELDS:
                    col = group["columns"].get(name)
                    if not col or not 0 < col["compressed_bytes"] <= MAX_SAMPLE_CHUNK:
                        problems += 1
                        break
                    start = col["offset"]
                    data = http_range(ledger, url, start, start + col["compressed_bytes"] - 1)
                    if data is None:
                        problems += 1
                        break
                    file.seek(start)
                    file.write(data)
                else:
                    file.flush()
                    table = parquet.read_row_group(i, columns=META_FIELDS)
                    for row in table.to_pylist():
                        language = row["language"] or ""
                        if language not in {"Spanish", "English"}:
                            counts[(language, "", "", "")] += 1
                            continue
                        key = (
                            language,
                            row["open_type"] or "",
                            row["collection"] or "",
                            row["license"] or "",
                        )
                        counts[key] += 1
                        words[key] += row["word_count"] or 0
        results.append(
            {
                "path": record["path"],
                "failed_row_groups": problems,
                "counts": [
                    {
                        "language": k[0],
                        "type": k[1],
                        "collection": k[2],
                        "license": k[3],
                        "count": n,
                        "source_word_count": words[k],
                    }
                    for k, n in sorted(counts.items())
                ],
            }
        )
        print(record["path"], "metadata rows", sum(counts.values()), flush=True)
        save_json(WORK / "cc-metadata.json", results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--common-corpus", action="store_true")
    parser.add_argument("--skim", action="store_true")
    args = parser.parse_args()
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    ledger = Ledger()
    if args.common_corpus:
        save_json(WORK / "cc-footers.json", common_corpus(ledger))
    if args.skim:
        skim_metadata(ledger, json.loads((WORK / "cc-footers.json").read_text()))


if __name__ == "__main__":
    main()
