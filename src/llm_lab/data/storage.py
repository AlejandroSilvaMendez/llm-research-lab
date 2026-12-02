"""Parquet publication, reproducibility metadata and independent validation."""

import hashlib
import statistics
from collections import Counter, defaultdict
from contextlib import closing

import pyarrow as pa
import pyarrow.parquet as pq

from .acquisition import guard_storage, read_json, registry, sha256
from .catalog import make_catalog, remember, rows_for_split
from .document import SCHEMA, VERSION, WORD, Rejected, digest, sketch

SPLITS = ("train", "validation", "test")


def new_summary():
    return {"documents": 0, "clean_bytes": 0}


def add_size(counter, size):
    counter["documents"] += 1
    counter["clean_bytes"] += size


def update_logical(state, split, row):
    state.update(f"{split}:{row['document_id']}:{row['content_sha256']}\n".encode("ascii"))


def write_corpus(db, target, by_language, config, root):
    buffers = {split: [] for split in SPLITS}
    stats = defaultdict(lambda: defaultdict(new_summary))
    sizes = []
    changes = Counter()
    shards = []

    def flush(split):
        rows = buffers[split]
        if not rows:
            return
        # Two times uncompressed UTF-8 plus bounded metadata covers Parquet staging overhead.
        reserve = 2 * sum(row["normalized_size_bytes"] + 4096 for row in rows)
        guard_storage(root, config["storage_limit_bytes"], reserve)
        index = sum(shard["split"] == split for shard in shards)
        relative = f"{split}/part-{index:05}.parquet"
        final = target / relative
        temporary = final.with_suffix(".tmp")
        table = pa.Table.from_pylist(rows, schema=SCHEMA)
        pq.write_table(table, temporary, compression="zstd", row_group_size=256)
        temporary.replace(final)
        shards.append(
            {
                "path": relative,
                "split": split,
                "rows": len(rows),
                "bytes": final.stat().st_size,
                "sha256": sha256(final),
            }
        )
        rows.clear()

    for split in SPLITS:
        (target / split).mkdir(exist_ok=True)
    for split, row in rows_for_split(db, by_language, config["weights"]):
        size = row["normalized_size_bytes"]
        sizes.append(size)
        changes.update(row["quality_flags"])
        for group in ("language", "source_id", "domain", "license", "source_shard"):
            add_size(stats[group][row[group]], size)
        add_size(stats["split"][split], size)
        add_size(stats["split_language"][f"{split}:{row['language']}"], size)
        buffers[split].append(row)
        if len(buffers[split]) == config["output_shard_rows"]:
            flush(split)
    for split in SPLITS:
        flush(split)
    shards.sort(key=lambda entry: entry["path"])
    logical = hashlib.sha256()
    for shard in shards:
        for row in parquet_documents(target / shard["path"], ["document_id", "content_sha256"]):
            update_logical(logical, shard["split"], row)
    return (
        shards,
        logical.hexdigest(),
        {
            "distributions": {group: dict(buckets) for group, buckets in stats.items()},
            "text_size_bytes": {"mean": statistics.mean(sizes), "median": statistics.median(sizes)},
            "normalization_flags": dict(changes),
            "documents": len(sizes),
            "clean_bytes": sum(sizes),
            "stored_parquet_bytes": sum(shard["bytes"] for shard in shards),
        },
    )


def parquet_documents(path, columns=None):
    for batch in pq.ParquetFile(path).iter_batches(
        batch_size=128, columns=columns, use_threads=False
    ):
        yield from batch.to_pylist()


def documents(dataset, split, *, language=None, columns=None):
    """Iterate a single explicit split without opening held-out shards."""
    manifest = read_json(dataset / "manifest.json")
    projected = None if columns is None else list(dict.fromkeys([*columns, "language"]))
    for shard in manifest["shards"]:
        if shard["split"] != split:
            continue
        for row in parquet_documents(dataset / shard["path"], projected):
            if language is None or row["language"] == language:
                yield row if columns is None else {name: row[name] for name in columns}


def validate(dataset):
    manifest = read_json(dataset / "manifest.json")
    if manifest["schema_version"] != 1 or manifest["processing_version"] != VERSION:
        raise ValueError("Unknown corpus schema or processing version")
    config = manifest["config"]
    stats = read_json(dataset / "statistics.json")
    if sha256(dataset / "statistics.json") != manifest["statistics_sha256"]:
        raise ValueError("Statistics integrity failure")
    if sha256(dataset / "sources.json") != manifest["sources_sha256"]:
        raise ValueError("Source registry integrity failure")
    if read_json(dataset / "sources.json") != config["sources"]:
        raise ValueError("Sources differ from the build configuration")
    source_keys = {
        (entry["source_id"], entry["revision"], entry["language"], entry["path"]): entry
        for entry in registry(config)
    }
    logical = hashlib.sha256()
    ids = set()
    hashes = set()
    listed = set()
    counts = defaultdict(new_summary)
    byte_count = 0
    for shard in manifest["shards"]:
        split = shard["split"]
        name = shard["path"]
        if split not in SPLITS or name in listed or name != f"{split}/{name.rsplit('/', 1)[-1]}":
            raise ValueError("Unsafe or duplicate shard path")
        path = dataset / name
        if path.is_symlink() or path.suffix != ".parquet" or path.stat().st_size != shard["bytes"]:
            raise ValueError("Unexpected shard file")
        listed.add(name)
        if sha256(path) != shard["sha256"]:
            raise ValueError(f"Checksum mismatch in {name}")
        schema = pq.ParquetFile(path).schema_arrow
        if not schema.equals(SCHEMA) or schema.metadata != SCHEMA.metadata:
            raise ValueError(f"Schema mismatch in {name}")
        row_count = 0
        for row in parquet_documents(path):
            if any(value is None for value in row.values()):
                raise ValueError(f"Null field in {name}")
            text = row["text"]
            identifier = row["document_id"]
            content_hash = row["content_sha256"]
            size = len(text.encode("utf-8"))
            source = source_keys.get(
                (row["source_id"], row["source_revision"], row["language"], row["source_shard"])
            )
            if (
                not source
                or source["license"] != row["license"]
                or row["snapshot"] != source["snapshot"]
                or row["attribution"] != source["attribution"]
                or row["domain"] != f"{source['language']}.wikipedia.org"
                or row["processing_version"] != VERSION
            ):
                raise ValueError("Invalid document provenance")
            stable_key = ":".join(
                [
                    row["source_id"],
                    row["source_revision"],
                    row["language"],
                    row["source_document_id"],
                ]
            )
            if (
                row["normalized_size_bytes"] != size
                or digest(text) != content_hash
                or digest(stable_key) != identifier
                or row["raw_size_bytes"] < 1
            ):
                raise ValueError("Document identity or content integrity failure")
            if identifier in ids or content_hash in hashes:
                raise ValueError("Duplicate identity or normalized content across the corpus")
            ids.add(identifier)
            hashes.add(content_hash)
            add_size(counts[f"{split}:{row['language']}"], size)
            byte_count += size
            row_count += 1
            update_logical(logical, split, row)
        if row_count != shard["rows"]:
            raise ValueError(f"Row count mismatch in {name}")
    present = {path.relative_to(dataset).as_posix() for path in dataset.glob("*/*.parquet")}
    expected = {f"{split}:{lang}" for split in SPLITS for lang in ("en", "es")}
    if set(counts) != expected or listed != present:
        raise ValueError("Missing split, language or shard")
    if (
        len(ids) != stats["documents"]
        or byte_count != stats["clean_bytes"]
        or dict(counts) != stats["distributions"]["split_language"]
        or sum(shard["bytes"] for shard in manifest["shards"]) != stats["stored_parquet_bytes"]
        or byte_count < config["minimum_bytes"]
        or logical.hexdigest() != manifest["logical_sha256"]
    ):
        raise ValueError("Manifest or corpus totals disagree")
    return {
        "documents": len(ids),
        "clean_bytes": byte_count,
        "splits": dict(counts),
        "logical_sha256": logical.hexdigest(),
    }


def audit_near_duplicates(dataset):
    """Reconstruct only the fingerprint index, independently of the staging database."""
    config = read_json(dataset / "manifest.json")["config"]
    filters = config["filters"]
    columns = ["document_id", "content_sha256", "normalized_size_bytes", "language", "text"]
    checked = 0
    with closing(make_catalog(":memory:")) as db:
        for split in SPLITS:
            for row in documents(dataset, split, columns=columns):
                keys = sketch(WORD.findall(row.pop("text").casefold()), filters["near_sketch_size"])
                try:
                    remember(db, row, keys, config["seed"], filters)
                except Rejected as error:
                    raise ValueError(f"Unexpected duplicate during final audit: {error}") from error
                checked += 1
    return {"documents_checked": checked, "duplicates": 0}


def write_card(path, dataset_id, stats):
    distribution = stats["distributions"]["split_language"]
    lines = [
        f"# {dataset_id}",
        "",
        f"{stats['documents']:,} documentos y {stats['clean_bytes']:,} bytes UTF-8 limpios.",
        "La representación geográfica y temática puede ser desigual.",
        "",
        "| Partición e idioma | Documentos | Bytes limpios |",
        "| --- | ---: | ---: |",
    ]
    lines.extend(
        f"| {key} | {item['documents']} | {item['clean_bytes']} |"
        for key, item in sorted(distribution.items())
    )
    lines.extend(
        [
            "",
            "Textos de colaboradores de Wikipedia. Consulta el artículo enlazado y su historial.",
            "El registro conserva la licencia CC BY-SA 3.0 declarada en el snapshot y las",
            "transformaciones por documento. Las excepciones de licencia y atribución individual",
            "deben revisarse si se propone redistribuir el corpus.",
            "",
            "Los filtros automatizados pueden omitir datos sensibles y textos duplicados.",
            "Validation y test se reservan para evaluación y se excluyen del tokenizador.",
            "",
            "[Tarjeta de la fuente](https://huggingface.co/datasets/wikimedia/wikipedia)",
            "[Licencia declarada](https://creativecommons.org/licenses/by-sa/3.0/)",
            "[Términos de Wikimedia](https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use)",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")
