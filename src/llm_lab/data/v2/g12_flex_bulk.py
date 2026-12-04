"""Fixed, bounded Wikimedia Parquet input for the adaptive data worker."""

import hashlib
import re
import time
import urllib.parse
import urllib.request

from pyarrow import parquet

from .g11_transfer import BudgetError, Ledger
from .g12_catalog import canonical, disk_guard
from .g12_sources import chunks, source_doc

SOURCE = "wikipedia-parquet"
REPO_URL = "https://huggingface.co/datasets/wikimedia/wikipedia"
LICENSE = "https://creativecommons.org/licenses/by-sa/3.0/"
ALLOWED_CDN = {
    "us.aws.cdn.hf.co",
    "us.gcp.cdn.hf.co",
    "cas-bridge.xethub.hf.co",
    "cdn-lfs.huggingface.co",
    "cdn-lfs-us-1.huggingface.co",
    "cdn-lfs-eu-1.huggingface.co",
    "cdn-lfs.hf.co",
    "cdn-lfs-us-1.hf.co",
    "cdn-lfs-eu-1.hf.co",
}


class BulkRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        target = urllib.parse.urlsplit(newurl)
        if target.scheme != "https" or target.netloc not in ALLOWED_CDN:
            return None
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def blocked_attempt(attempts):
    eligible = [
        row
        for row in attempts
        if not (
            row.get("http_status") == 302
            and urllib.parse.urlsplit(row.get("redirect_location") or "").hostname
            in {"us.aws.cdn.hf.co", "us.gcp.cdn.hf.co"}
        )
    ]
    if not eligible or eligible[-1]["status"] == "ok":
        return False
    last = eligible[-1]
    return (
        len(eligible) >= 2
        or last.get("retry_after")
        or last.get("http_status") in {401, 403, 404, 429, 451, 501}
    )


def open_shard(worker, item):
    url = f"{REPO_URL}/resolve/{worker.flex['wiki_revision']}/{item['path']}?download=true"
    previous = [a for a in worker.ledger.load()["attempts"] if a["url"] == url]
    if blocked_attempt(previous):
        return None
    space = disk_guard(worker.base, worker.budget)
    if (
        space["free_bytes"] - item["size"] < worker.budget["min_free"]
        or space["work_logical_bytes"] + item["size"] > worker.budget["working_bytes"]
    ):
        raise BudgetError("Disk reserve for Wikimedia shard")
    bulk = Ledger(worker.ledger.root, limit=worker.ledger.limit, reserve=worker.ledger.reserve)
    bulk.opener = urllib.request.build_opener(BulkRedirect())
    started = time.monotonic()
    worker.bulk_progress = {
        "shard": item["path"],
        "operation": "download",
        "planned_body_bytes": item["size"],
    }
    worker.checkpoint("acquiring")
    path = bulk.fetch(
        url,
        item["size"],
        ceiling=worker.active_cap,
        as_path=True,
        deadline_seconds=900,
        stop=worker.check_stop,
    )
    if path is None:
        # One bounded retry on the next sweep for a transient error.
        return None
    with path.open("rb") as stream:
        if (
            path.stat().st_size != item["size"]
            or hashlib.file_digest(stream, "sha256").hexdigest() != item["sha256"]
        ):
            raise ValueError("Pinned Wikimedia Parquet does not match size/SHA-256")
    worker.bulk_progress = {
        "shard": item["path"],
        "operation": "clean",
        "body_bytes": item["size"],
        "download_elapsed_s": round(time.monotonic() - started),
    }
    return parquet.ParquetFile(path)


def shard_page(worker, lane, cursor):
    index, group, offset = (cursor or (0, 0, 0))[:3]
    files = worker.flex["wiki_shards"][lane["language"]]
    if index >= len(files):
        return (), None, "catalog_exhausted"
    item = files[index]
    tag = lane["language"], index
    if tag not in worker.shard_files:
        source = open_shard(worker, item)
        if source is None:
            # Move on after a terminal error or the second attempt.
            uri = f"{REPO_URL}/resolve/{worker.flex['wiki_revision']}/{item['path']}?download=true"
            attempts = [a for a in worker.ledger.load()["attempts"] if a["url"] == uri]
            terminal = blocked_attempt(attempts)
            # A fourth cursor component marks the sole retry without repeating a checkpoint.
            return (
                (),
                [index + 1, 0, 0] if terminal else [index, group, offset, 1],
                "shard_unavailable",
            )
        worker.shard_files = {k: v for k, v in worker.shard_files.items() if k[0] != tag[0]}
        worker.shard_files[tag] = source
    source = worker.shard_files[tag]
    group_rows = source.metadata.row_group(group).num_rows
    stop = min(group_rows, offset + worker.flex["wiki_batch_rows"])
    worker.bulk_progress = {
        "shard": item["path"],
        "operation": "clean",
        "row_group": group,
        "next_row": stop,
        "rows_in_group": group_rows,
    }
    batch_key = tag, group
    if batch_key not in worker.shard_batches:
        worker.shard_batches = {k: v for k, v in worker.shard_batches.items() if k[0][0] != tag[0]}
        worker.shard_batches[batch_key] = source.read_row_group(
            group, columns=["id", "url", "text"]
        )
    tbl = worker.shard_batches[batch_key].slice(offset, stop - offset)
    nxt = (
        [index, group, stop]
        if stop < group_rows
        else [index, group + 1, 0]
        if group + 1 < source.num_row_groups
        else [index + 1, 0, 0]
    )

    def records():
        for row in range(tbl.num_rows):
            worker.check_stop()
            identity, url = tbl["id"][row].as_py(), tbl["url"][row].as_py()
            lang = lane["language"]
            host = f"{lang}.wikipedia.org"
            if (
                not re.fullmatch(r"\d+", str(identity))
                or not url
                or urllib.parse.urlsplit(url).netloc != host
            ):
                continue
            keys = [f"wiki-id:{lang}:{identity}", canonical(url)]
            if worker.excluded(keys) or worker.prior_origin(keys):
                continue
            body = tbl["text"][row].as_py()
            if not body:
                continue
            for part in chunks(body):
                doc = source_doc(
                    SOURCE,
                    lang,
                    "encyclopedia",
                    url,
                    part,
                    license=LICENSE,
                    proof=[
                        REPO_URL,
                        f"{REPO_URL}/blob/{worker.flex['wiki_revision']}/{item['path']}",
                    ],
                    revision=worker.flex["wiki_revision"],
                    attribution=f"Wikipedia contributors; {url}",
                    alias=keys,
                )
                doc["archive_sha256"] = item["sha256"]
                doc["requested_origin_keys"] = keys
                yield doc

    return records(), nxt, "page"
