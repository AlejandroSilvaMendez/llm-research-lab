"""Pinned Wikipedia Parquet acquisition with a persistent response-body budget."""

import hashlib
import http.client
import json
import logging
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlencode, urlsplit

LOG = logging.getLogger(__name__)
BLOCK = 1024 * 1024
HEX_SHA = re.compile(r"[0-9a-f]{64}")
REVISION = re.compile(r"[0-9a-f]{40}")
SHARD = re.compile(r"\d{8}\.(en|es)/train-\d{5}-of-\d{5}\.parquet")


def write_json(path, payload):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, sort_keys=True)
        stream.write("\n")
    temporary.replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def disk_used(root):
    return sum(
        item.stat().st_size for item in root.rglob("*") if item.is_file() and not item.is_symlink()
    )


def guard_storage(root, ceiling, reserve=0):
    if disk_used(root) + reserve > ceiling:
        raise ValueError("Data Engine storage budget exceeded")


def registry(config):
    """Validate the allowlisted adapter and yield independent shard specifications."""
    for source in config["sources"]:
        if source["repository"] != "wikimedia/wikipedia" or source["license"] != "CC-BY-SA-3.0":
            raise ValueError("Source or content license is not approved by this adapter")
        if not REVISION.fullmatch(source["revision"]):
            raise ValueError("Source revision must be a fixed Git SHA")
        for shard in source["shards"]:
            match = SHARD.fullmatch(shard["path"])
            if (
                not match
                or match[1] != shard["language"]
                or not shard["path"].startswith(source["snapshot"] + ".")
                or not HEX_SHA.fullmatch(shard["sha256"])
                or type(shard["size"]) is not int
                or not 0 < shard["size"] <= config["transfer_limit_bytes"]
            ):
                raise ValueError("Invalid Wikipedia shard")
            yield {**{key: value for key, value in source.items() if key != "shards"}, **shard}


def cache_path(root, source):
    # Content address supports sharing the sample and full run without a second download.
    return root / "cache" / (source["sha256"] + ".parquet")


class HTTPSRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        target = urlsplit(newurl)
        if target.scheme != "https" or target.username or target.password:
            raise ValueError("Rejected non-HTTPS or authenticated redirect")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def open_https(request):
    return urllib.request.build_opener(HTTPSRedirect()).open(request, timeout=35)


def fetch(root, source, config, *, opener=open_https, pause=time.sleep):
    target = cache_path(root, source)
    if target.exists():
        if target.stat().st_size != source["size"] or sha256(target) != source["sha256"]:
            raise ValueError("Cached Parquet failed integrity check")
        return target

    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(".part")
    ledger_path = root / "transfer.json"
    ledger = read_json(ledger_path) if ledger_path.exists() else {"total_bytes": 0, "by_shard": {}}
    limit = config["transfer_limit_bytes"]
    size = source["size"]
    for attempt in range(config["retries"] + 1):
        offset = partial.stat().st_size if partial.exists() else 0
        if offset == size:
            break
        if offset > size or ledger["total_bytes"] + size - offset > limit:
            raise ValueError("Download exceeds the remaining transfer budget")
        # A unique request URL avoids a stale cached signed CDN redirect on retries.
        query = urlencode({"download": "true", "request": time.time_ns()})
        url = (
            f"https://huggingface.co/datasets/{source['repository']}"
            f"/resolve/{source['revision']}/{source['path']}?{query}"
        )
        headers = {"Accept-Encoding": "identity", "User-Agent": "llm-research-lab/0.1"}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        try:
            with opener(urllib.request.Request(url, headers=headers)) as response:
                if response.status == 206:
                    if response.headers.get("Content-Range") != f"bytes {offset}-{size - 1}/{size}":
                        raise ValueError("Unexpected HTTP Content-Range")
                elif response.status == 200:
                    offset = 0
                else:
                    raise ValueError(f"Unexpected HTTP status {response.status}")
                remaining = size - offset
                length = response.headers.get("Content-Length")
                if length is not None and int(length) != remaining:
                    raise ValueError("Content-Length does not match the pinned shard")
                if ledger["total_bytes"] + remaining > limit:
                    raise ValueError("HTTP response exceeds the remaining transfer budget")
                guard_storage(root, config["storage_limit_bytes"], remaining)
                LOG.info("Fetching %s at byte %d", source["path"], offset)
                with partial.open("ab" if offset else "wb") as stream:
                    while remaining:
                        block = response.read(min(BLOCK, remaining))
                        if not block:
                            raise OSError("Truncated HTTP response")
                        transferred = len(block)
                        ledger["total_bytes"] += transferred
                        shard_bytes = ledger["by_shard"]
                        key = source["sha256"]
                        shard_bytes[key] = shard_bytes.get(key, 0) + transferred
                        write_json(ledger_path, ledger)
                        stream.write(block)
                        remaining -= transferred
            break
        except (OSError, http.client.HTTPException) as error:
            if attempt == config["retries"]:
                raise
            # urllib errors may contain temporary signed URLs. Avoid logging those.
            LOG.warning("Transfer interrupted (%s); retry %d", type(error).__name__, attempt + 1)
            pause(2**attempt)
    if (
        not partial.exists()
        or partial.stat().st_size != size
        or sha256(partial) != source["sha256"]
    ):
        raise ValueError("Downloaded Parquet failed size or SHA-256 verification")
    os.rename(partial, target)
    return target


def transfer_bytes(root):
    path = Path(root) / "transfer.json"
    return read_json(path)["total_bytes"] if path.exists() else 0
