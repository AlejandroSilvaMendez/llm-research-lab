"""Bounded, cached HTTP sampling for the G1.1 CPU pilot. No automatic retries."""

import argparse
import datetime as dt
import fcntl
import hashlib
import http.client
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

try:
    from .identity import PURPOSE, user_agent
except ImportError:  # run as a script from this directory
    from identity import PURPOSE, user_agent

LIMIT = 5_000_000_000
WIRE_ALLOWANCE = 131_072
# External discovery (official pages searched in the browser) has no exposed byte meter.
DISCOVERY_RESERVE = 100_000_000
ROOT = Path("artifacts/data-pilot/g1.1")
PRODUCT = "LLMResearchLab-G11/0.1"
USER_AGENT = f"{PRODUCT} ({PURPOSE})"
REQUEST_DEADLINE_S = 20


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


def cache_key(url, byte_range=None):
    if byte_range is None:
        return digest(url.encode())
    start, end = byte_range
    return digest(f"{url}\nRange: bytes={start}-{end}".encode())


def utc():
    return dt.datetime.now(dt.UTC).isoformat(timespec="seconds")


def save_json(path, value):
    with path.with_suffix(".tmp").open("w", encoding="utf-8") as stream:
        stream.write(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    path.with_suffix(".tmp").replace(path)
    descriptor = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


class BudgetError(RuntimeError):
    pass


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class Ledger:
    def __init__(self, root=ROOT, limit=LIMIT, reserve=DISCOVERY_RESERVE):
        self.root = root
        self.limit = limit
        self.reserve = reserve
        self.path = root / "transfer.json"
        self.opener = urllib.request.build_opener(NoRedirect())

    def load(self):
        if self.path.exists():
            state = json.loads(self.path.read_text(encoding="utf-8"))
            if (state["limit"], state["discovery_reserve"]) != (self.limit, self.reserve):
                raise BudgetError("Existing transfer bounds cannot change")
            return state
        return {"limit": self.limit, "discovery_reserve": self.reserve, "attempts": []}

    @staticmethod
    def charged(state):
        return (
            state["discovery_reserve"]
            + sum(state.get("additional_reserves", {}).values())
            + sum(r["charged"] for r in state["attempts"])
        )

    def reserve_external(self, name, amount):
        if not name or amount <= 0:
            raise ValueError("A named positive reserve is required")
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        with (self.root / "transfer.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            state = self.load()
            reserves = state.setdefault("additional_reserves", {})
            if name in reserves:
                if reserves[name] != amount:
                    raise BudgetError("An existing reserve cannot change")
                return
            if self.charged(state) + amount > self.limit:
                raise BudgetError("External reserve would exceed the transfer limit")
            reserves[name] = amount
            save_json(self.path, state)

    def fetch(
        self,
        url,
        cap,
        *,
        accept=None,
        refresh=False,
        byte_range=None,
        ceiling=None,
        as_path=False,
        deadline_seconds=REQUEST_DEADLINE_S,
        stop=None,
    ):
        if urllib.parse.urlsplit(url).scheme != "https" or cap <= 0:
            raise ValueError("HTTPS URL and positive body limit required")
        if byte_range is not None:
            start, end = byte_range
            if not 0 <= start <= end or end - start + 1 != cap:
                raise ValueError("Range must have exactly the requested body cap")
        key = cache_key(url, byte_range)
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        (self.root / "http").mkdir(exist_ok=True, mode=0o700)
        path = self.root / "http" / key
        with (self.root / "transfer.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            state = self.load()
            if path.exists() and not refresh:
                if as_path:
                    with path.open("rb") as stream:
                        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
                    size = path.stat().st_size
                else:
                    data = path.read_bytes()
                    checksum, size = digest(data), len(data)
                expected = next(
                    (
                        row["sha256"]
                        for row in reversed(state["attempts"])
                        if row.get("cache_key", cache_key(row["url"])) == key
                        and row["status"] == "ok"
                    ),
                    None,
                )
                if checksum == expected and size <= cap:
                    return path if as_path else data
                raise BudgetError("Cached response integrity or size does not match")
            # Reserve even for timeouts and interrupted requests, including an excess probe byte.
            reservation = 2 * (cap + 1) + WIRE_ALLOWANCE
            if self.charged(state) + reservation > min(self.limit, ceiling or self.limit):
                raise BudgetError("G1.1 transfer limit would be exceeded")
            row = {
                "url": url,
                "started": utc(),
                "status": "reserved",
                "body_cap": cap,
                "charged": reservation,
                "body_bytes": 0,
            }
            if byte_range is not None:
                row.update(cache_key=key, requested_range=list(byte_range))
            state["attempts"].append(row)
            save_json(self.path, state)
            request = urllib.request.Request(
                url,
                headers={
                    "User-Agent": user_agent(PRODUCT, urllib.parse.urlsplit(url).hostname or ""),
                    "Accept-Encoding": "identity",
                    "Accept": accept or "*/*",
                },
            )
            if byte_range is not None:
                request.add_header("Range", f"bytes={start}-{end}")
            received = bytearray()
            count = 0
            checksum = hashlib.sha256()
            temporary = path.with_suffix(".tmp")
            stream = temporary.open("wb") if as_path else None
            try:
                deadline = time.monotonic() + deadline_seconds
                with self.opener.open(request, timeout=30 if as_path else 8) as response:
                    if byte_range is not None:
                        value = response.headers.get("Content-Range", "")
                        match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", value)
                        if (
                            response.status != 206
                            or not match
                            or (int(match[1]), int(match[2])) != byte_range
                            or int(match[3]) <= end
                        ):
                            raise ValueError("Range not honored exactly")
                        row["content_range"] = value
                    for header in ("X-Revision", "ETag", "Last-Modified"):
                        if value := response.headers.get(header):
                            row[header.lower()] = value
                    length = response.headers.get("Content-Length")
                    if length is not None and int(length) > cap:
                        raise ValueError("Content-Length exceeds per-response cap")
                    while True:
                        if time.monotonic() > deadline:
                            raise TimeoutError("Request deadline exceeded")
                        if stop:
                            stop()
                        block = response.read1(
                            min(1024 * 1024 if as_path else 65536, cap + 1 - count)
                        )
                        if not block:
                            break
                        count += len(block)
                        if count > cap:
                            raise ValueError("Response exceeds per-response cap")
                        if stream is not None:
                            stream.write(block)
                        else:
                            received.extend(block)
                        checksum.update(block)
                    if length is not None and int(length) != count:
                        raise ValueError("Partial response")
                    if response.headers.get("Content-Encoding", "identity") != "identity":
                        raise ValueError("Expected an uncompressed response")
                    if byte_range is not None and count != cap:
                        raise ValueError("Partial range body")
                if stream is not None:
                    stream.flush()
                    os.fsync(stream.fileno())
                    stream.close()
                else:
                    temporary.write_bytes(received)
                temporary.replace(path)
                row.update(
                    status="ok", sha256=checksum.hexdigest(), charged=2 * count + WIRE_ALLOWANCE
                )
                return path if as_path else bytes(received)
            except (OSError, ValueError, http.client.HTTPException) as error:
                row.update(status="error", error=type(error).__name__)
                if isinstance(error, urllib.error.HTTPError):
                    row["http_status"] = error.code
                    row["retry_after"] = error.headers.get("Retry-After")
                    if error.code in (301, 302, 303, 307, 308):
                        row["redirect_location"] = error.headers.get("Location")
                    error.close()
                else:
                    row["reason"] = str(error)[:180]
                return None
            finally:
                if stream is not None:
                    stream.close()
                    temporary.unlink(missing_ok=True)
                row.update(finished=utc(), body_bytes=count)
                save_json(self.path, state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    ledger = Ledger()
    for name, url, cap, *accept in json.loads(args.manifest.read_text(encoding="utf-8")):
        try:
            data = ledger.fetch(url, cap, accept=accept[0] if accept else None)
            entry = next(row for row in reversed(ledger.load()["attempts"]) if row["url"] == url)
            print(
                name,
                entry["status"],
                len(data or b""),
                entry.get("http_status", entry.get("reason", "")),
                flush=True,
            )
        except BudgetError as error:
            print(name, error, flush=True)


if __name__ == "__main__":
    main()
