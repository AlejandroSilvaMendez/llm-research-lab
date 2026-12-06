"""Metered, bounded HTTPS retrieval backed by a durable phase ledger."""
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request, HTTPRedirectHandler, build_opener
import json
import os
import shutil
import sqlite3
import time

ROOT = Path(__file__).resolve().parent
GIB = 2**30
MI = 2**20
HEADROOM = 1*MI
OVERHEAD = 32768
USER_AGENT = "LLMResearchLab-P6.2/1.0 (corpus research; contact via the project repository)"
HOSTS = {
    "gutenberg.pglaf.org": 2.2,
    "descargas.intef.es": 1.2,
    "espanol.libretexts.org": 1.5,
    "www.ebi.ac.uk": 0.7,
    "api.plos.org": 1.2,
    "journals.plos.org": 1.2,
    "huggingface.co": 1.2,
    "www.gutenberg.org": 2.2,
    "api.openverse.org": 2.2,
    "revistas.ucm.es": 1.5,
    "revistas.unal.edu.co": 1.5,
    "zenodo.org": 1.5,
    "es.wikisource.org": 1.2,
}


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class LimitReached(RuntimeError):
    pass


class RouteUnavailable(RuntimeError):
    pass


class Transfer:
    def __init__(self, root=ROOT, limit=10*GIB, disk=20*GIB, limit_seconds=4*3600, opener=None):
        self.root = root
        self.limit = limit
        self.disk_limit = disk
        self.deadline = int((root/"phase-start").read_text()) + limit_seconds
        self.store = root/"responses"
        self.store.mkdir(exist_ok=True)
        self.db = sqlite3.connect(root/"transfer.sqlite")
        self.db.row_factory = sqlite3.Row
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS requests(
                attempt INTEGER PRIMARY KEY, url TEXT, host TEXT, source TEXT, kind TEXT,
                started REAL, finished REAL, maximum INTEGER, actual INTEGER DEFAULT 0,
                charged INTEGER, outcome TEXT, status INTEGER, digest TEXT, content_type TEXT,
                last_modified TEXT, location TEXT, error TEXT);
            CREATE INDEX IF NOT EXISTS requests_url ON requests(url);
        """)
        self.db.execute("UPDATE requests SET outcome='interrupted' WHERE outcome='reserved'")
        self.db.commit()
        self.opener = opener or build_opener(NoRedirect())
        for path in self.store.glob(".attempt-*.part"):
            path.unlink()

    def check_time(self):
        if time.time() >= self.deadline:
            raise LimitReached("four-hour acquisition and processing ceiling")

    def fetch(self, url, *, source, kind, maximum, retry=False):
        self.check_time()
        parts = urlsplit(url)
        host = parts.hostname
        if parts.scheme != "https" or host not in HOSTS or parts.username or parts.password or parts.port:
            raise ValueError("HTTPS host outside the audited provider allowlist")
        if host == "www.gutenberg.org" and not parts.path.startswith("/robot/"):
            raise ValueError("use Project Gutenberg's permitted machine endpoint or its listed mirror")
        if not isinstance(maximum,int) or maximum<=0:
            raise ValueError("invalid per-response bound")
        prior = self.db.execute("SELECT * FROM requests WHERE url=? ORDER BY attempt DESC LIMIT 1",(url,)).fetchone()
        if prior and prior["outcome"] == "ok":
            path = self.store/prior["digest"]
            if path.stat().st_size != prior["actual"] or path.stat().st_size > maximum:
                raise ValueError("cached response size drift")
            return path,dict(prior)
        if prior and (not retry or self.db.execute("SELECT COUNT(*) FROM requests WHERE url=?",(url,)).fetchone()[0]>=2):
            raise RouteUnavailable(f"earlier attempt {prior['attempt']} ended {prior['status'] or prior['outcome']}")
        if self.db.execute("SELECT 1 FROM requests WHERE host=? AND status IN (401,403,429,451) LIMIT 1",(host,)).fetchone():
            raise RouteUnavailable("provider denied access or throttled the phase")
        used = self.db.execute("SELECT COALESCE(SUM(charged),0) FROM requests").fetchone()[0]
        if used+maximum+OVERHEAD+HEADROOM > self.limit:
            raise LimitReached("transfer ceiling would be exceeded")
        files = sum(p.stat().st_size for p in self.root.rglob("*") if p.is_file())
        if files+maximum > self.disk_limit or shutil.disk_usage(self.root).free < maximum+64*MI:
            raise LimitReached("storage ceiling would be exceeded")
        past = self.db.execute("SELECT MAX(started) FROM requests WHERE host=?",(host,)).fetchone()[0]
        if past:
            time.sleep(max(0, past+HOSTS[host]-time.time()))
        self.check_time()
        with self.db:
            attempt = self.db.execute(
                "INSERT INTO requests(url,host,source,kind,started,maximum,charged,outcome) "
                "VALUES(?,?,?,?,?,?,?,'reserved')",
                (url,host,source,kind,time.time(),maximum,maximum+OVERHEAD)).lastrowid
        temp = self.store/f".attempt-{attempt}.part"
        actual = 0
        report = {"outcome":"failed","status":None,"digest":None,"content_type":None,
                  "last_modified":None,"location":None,"error":None}
        received = sha256()
        try:
            request = Request(url,headers={"User-Agent":USER_AGENT,"Accept-Encoding":"identity"})
            with self.opener.open(request,timeout=15) as response, temp.open("xb") as output:
                report["status"] = response.status
                report["content_type"] = response.headers.get("Content-Type")
                report["last_modified"] = response.headers.get("Last-Modified")
                if response.headers.get("Content-Encoding","identity").casefold() != "identity":
                    raise ValueError("unexpected encoded transport")
                length = response.headers.get("Content-Length")
                if length and int(length)>maximum:
                    raise ValueError("declared body above limit")
                while True:
                    self.check_time()
                    chunk = response.read(min(65536,maximum-actual+1))
                    if not chunk:
                        break
                    actual += len(chunk)
                    if actual>maximum:
                        raise ValueError("streamed response above limit")
                    received.update(chunk)
                    output.write(chunk)
                if length and int(length)!=actual:
                    raise ValueError("incomplete body")
                output.flush()
                os.fsync(output.fileno())
            report["digest"] = received.hexdigest()
            path = self.store/report["digest"]
            if not path.exists():
                temp.replace(path)
            report["outcome"] = "ok"
        except HTTPError as error:
            report.update(status=error.code,location=error.headers.get("Location"),
                          error=f"HTTP {error.code}")
            error.close()
            raise RouteUnavailable(f"HTTP {error.code} at {host}") from error
        except Exception as error:
            report["error"] = str(error)
            raise
        finally:
            temp.unlink(missing_ok=True)
            with self.db:
                self.db.execute("""UPDATE requests SET finished=?,actual=?,charged=?,outcome=?,status=?,digest=?,
                                   content_type=?,last_modified=?,location=?,error=? WHERE attempt=?""",
                                (time.time(),actual,(actual if report["outcome"]=="ok" else maximum)+OVERHEAD+1,
                                 *report.values(),attempt))
        return path,dict(self.db.execute("SELECT * FROM requests WHERE attempt=?",(attempt,)).fetchone())

    def close(self):
        self.db.close()
