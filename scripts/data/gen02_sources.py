"""Reviewed Wikimedia adapter, host disk guard, and sealed GEN-01 TRAIN reuse."""

import hashlib
import json
import os
import re
import shutil
import subprocess
from array import array
from urllib.parse import urlsplit

from g12_catalog import canonical
from g12_flex_bulk import LICENSE, REPO_URL
from g12_sources import chunks, source_doc
from pyarrow import parquet

CC = re.compile(
    r"https?://creativecommons\.org/(?:licenses/(?:by|by-sa)/(?:3\.0|4\.0)|publicdomain/zero/1\.0)/?"
)
BOE = "https://www.boe.es/informacion/aviso_legal/index.php"
OGL = "https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/"


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def physical_disk():
    """Resolve the actual Windows drive hosting the WSL distribution's VHD."""
    distro = os.environ["WSL_DISTRO_NAME"]
    script = r"""
$ErrorActionPreference='Stop'
$name=$env:WSL_DISTRO_NAME
$items=@(Get-ChildItem 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Lxss' |
    Get-ItemProperty | Where-Object DistributionName -eq $name)
if($items.Count -ne 1){throw "Cannot identify the WSL disk"}
$base=$items[0].BasePath -replace '^\\\\\?\\',''
$disk=[System.IO.DriveInfo]::new([System.IO.Path]::GetPathRoot($base))
Write-Output ($disk.AvailableFreeSpace.ToString([Globalization.CultureInfo]::InvariantCulture))
"""
    powershell = (
        shutil.which("powershell.exe")
        or "/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe"
    )
    env = dict(os.environ, WSL_DISTRO_NAME=distro)
    env["WSLENV"] = env.get("WSLENV", "") + ":WSL_DISTRO_NAME/w"
    result = subprocess.check_output(
        [powershell, "-NoProfile", "-NonInteractive", "-Command", script],
        env=env,
        timeout=15,
        text=True,
    ).strip()
    return int(result)


def wikimedia(path, shard):
    lang = shard["locale"]
    archive = parquet.ParquetFile(path)
    if archive.metadata.num_rows > 2_000_000:
        raise ValueError("Unexpected archive size in rows")
    for batch in archive.iter_batches(batch_size=256, columns=["id", "url", "text"]):
        for row in batch.to_pylist():
            identity, url = row["id"], row["url"]
            if (
                not url
                or not re.fullmatch(r"\d+", str(identity))
                or urlsplit(url).netloc != f"{lang}.wikipedia.org"
                or not row["text"]
            ):
                continue
            for body in chunks(row["text"]):
                yield source_doc(
                    "wikipedia-parquet",
                    lang,
                    "encyclopedia",
                    url,
                    body,
                    license=LICENSE,
                    proof=[REPO_URL, f"{REPO_URL}/blob/{shard['revision']}/{shard['origin_path']}"],
                    revision=shard["revision"],
                    attribution=f"Wikipedia contributors; {url}",
                    alias=[f"wiki-id:{lang}:{identity}", canonical(url)],
                )


def eligible(info):
    license = info.get("license", "")
    source = info.get("source")
    url = info.get("url", "")
    if not all(info.get(key) for key in ("aliases", "attribution", "revision", "proof")):
        return False
    if CC.fullmatch(license):
        return True
    if source == "boe" and license == BOE:
        return bool(
            re.fullmatch(r"https://www\.boe\.es/buscar/act\.php\?id=BOE-A-\d{4}-\d+.*", url)
        )
    if source == "uk-legislation" and license == OGL:
        return bool(re.match(r"https://www\.legislation\.gov\.uk/ukpga/", url))
    # Prior corpus had composite/public-domain labels and synthetic documents.
    # Leave these out unless a separate rights review supplies explicit evidence.
    return False


def reuse_train(catalog, plan, lab, legacy, guard):
    if catalog.meta("reuse_train"):
        return
    spec = plan["reuse"]
    snap = legacy.parent / "snapshots" / spec["snapshot"]
    manifest_path = snap / "manifest.local.json"
    if sha(manifest_path) != spec["manifest_sha256"]:
        raise ValueError("GEN-01 snapshot manifest mismatch")
    manifest = read(manifest_path)
    rows = [r for r in manifest["files"] if r["path"].startswith("train/")]
    keys = [r["path"][6:] for r in rows]
    cache = lab / "artifacts/train/GEN01-NIGHT/cache"
    cm = read(cache / "manifest.json")
    if (
        hashlib.sha256("".join(k + "\n" for k in keys).encode()).hexdigest()
        != cm["splits"]["train"]["order_sha256"]
        or sha(cache / "train.offsets.bin") != cm["splits"]["train"]["offsets_sha256"]
        or cm["provenance"]["logical_sha256"] != manifest["logical_sha256"]
        or cm["provenance"]["tokenizer_sha256"] != plan["tokenizer_sha256"]
    ):
        raise ValueError("GEN-01 reference counts do not match frozen TRAIN")
    offsets = array("Q")
    with (cache / "train.offsets.bin").open("rb") as f:
        offsets.fromfile(f, len(rows) + 1)
    catalog.db.execute("ATTACH DATABASE ? AS old", (f"file:{legacy}?mode=ro",))
    try:
        meta = {
            r[0]: (r[1], r[2])
            for r in catalog.db.execute(
                "SELECT id,info,content_hash FROM old.documents WHERE split='train'"
            )
        }
        existing = {r[0] for r in catalog.db.execute("SELECT id FROM documents")}
        catalog.db.execute("CREATE TEMP TABLE reuse_ids(id TEXT PRIMARY KEY,n INTEGER NOT NULL)")
        selected = []
        for idx, (key, row) in enumerate(zip(keys, rows, strict=True)):
            if idx % 128 == 0:
                guard()
            if not re.fullmatch(r"[a-f0-9]{64}", key) or key not in meta:
                raise ValueError("Unexpected GEN-01 training ID")
            info, pinned = meta[key]
            if key in existing or not eligible(json.loads(info)):
                continue
            src = snap / "train" / key
            dst = catalog.blobs / key
            if (
                row["sha256"] != pinned
                or sha(src) != pinned
                or (dst.exists() and sha(dst) != pinned)
            ):
                raise ValueError("GEN-01 training document integrity mismatch")
            if not dst.exists():
                os.link(src, dst)
            selected.append((key, offsets[idx + 1] - offsets[idx] - 2))
        with catalog.db:
            catalog.db.executemany("INSERT INTO reuse_ids VALUES (?,?)", selected)
            catalog.db.execute("""
                INSERT INTO documents SELECT d.id,d.fingerprint,d.group_id,d.source,d.language,
                    d.domain,d.author,d.region,d.era,d.journal,d.info,d.shingles,d.bytes,
                    d.content_hash,'train',r.n FROM old.documents d JOIN reuse_ids r ON r.id=d.id
                """)
            catalog.db.execute("""
                INSERT OR IGNORE INTO bands SELECT b.* FROM old.bands b JOIN reuse_ids r
                ON b.document_id=r.id
                """)
            catalog.db.execute("""
                INSERT OR IGNORE INTO aliases SELECT a.* FROM old.aliases a
                JOIN documents d ON a.group_id=d.group_id WHERE d.split IN ('train','quarantined')
                """)
            catalog.set_meta(
                "reuse_train", {"count": len(selected), "manifest": spec["manifest_sha256"]}
            )
    finally:
        catalog.db.execute("DETACH DATABASE old")
