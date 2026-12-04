"""Reviewed Wikimedia adapter, host disk guard, and sealed GEN-01 TRAIN reuse."""

import bz2
import hashlib
import json
import os
import re
import shutil
import subprocess
from array import array
from urllib.parse import urlencode, urlsplit
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from pyarrow import parquet

from .g11_extract import MODEL_DISCLOSURE, RIGHTS_ALERT
from .g12_catalog import canonical
from .g12_flex_bulk import LICENSE, REPO_URL
from .g12_sources import chunks, source_doc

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


# Bulk exports contain wikitext and no template expansion. Keep conservative
# prose, with explicit attribution to the revision and its page history.
WIKIBOOKS_LICENSE = "https://creativecommons.org/licenses/by-sa/4.0/"
WIKIBOOKS_NOTICE = re.compile(
    r"copyright|derechos reservados|\{\{[^{}\n]*(?:licen[cs]|copyright|"
    r"fair[ _-]?use|permission|permiso|no libre|nonfree|non-commercial|by-nc)",
    re.IGNORECASE,
)
WIKIBOOKS_TEMPLATE = re.compile(r"\{\{[^{}]*\}\}")


def wikibooks_prose(raw):
    if RIGHTS_ALERT.search(raw) or MODEL_DISCLOSURE.search(raw) or WIKIBOOKS_NOTICE.search(raw):
        return ""
    text = re.sub(r"<!--.*?-->", "", raw, flags=re.S)
    for _ in range(8):
        stripped = WIKIBOOKS_TEMPLATE.sub("", text)
        if stripped == text:
            break
        text = stripped
    if "{{" in text or "}}" in text:
        return ""
    text = re.sub(r"\[\[(?:[\w-]+:)[^\[\]]*\]\]", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\[\[(?:[^\[\]|]*\|)?([^\[\]]+)\]\]", r"\1", text)
    text = re.sub(
        r"<(?:ref|gallery|math|source|syntaxhighlight|blockquote|poem)\b[^>]*>.*?</[^>]+>",
        "",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    text = re.sub(r"<[^>]*>", "", text)
    return re.sub(r"(?m)^([=*#;:]+)[ \t]*|=+[ \t]*$", "", text).replace("'''", "").replace("''", "")


def wikibooks_dump(path, shard):
    lang = shard["locale"]
    host = f"{lang}.wikibooks.org"
    parser = ET.XMLPullParser(("start", "end"))
    root = None
    project_checked = False
    expanded = 0
    prior_tail = b""
    with bz2.open(path, "rb") as archive:
        while data := archive.read(256 * 1024):
            expanded += len(data)
            if expanded > shard["max_expanded_bytes"]:
                raise ValueError("Wikibooks export exceeds expansion limit")
            if b"<!DOCTYPE" in prior_tail + data:
                raise ValueError("Unexpected declaration in Wikimedia export")
            prior_tail = data[-8:]
            parser.feed(data)
            for event, node in parser.read_events():
                if root is None:
                    if (
                        not node.tag.endswith("}mediawiki")
                        or node.get("{http://www.w3.org/XML/1998/namespace}lang") != lang
                    ):
                        raise ValueError("Wikibooks export identity differs")
                    root = node
                if event != "end":
                    continue
                if node.tag.endswith("}siteinfo"):
                    base = node.findtext("{*}base", "")
                    if urlsplit(base).hostname != host:
                        raise ValueError("Wikibooks project differs")
                    project_checked = True
                if not node.tag.endswith("}page"):
                    continue
                if not project_checked:
                    raise ValueError("Wikibooks export has no verified site information")
                title = node.findtext("{*}title", "")
                revision = node.find("{*}revision")
                if (
                    node.findtext("{*}ns") == "0"
                    and node.find("{*}redirect") is None
                    and title
                    and revision is not None
                ):
                    rev = revision.findtext("{*}id", "")
                    raw = revision.findtext("{*}text", "")
                    if raw and len(raw) <= 256_000 and rev.isascii() and rev.isdecimal():
                        url = f"https://{host}/w/index.php?oldid={rev}"
                        history = f"https://{host}/w/index.php?" + urlencode(
                            {"title": title, "action": "history"}
                        )
                        book = title.split("/", 1)[0].casefold()
                        for body in chunks(wikibooks_prose(raw)):
                            yield source_doc(
                                "wikibooks-dump",
                                lang,
                                "education",
                                url,
                                body,
                                license=WIKIBOOKS_LICENSE,
                                proof=[
                                    shard["archive_evidence"],
                                    shard["rights_evidence"],
                                    history,
                                ],
                                revision=rev,
                                attribution=f"{title}; Wikibooks contributors; {history}",
                                alias=f"wikibook:{host}:{book}",
                                author="Wikibooks contributors by history",
                            )
                root.remove(node)
        parser.close()
        if not project_checked:
            raise ValueError("Wikibooks export has no verified site information")


ARXIV_CC_BY_4 = "https://creativecommons.org/licenses/by/4.0/"
ARXIV_LABEL = "Creative Commons - Attribution - " + ARXIV_CC_BY_4


def arxiv_papers(rows, shard):
    for row in rows:
        identity = row["id"]
        metadata = row["metadata"]
        if not isinstance(identity, str) or not re.fullmatch(
            r"(?:[0-9]{4}\.[0-9]{4,5}|[a-zA-Z.-]+/[0-9]{7})", identity
        ):
            continue
        url = f"https://arxiv.org/abs/{identity}"
        authors = metadata.get("authors")
        if (
            row["source"] != "arxiv-papers"
            or metadata.get("url") != url
            or metadata.get("license") != ARXIV_LABEL
            or not isinstance(authors, str)
            or not authors.strip()
            or not row["text"]
        ):
            continue
        for body in chunks(row["text"]):
            yield source_doc(
                "common-pile-arxiv",
                "en",
                "science",
                url,
                body,
                license=ARXIV_CC_BY_4,
                proof=[url, shard["url"], shard["rights_evidence"]],
                revision=shard["revision"],
                attribution=f"{authors}; arXiv:{identity}",
                alias=[f"arxiv:{identity}", f"doi:10.48550/arxiv.{identity}"],
                author=authors,
            )


ELTEC_LICENSE = "https://creativecommons.org/licenses/by/4.0/"
ELTEC_RECORD = "https://zenodo.org/records/4662603"
ELTEC_NAME = "ELTeC-spa-0.9.1.zip"
ELTEC_GIT = "https://github.com/COST-ELTeC/ELTeC-spa/blob/6c0160ea2524cead72904b11992959748434aa57"
ELTEC_MEMBER = re.compile(r"ELTeC-spa-0\.9\.1/level1/(SPA[0-9]{4}_[^/]+\.xml)")


def eltec_public_body(root):
    ns = {"t": "http://www.tei-c.org/ns/1.0"}
    if root.tag != "{http://www.tei-c.org/ns/1.0}TEI":
        return None
    if root.get("{http://www.w3.org/XML/1998/namespace}lang") != "es":
        return None
    header = root.find("t:teiHeader/t:fileDesc", ns)
    if header is None:
        return None
    license_node = header.find("t:publicationStmt/t:availability/t:licence", ns)
    if license_node is None or license_node.get("target") != ELTEC_LICENSE:
        return None
    title = header.findtext("t:titleStmt/t:title", "", ns).strip()
    authors = [
        node.text.strip() for node in header.findall("t:titleStmt/t:author", ns) if node.text
    ]
    credits = [
        node.text.strip()
        for node in header.findall("t:titleStmt/t:respStmt/t:name", ns)
        if node.text
    ]
    dates = [re.search(r"\([0-9]{4}[-–]([0-9]{4})\)$", author) for author in authors]
    pub = header.findtext("t:sourceDesc/t:bibl[@type='firstEdition']/t:date", "", ns).strip()
    if (
        not title
        or not authors
        or not credits
        or any(date is None or not 1500 <= int(date[1]) <= 1945 for date in dates)
        or not re.fullmatch(r"[0-9]{4}", pub)
        or not 1500 <= int(pub) <= 1929
    ):
        return None
    # Reject modern printed editions and credits that identify a translation.
    for entry in header.findall("t:sourceDesc/t:bibl", ns):
        if entry.get("type") not in {"printSource", "unspecified"}:
            continue
        date = entry.find("t:date", ns)
        if date is None:
            return None
        date_text = " ".join((date.get("when", ""), "".join(date.itertext())))
        years = re.findall(r"(?<![0-9])[0-9]{4}", date_text)
        if not years or any(int(year) > 1929 for year in years):
            return None
    for entry in header.findall(".//t:resp", ns):
        if re.search(r"traduc|translat", "".join(entry.itertext()), flags=re.I):
            return None
    body = root.find("t:text/t:body", ns)
    if body is None:
        return None
    for parent in list(body.iter()):
        for child in list(parent):
            if child.tag.rsplit("}", 1)[-1] in {"note", "figure", "table", "fw"}:
                # Preserve intervening prose attached to the removed annotation.
                if child.tail:
                    previous = list(parent).index(child) - 1
                    if previous < 0:
                        parent.text = (parent.text or "") + child.tail
                    else:
                        sibling = parent[previous]
                        sibling.tail = (sibling.tail or "") + child.tail
                parent.remove(child)
    paragraphs = ["".join(node.itertext()).strip() for node in body.findall(".//t:p", ns)]
    return title, authors, credits, pub, "\n".join(paragraphs)


def eltec_novels(path, shard):
    with ZipFile(path) as archive:
        members = archive.infolist()
        if (
            len(members) > 500
            or sum(entry.file_size for entry in members) > shard["max_expanded_bytes"]
        ):
            raise ValueError("ELTeC ZIP exceeds expansion limits")
        for entry in members:
            match = ELTEC_MEMBER.fullmatch(entry.filename)
            if match is None:
                continue
            if entry.file_size > 8 * 1024**2:
                raise ValueError("ELTeC TEI member exceeds limit")
            raw = archive.read(entry)
            if b"<!DOCTYPE" in raw:
                raise ValueError("Unexpected declaration in ELTeC TEI")
            root = ET.fromstring(raw)
            result = eltec_public_body(root)
            if result is None:
                continue
            title, authors, credits, year, text = result
            name = match[1]
            identity = name.split("_", 1)[0]
            if root.get("{http://www.w3.org/XML/1998/namespace}id") != identity:
                raise ValueError("ELTeC TEI identity differs")
            url = f"{ELTEC_GIT}/level1/{name}"
            author = "; ".join(authors)
            credit = "; ".join(credits)
            for body in chunks(text):
                yield source_doc(
                    "eltec-spa",
                    "es",
                    "prose",
                    url,
                    body,
                    license=ELTEC_LICENSE,
                    proof=[url, ELTEC_RECORD],
                    revision=shard["revision"],
                    attribution=f"{author}; {title}; Spanish Novel Corpus, ELTeC; {credit}",
                    alias=f"eltec:{identity}",
                    author=author,
                    era=year,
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
