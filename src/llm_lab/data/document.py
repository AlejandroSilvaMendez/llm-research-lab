"""Document schema, conservative normalization and auditable filters."""

import hashlib
import heapq
import re
import unicodedata
import zlib
from collections import Counter
from urllib.parse import urlsplit

import pyarrow as pa

VERSION = "0.1.0"
SCHEMA = pa.schema(
    [
        ("document_id", pa.string()),
        ("source_id", pa.string()),
        ("source_revision", pa.string()),
        ("source_document_id", pa.string()),
        ("source_url", pa.string()),
        ("language", pa.string()),
        ("text", pa.string()),
        ("content_sha256", pa.string()),
        ("raw_size_bytes", pa.int64()),
        ("normalized_size_bytes", pa.int64()),
        ("license", pa.string()),
        ("retrieved_at", pa.string()),
        ("quality_flags", pa.list_(pa.string())),
        ("processing_version", pa.string()),
        ("domain", pa.string()),
        ("snapshot", pa.string()),
        ("attribution", pa.string()),
        ("source_shard", pa.string()),
    ],
    metadata={b"document_schema_version": b"1"},
)
WORD = re.compile(r"[^\W\d_]+", re.UNICODE)
STOP = {
    "en": set(
        (
            "the and of in is was were are with from for this that by "
            "have has not which their his its an"
        ).split()
    ),
    "es": set(
        (
            "el la los las del en con por para una que como fue son "
            "desde esta este sus entre al sobre más también"
        ).split()
    ),
}
HTML = re.compile(r"</?(?:html|body|script|div|span|p|a|br|iframe)\b[^>]*>", re.I)
LINK = re.compile(r"https?://|www\.", re.I)
AD = re.compile(r"(?i)\b(?:buy now|free shipping|limited time offer|compra ahora|envío gratis)\b")
NAV = re.compile(
    r"(?im)^(?:privacy policy|cookie policy|log in|sign up|iniciar sesión|política de cookies)\s*$"
)
SECRET = re.compile(
    r"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----"
    r"|\b(?:AKIA|ASIA)[A-Z0-9]{16}\b"
    r"|\b(?:gh[pousr]_[A-Za-z0-9]{25,}|github_pat_[A-Za-z0-9_]{20,}|sk-[A-Za-z0-9_-]{24,})\b"
    r"|(?i:\b(?:api[_ -]?key|access[_ -]?token|password)\s*[:=]\s*['\"]?[A-Za-z0-9_+/-]{12,})"
)
PERSONAL = re.compile(
    r"(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b"
    r"|\b\d{3}-\d{2}-\d{4}\b"
    r"|\+\d{1,3}[- .]\(?\d{2,4}\)?[- .]\d{2,4}[- .]\d{3,5}\b"
    r"|(?i:\b(?:social security|passport number|número de pasaporte|identificación personal)"
    r"\s*[:=]\s*[A-Z0-9-]{5,20})"
)


class Rejected(ValueError):
    """Rejection reason contains neither document text nor private data."""


def digest(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def normalize(text):
    if (
        not isinstance(text, str)
        or "\ufffd" in text
        or any(0xD800 <= ord(character) <= 0xDFFF for character in text)
    ):
        raise Rejected("corrupt_text")
    flags = []
    if "\r" in text:
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        flags.append("line_endings")
    nfc = unicodedata.normalize("NFC", text)
    if nfc != text:
        flags.append("unicode_nfc")
    cleaned = "".join(char for char in nfc if char in "\n\t" or unicodedata.category(char) != "Cc")
    if cleaned != nfc:
        flags.append("control_characters")
    # Keep indentation and internal whitespace for lists, equations and code-like notation.
    text = "\n".join(line.rstrip(" \t") for line in cleaned.split("\n")).strip("\n")
    if text != cleaned:
        flags.append("trailing_spaces_or_empty_edges")
    if not text.strip():
        raise Rejected("empty_text")
    return text, flags


def identify(words, expected, settings):
    hits = {lang: sum(word in keys for word in words) for lang, keys in STOP.items()}
    language = max(hits, key=hits.get)
    total = sum(hits.values())
    if (
        hits[language] < settings["min_language_hits"]
        or hits[language] / total < settings["min_language_share"]
    ):
        raise Rejected("ambiguous_or_bilingual")
    if language != expected:
        raise Rejected("language_disagreement")
    return language


def quality(text, size, settings):
    if size < settings["min_bytes"]:
        raise Rejected("too_short")
    if size > settings["max_bytes"]:
        raise Rejected("too_long")
    if SECRET.search(text):
        raise Rejected("potential_secret")
    if PERSONAL.search(text):
        raise Rejected("potential_sensitive_personal_data")
    if HTML.search(text):
        raise Rejected("html_residue")
    if sum(char.isalpha() for char in text) / len(text) < settings["min_letters_fraction"]:
        raise Rejected("symbol_ratio")
    if len(LINK.findall(text)) > settings["max_url_count"]:
        raise Rejected("link_density")
    if len(AD.findall(text)) >= 2 or len(NAV.findall(text)) >= 3:
        raise Rejected("spam_or_navigation")
    lines = [line.strip() for line in text.splitlines() if len(line.strip()) >= 12]
    if (
        len(lines) >= 5
        and Counter(lines).most_common(1)[0][1] / len(lines) > (settings["max_repeated_line_share"])
    ):
        raise Rejected("repeated_lines")


def sketch(words, size):
    if len(words) < 30:
        return ()
    return tuple(
        heapq.nsmallest(
            size,
            {
                zlib.crc32(" ".join(shingle).encode("utf-8"))
                for shingle in zip(words, words[1:], words[2:], words[3:], strict=False)
            },
        )
    )


def make_document(row, source, settings, retrieved_at):
    key, url, raw = row.get("id"), row.get("url"), row.get("text")
    if not isinstance(key, str) or not key or not isinstance(url, str):
        raise Rejected("missing_source_metadata")
    parsed = urlsplit(url)
    domain = f"{source['language']}.wikipedia.org"
    if parsed.scheme != "https" or parsed.netloc != domain or not parsed.path.startswith("/wiki/"):
        raise Rejected("unexpected_source_page")
    text, flags = normalize(raw)
    size = len(text.encode("utf-8"))
    quality(text, size, settings)
    words = WORD.findall(text.casefold())
    language = identify(words, source["language"], settings)
    content_hash = digest(text)
    stable_key = f"{source['source_id']}:{source['revision']}:{language}:{key}"
    return {
        "document_id": digest(stable_key),
        "source_id": source["source_id"],
        "source_revision": source["revision"],
        "source_document_id": key,
        "source_url": url,
        "language": language,
        "text": text,
        "content_sha256": content_hash,
        "raw_size_bytes": len(raw.encode("utf-8")),
        "normalized_size_bytes": size,
        "license": source["license"],
        "retrieved_at": retrieved_at,
        "quality_flags": flags,
        "processing_version": VERSION,
        "domain": domain,
        "snapshot": source["snapshot"],
        "attribution": source["attribution"],
        "source_shard": source["path"],
    }, sketch(words, settings["near_sketch_size"])
