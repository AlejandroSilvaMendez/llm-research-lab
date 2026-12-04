"""Extract G1.1 pilot text locally. This module has no network or training entry point."""

import re
import unicodedata
import urllib.parse
import xml.etree.ElementTree as ET
from html.parser import HTMLParser

from .g11_select import ROOT, cache, payload
from .g11_transfer import digest

CC_BY = "https://creativecommons.org/licenses/by/4.0/"
CC_BY_SA = "https://creativecommons.org/licenses/by-sa/4.0/"
OGL = "https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/"
WIKI_TERMS = "https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use#7._Licensing_of_Content"
BOE_TERMS = "https://www.boe.es/informacion/aviso_legal/index.php"
WORD = re.compile(r"[^\W\d_]+", re.UNICODE)
EMAIL = re.compile(r"\b[\w.+-]+@[\w.-]+\.[a-z]{2,}\b", re.I)
ORCID = re.compile(r"\b(?:\d{4}-){3}[\dX]{4}\b", re.I)
ID_ES = re.compile(r"\b(?:\d{8}|[XYZ]\d{7})[A-Z]\b")
URL = re.compile(r"https?://\S+", re.I)
CONTACT = re.compile(
    r"(?im)\b(?:nombre y apellidos|domicilio particular|historia cl[ií]nica|"
    r"datos de contacto|tel[eé]fono|n[uú]mero de identificaci[oó]n)\s*[:=]\s*"
    r"(?:\+?\d[\d .-]{6,}|\w+\s+\w+)"
)
BOE_PERSON = re.compile(r"(?m)\b(?:D\.(?:ª|ña\.)?|Dña\.|Doña|Don)\s+[A-ZÁÉÍÓÚÑ][a-záéíóúñ]+")
RIGHTS_ALERT = re.compile(
    r"(?i)todos los derechos reservados|all rights reserved|used with permission|"
    r"reproducido con (?:permiso|autorizaci[oó]n)|"
    r"\{\{(?:copyright|copyvio|plagio|traducci[oó]n autom[aá]tica)\b"
)
MODEL_DISCLOSURE = re.compile(
    r"(?i)\b(?:chatgpt|claude(?:\s+ai)?|gemini\s+ai|copilot|texto generado por ia|"
    r"generative ai was used|contenido generado por inteligencia artificial)\b"
)
INTRO = re.compile(r"(?im)^[ \t]*(?:\d+[.)]?[ \t]+)?(?P<label>introducci[oó]n|introduction)[ \t]*$")
REFERENCES = re.compile(
    r"(?im)^[ \t]*(?:\d+[.)]?[ \t]+)?"
    r"(?:referencias(?: bibliogr[aá]ficas)?|references|bibliograf[ií]a|"
    r"agradecimientos|acknowledg(?:e)?ments|conflicto de intereses|"
    r"declaraci[oó]n de conflicto de inter[eé]s)[ \t]*$"
)
BY_4 = re.compile(r"(?i)creativecommons\.org/licenses/by/4\.0(?:/|\b)|\bcc[\s-]+by\s+4\.0\b")
BY_NC_ND = re.compile(
    r"(?i)creativecommons\.org/licenses/by-(?:nc|nd|sa)|\bcc[\s-]+by[-\s]+(?:nc|nd|sa)\b"
)
DOI = re.compile(r"\b10\.\d{4,9}/[^\s\"<>]+", re.I)
EN = set("the of and to in that is was for with this from were are this which have an".split())
ES = set("de la el en los las y que del con para una por como se esta su al entre".split())
VOID = set("area base br col embed hr img input link meta param source track wbr".split())
BLOCK = set("p li h2 h3 h4 h5 div section article blockquote pre dd dt tbody tr".split())


def clean(text):
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"(?<=\w)-[ \t]*\n[ \t]*(?=\w)", "", text)
    text = URL.sub(" ", text)
    return "\n".join(" ".join(line.split()) for line in text.splitlines() if line.strip())


def pii_flags(text):
    return {
        "email": len(EMAIL.findall(text)),
        "orcid": len(ORCID.findall(text)),
        "national_id": len(ID_ES.findall(text)),
        "contact_context": len(CONTACT.findall(text)),
    }


def language_guess(text):
    words = WORD.findall(text.lower())
    es = sum(w in ES for w in words)
    en = sum(w in EN for w in words)
    if es + en < 10 or max(es, en) < 1.5 * min(es, en):
        return "uncertain", es, en
    return ("es" if es > en else "en"), es, en


class ExtractHTML(HTMLParser):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.stack = []
        self.parts = {}
        self.links = []
        self.html_language = ""

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)
        if tag not in VOID:
            self.handle_endtag(tag)

    def handle_starttag(self, tag, attrs):
        values = dict(attrs)
        classes = (values.get("class") or "").split()
        identity = values.get("id") or ""
        if tag == "html":
            self.html_language = values.get("lang", "")
        if tag == "a" and values.get("href"):
            self.links.append((values["href"], (values.get("rel") or "").split()))
        area, excluded = self.stack[-1][1:] if self.stack else (None, False)
        if self.mode == "boe" and "bloque" in classes and re.fullmatch(r"a\d+[a-z]*", identity):
            area = identity
        if self.mode == "intef" and "iDevice_content" in classes:
            area = identity or "lesson"
        excluded |= tag in {
            "script",
            "style",
            "figure",
            "figcaption",
            "footer",
            "nav",
            "aside",
            "form",
        } or bool({"nota", "jurisprudencia", "exe-author", "exe-text-activity"} & set(classes))
        if area and not excluded and tag in BLOCK | {"br"}:
            self.parts.setdefault(area, []).append("\n")
        if tag not in VOID:
            self.stack.append((tag, area, excluded))

    def handle_endtag(self, tag):
        for i in range(len(self.stack) - 1, -1, -1):
            if self.stack[i][0] == tag:
                if self.stack[i][1] and not self.stack[i][2] and tag in BLOCK:
                    self.parts.setdefault(self.stack[i][1], []).append("\n")
                del self.stack[i:]
                break

    def handle_data(self, data):
        if self.stack:
            _, area, excluded = self.stack[-1]
            if area and not excluded:
                self.parts.setdefault(area, []).append(data)


def details(
    record,
    *,
    raw,
    body="",
    license_url="",
    revision="",
    group=None,
    reason=None,
    date=None,
    linked_group=None,
    doi=None,
    ocr=False,
    rights_anchor=None,
    bilingual_layout=False,
):
    return {
        **{key: record[key] for key in ("source", "language", "domain", "stratum", "url")},
        "raw_bytes": len(raw.encode("utf-8")),
        "raw_pii": pii_flags(raw),
        "body": body,
        "license_url": license_url,
        "revision": revision,
        "source_group": group or record.get("group") or record["url"],
        "rights_evidence_url": record["rights"],
        "rights_anchor": rights_anchor,
        "reason": reason,
        "year": date if date is not None else record.get("year"),
        "linked_group": linked_group,
        "doi": doi,
        "ocr_flag": ocr,
        "bilingual_layout": bilingual_layout,
    }


def wiki_documents(record, data):
    meta = payload(record["rights"]).get("query", {}).get("rightsinfo", {})
    right = re.sub(r"/deed(?:\.[\w-]+)?/?$", "", meta.get("url") or "")
    right = right.replace("http:", "https:").rstrip("/") + "/"
    origin_ids = {
        row["pageid"]: row["timestamp"]
        for row in payload(record["frame"]).get("query", {}).get("recentchanges", [])
    }
    for page in data.get("query", {}).get("pages", []):
        source_id = page.get("pageid")
        if not source_id:
            continue
        rev = next(iter(page.get("revisions", [])), {})
        rev_id = rev.get("revid")
        text = page.get("extract", "")
        markup = rev.get("slots", {}).get("main", {}).get("content", "")
        timestamp = origin_ids.get(source_id) or rev.get("timestamp")
        wikidata = page.get("pageprops", {}).get("wikibase_item")
        group = f"{record['source']}:{source_id}"
        if not rev_id or not timestamp or right != CC_BY_SA:
            reason = "rights_or_revision_unverified"
        elif page.get("redirect") or "disambiguation" in page.get("pageprops", {}):
            reason = "redirect_or_disambiguation"
        elif page.get("pagelanguage") != record["language"]:
            reason = "language_mismatch"
        elif RIGHTS_ALERT.search(markup):
            reason = "third_party_rights"
        elif MODEL_DISCLOSURE.search(markup):
            reason = "llm_disclosure_or_mention"
        else:
            reason = None
        if record["domain"] == "encyclopedia" and source_id not in origin_ids:
            reason = "post_snapshot_origin_unverified"
        url = page.get("fullurl") or record["url"]
        revision_url = f"https://{record['source']}/w/index.php?oldid={rev_id}" if rev_id else url
        # Remove extracts' terminal references and external link sections.
        body = re.split(
            r"(?im)^\s*={2,}\s*(?:references|external links|referencias|enlaces externos|"
            r"bibliograf[ií]a|notes|notas)\s*={2,}\s*$",
            text,
            maxsplit=1,
        )[0]
        yield details(
            {**record, "url": revision_url},
            raw=text,
            body=body,
            license_url=right,
            revision=str(rev_id or ""),
            group=group,
            linked_group=wikidata
            or next((f"{x.get('lang')}:{x.get('title')}" for x in page.get("langlinks", [])), None),
            date=int(timestamp[:4]) if timestamp else None,
            reason=reason,
            rights_anchor=WIKI_TERMS,
        )


def intef_document(record, data, *, credits_data=None):
    source = data.decode("utf-8", "replace")
    if credits_data is None:
        credits_data = cache(record["rights"]) or b""
    credits = credits_data.decode("utf-8", "replace")
    page, licence = ExtractHTML("intef"), ExtractHTML("credits")
    page.feed(source)
    licence.feed(credits)
    allowed = {CC_BY, CC_BY_SA}

    def licence_links(parser):
        return {
            urllib.parse.urljoin("https://creativecommons.org", link)
            .replace("http:", "https:")
            .removesuffix("deed.es")
            .rstrip("/")
            + "/"
            for link, rel in parser.links
            if "license" in rel
        }

    page_licence = licence_links(page)
    credits_licence = licence_links(licence)
    common = page_licence & credits_licence & allowed
    body = "\n".join("".join(part) for part in page.parts.values())
    reason = None if len(common) == 1 and page_licence <= allowed else "rights_unverified"
    if RIGHTS_ALERT.search(body):
        reason = "third_party_rights"
    if MODEL_DISCLOSURE.search(body):
        reason = "llm_disclosure_or_mention"
    date = re.search(r"(?i)(?:instituto[^<]{0,150}|INTEF[^<]{0,30})(20[12]\d)", credits)
    return details(
        record,
        raw=body,
        body=body,
        license_url=next(iter(common), ""),
        revision=digest(data),
        reason=reason,
        date=int(date[1]) if date else None,
        rights_anchor="license links in lesson and project credits; no embedded media",
    )


def scielo_document(record, data):
    text_path = ROOT / "pdf-text" / (digest(record["url"].encode()) + ".txt")
    if not text_path.exists():
        return details(record, raw="", reason="pdf_extraction_unavailable")
    text = text_path.read_text(encoding="utf-8")
    beginning = INTRO.search(text)
    stop = REFERENCES.search(text, beginning.end()) if beginning else None
    body = text[beginning.end() : stop.start() if stop else len(text)] if beginning else ""
    if body and len(list(INTRO.finditer(text))) > 1:
        body = "\n\n".join(
            part for part in re.split(r"\n[ \t]*\n", body) if language_guess(part)[0] != "en"
        )
    body = re.sub(
        r"(?im)^[ \t]*(?:ISSN\b.*|(?:figura|figure|tabla|table)\s+\d+[^\n]*|"
        r"revista de ciencias tecnol[oó]gicas[^\n]*|\d{1,3})[ \t]*$",
        "",
        body,
    )
    # Article license can be on the first page or after the bibliography, not in citations.
    frame = re.sub(
        r"\s+",
        " ",
        text[: (beginning.start() if beginning else 3500)]
        + "\n"
        + (text[max(len(text) - 4000, stop.end()) :] if stop else text[-3200:]),
    )
    sidecar = ROOT / "pdf-links" / (digest(record["url"].encode()) + ".txt")
    links = sidecar.read_text(encoding="utf-8") if sidecar.exists() else ""
    attribution = BY_4.search(frame)
    explicit_page = re.search(
        r"(?i)creative commons(?: (?:attribution|reconocimiento))? 4\.0",
        frame,
    )
    linked_notice = bool(explicit_page and BY_4.search(links) and not BY_NC_ND.search(links))
    verified = bool(attribution or linked_notice)
    context = (
        frame[max(0, attribution.start() - 140) : attribution.end() + 100] if attribution else ""
    )
    if not verified:
        reason = "license_not_verified_cc_by"
    elif BY_NC_ND.search(context):
        reason = "license_conflict"
    elif not beginning or not stop:
        reason = "article_body_boundaries_unverified"
    elif MODEL_DISCLOSURE.search(text):
        reason = "llm_disclosure_or_mention"
    else:
        reason = None
    doi = DOI.search(text[:3000])
    ocr = "\ufffd" in text or (len(WORD.findall(body)) < 300 if body else True)
    return details(
        record,
        raw=text,
        body=body,
        license_url=CC_BY if verified else "",
        revision=digest(data),
        reason=reason,
        doi=doi[0].rstrip(".,;)") if doi else None,
        ocr=ocr,
        rights_anchor="article CC BY 4.0 notice/link outside main body" if verified else None,
        bilingual_layout=len({m["label"].lower() for m in INTRO.finditer(text)}) > 1,
    )


def get_xml_text(element):
    return " ".join(" ".join(element.itertext()).split()) if element is not None else ""


def jats_document(record, data):
    try:
        tree = ET.fromstring(data)
    except ET.ParseError:
        return details(record, raw="", reason="xml_unavailable")
    info = tree.find("./front/article-meta")
    if info is None:
        return details(record, raw="", reason="article_metadata_unavailable")
    permissions = info.find("permissions")
    explicit = [
        link
        for elem in (permissions.iter() if permissions is not None else [])
        for attr, link in elem.attrib.items()
        if attr.endswith("href")
    ]
    license_url = next(
        (
            x
            for x in explicit
            if re.fullmatch(r"https?://creativecommons\.org/licenses/by/\d\.\d/?", x)
        ),
        "",
    )
    article_licence = get_xml_text(permissions)
    conflict = BY_NC_ND.search(article_licence + " ".join(explicit))
    body_element = tree.find("body")
    ignored = {"fig", "table-wrap", "boxed-text", "supplementary-material", "media"}
    paragraphs = []

    def collect(element):
        if element.tag in ignored:
            return
        if element.tag == "p":
            paragraphs.append(get_xml_text(element))
            return
        for child in element:
            collect(child)

    if body_element is not None:
        collect(body_element)
    body = "\n".join(paragraphs)
    raw = get_xml_text(tree)
    reason = None if license_url and not conflict else "license_not_verified_cc_by"
    if MODEL_DISCLOSURE.search(raw):
        reason = "llm_disclosure_or_mention"
    return details(
        record,
        raw=raw,
        body=body,
        license_url=license_url,
        revision=digest(data),
        reason=reason,
        doi=record.get("group"),
        rights_anchor="JATS article-meta/permissions",
    )


def boe_documents(record, data):
    source = data.decode("utf-8", "replace")
    parser = ExtractHTML("boe")
    parser.feed(source)
    audit = (cache(BOE_TERMS) or b"").decode("utf-8", "replace")
    notice = bool(re.search(r"(?is)car[aá]cter.{0,45}informativ", source))
    checked = "27 de junio de 2024" in audit and "reutilizaci" in audit and notice
    for part, fragments in sorted(
        parser.parts.items(), key=lambda row: (int(re.match(r"a(\d+)", row[0])[1]), row[0])
    ):
        body = "".join(fragments)
        yield details(
            {**record, "url": record["url"] + "#" + part},
            raw=body,
            body=body,
            license_url=BOE_TERMS if checked else "",
            revision=digest(data),
            date=int(record["group"].split("-")[2]),
            reason=(
                "boe_terms_or_notice_unverified"
                if not checked
                else "possible_personal_names"
                if BOE_PERSON.search(body)
                else None
            ),
            rights_anchor="AEBOE, texto consolidado de carácter meramente informativo",
        )


def uk_documents(record, data):
    try:
        root = ET.fromstring(data)
    except ET.ParseError:
        yield details(record, raw="", reason="xml_unavailable")
        return
    metadata = next((el for el in root if el.tag.endswith("}Metadata")), None)
    if metadata is None:
        yield details(record, raw="", reason="article_metadata_unavailable")
        return
    rights = ET.tostring(metadata, encoding="unicode")
    rendered = (record.get("rights_html") or cache(record["rights"]) or b"").decode(
        "utf-8", "replace"
    )
    allowed = bool(cache(OGL)) and (
        "open-government-licence/version/3" in rights
        or (
            "open-government-licence/version/3" in rendered
            and "except where otherwise stated" in re.sub(r"<[^>]+>", "", rendered).lower()
        )
    )
    body = next((el for el in root.iter() if el.tag.endswith("}Body")), None)
    if body is None:
        yield details(record, raw="", reason="article_body_boundaries_unverified")
        return
    revision = digest(data)
    for index, element in enumerate((e for e in body.iter() if e.tag.endswith("}P1")), 1):
        paragraphs = [get_xml_text(el) for el in element.iter() if el.tag.endswith("}Text")]
        text = "\n".join(paragraphs)
        section = element.get("id", f"section-{index}")
        yield details(
            {**record, "url": record["url"] + "#" + section},
            raw=text,
            body=text,
            license_url=OGL if allowed else "",
            revision=revision,
            reason=None if allowed else "license_not_verified_in_document",
            rights_anchor="source legislation notice and OGL v3",
        )
