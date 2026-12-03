"""Page-oriented acquisitions for the G1.2r recovery registry."""

import html
import re
import urllib.parse
import xml.etree.ElementTree as ET

from g11_extract import CC_BY, CC_BY_SA, MODEL_DISCLOSURE, RIGHTS_ALERT, jats_document
from g11_select import query
from g11_transfer import digest
from g11b_measure import START_HEADER, STOP_HEADER, Blocks, ns_link
from g12_catalog import canonical
from g12_sources import WIKI_RIGHTS, edia, government, source_doc, standard, wikisource

ARTIFACT_META = "info|pageprops|langlinks|redirects|revisions"
SOURCE_LINK = re.compile(r"""(?:https?:)?//(?:[a-z]+\.)?wikipedia\.org/[^\s\]|<>"']+""", re.I)
ARTICLE_RE = re.compile(r"pid=(S\d{4}-[0-9X]{4}\d+)", re.I)
ISSUE_RE = re.compile(r"sci_issuetoc[^\"']{0,150}?[&;]pid=([0-9X-]{15,20})", re.I)
EDIA_LINK = re.compile(
    r"https://descargas\.intef\.es/cedec/proyectoedia/([a-z0-9_./-]+)/index\.html"
)


def endpoint(host, path, **args):
    return "https://" + host + path + "?" + urllib.parse.urlencode(args)


def wikipedia_origin(page, lang):
    """Return direct aliases separately from cross-language grouping evidence."""
    host = f"{lang}.wikipedia.org"
    direct = [f"wiki-id:{lang}:{page['pageid']}"]
    group = []
    if page.get("fullurl"):
        direct.append(canonical(page["fullurl"]))
    for redirect in page.get("redirects", []):
        title = urllib.parse.quote(redirect["title"].replace(" ", "_"), safe="")
        direct.append(canonical(f"https://{host}/wiki/{title}"))
        if redirect.get("pageid"):
            direct.append(f"wiki-id:{lang}:{redirect['pageid']}")
    for link in page.get("langlinks", []):
        if link["lang"] in {"en", "es"}:
            title = urllib.parse.quote(link["title"].replace(" ", "_"), safe="")
            group.append(canonical(f"https://{link['lang']}.wikipedia.org/wiki/{title}"))
    if item := page.get("pageprops", {}).get("wikibase_item"):
        group.append("wikidata:" + item)
    return direct, group


def wiki_extract(worker, lane, cursor, wikipedia):
    lang = lane["language"]
    host = f"{lang}.{'wikipedia' if wikipedia else 'wikibooks'}.org"
    policy = query(host, meta="siteinfo", siprop="rightsinfo")
    licensing = worker.get_json(policy, 150_000)
    licensed = licensing.get("query", {}).get("rightsinfo", {}).get("url")
    if not licensed or ns_link(licensed) != CC_BY_SA:
        return [], None, "provider_license_unavailable"
    if wikipedia:
        attr = {
            "list": "allpages",
            "apnamespace": 0,
            "apfilterredir": "nonredirects",
            "apminsize": 2400,
            "aplimit": 20,
            "apfrom": lane["start"],
            "apto": lane["until"],
        }
        if cursor:
            attr["apcontinue"] = cursor
        index = worker.get_json(query(host, **attr), 400_000)
        nxt = index.get("continue", {}).get("apcontinue")
        ids = [
            a["pageid"]
            for a in index.get("query", {}).get("allpages", [])
            if not worker.prior_origin([f"wiki-id:{lang}:{a['pageid']}"])
        ]
        pages = []
        if ids:
            meta = worker.get_json(
                query(
                    host,
                    pageids="|".join(map(str, ids)),
                    prop=ARTIFACT_META,
                    inprop="url",
                    lllimit="max",
                    lllang="en" if lang == "es" else "es",
                    rdlimit="max",
                    rvprop="ids|timestamp",
                ),
                1_650_000,
            )
            if not meta or meta.get("continue"):
                return [], nxt, "origin_metadata_incomplete"
            pages = meta.get("query", {}).get("pages", [])
    else:
        attr = {
            "generator": "search",
            "gsrnamespace": 0,
            "gsrlimit": 20,
            "gsrsearch": lane["topic"],
            "prop": "info|pageprops|revisions",
            "rvprop": "ids|timestamp",
            "inprop": "url",
        }
        if cursor:
            attr["gsroffset"] = cursor
        index = worker.get_json(query(host, **attr), 1_500_000)
        pages = index.get("query", {}).get("pages", [])
        nxt = index.get("continue", {}).get("gsroffset")
    candidates = {}
    for page in pages:
        if (
            page.get("redirect")
            or not page.get("fullurl")
            or page.get("ns") != 0
            or "disambiguation" in page.get("pageprops", {})
        ):
            continue
        direct, other = (
            wikipedia_origin(page, lang) if wikipedia else ([canonical(page["fullurl"])], [])
        )
        if worker.prior_origin(direct) or worker.excluded(direct + other):
            continue
        revision = next(iter(page.get("revisions", [])), {})
        if revision.get("revid"):
            candidates[page["pageid"]] = (page, revision, direct, other)
    bodies = []
    if candidates:
        params = {
            "pageids": "|".join(map(str, sorted(candidates))),
            "prop": "revisions|extracts",
            "exintro": 1,
            "explaintext": 1,
            "exlimit": "max",
            "rvprop": "ids|timestamp|content",
            "rvslots": "main",
        }
        response = worker.get_json(query(host, **params), 2_200_000)
        for actual in response.get("query", {}).get("pages", []):
            if actual.get("pageid") not in candidates:
                continue
            page, revision, direct, other = candidates[actual["pageid"]]
            article = actual.get("extract")
            rev = next(iter(actual.get("revisions", [])), {})
            markup = rev.get("slots", {}).get("main", {}).get("content") or ""
            if (
                not article
                or not markup
                or rev.get("revid") != revision["revid"]
                or RIGHTS_ALERT.search(markup)
                or MODEL_DISCLOSURE.search(markup)
            ):
                continue
            refs = [canonical(link) for link in SOURCE_LINK.findall(markup)]
            if worker.excluded([key for key in refs if key]):
                continue
            alias = direct + other
            if not wikipedia:
                alias.append(f"wikibook:{host}:{page['title'].split('/')[0].casefold()}")
            doc = source_doc(
                "wikipedia" if wikipedia else host,
                lang,
                lane["domain"],
                f"https://{host}/w/index.php?oldid={rev['revid']}",
                article,
                license=CC_BY_SA,
                proof=[policy, WIKI_RIGHTS, page["fullurl"]],
                revision=str(rev["revid"]),
                attribution=page["fullurl"],
                alias=alias,
                author=None,
                era=rev["timestamp"][:4],
            )
            doc.pop("author")  # No assumption that an article title identifies a person.
            doc["requested_origin_keys"] = direct
            bodies.append(doc)
    return bodies, nxt, "page" if index else "catalog_unavailable"


def literature(worker, lane, cursor):
    work = lane["work"]
    host = "es.wikisource.org"
    uri = query(
        host,
        list="allpages",
        apprefix=work + "/",
        apnamespace=0,
        aplimit=15,
        apfilterredir="nonredirects",
        **({"apcontinue": cursor} if cursor else {}),
    )
    index = worker.get_json(uri, 450_000)
    pages = [p["title"] for p in index.get("query", {}).get("allpages", [])]
    if not cursor:
        pages.insert(0, work)
    nxt = index.get("continue", {}).get("apcontinue")
    docs = []
    current = (
        worker.get_json(
            query(host, titles="|".join(pages), prop="revisions", rvprop="ids", redirects=1),
            450_000,
        )
        if pages
        else {}
    )
    revisions = {
        x["title"]: next(iter(x.get("revisions", [])), {}).get("revid")
        for x in current.get("query", {}).get("pages", [])
        if not x.get("missing")
    }
    for title in pages:
        revision = revisions.get(title)
        if not revision or worker.prior_origin([f"{host}/w/index.php?oldid={revision}"]):
            continue
        key = "work-segment:" + title.casefold()
        if worker.prior_origin(
            [key, canonical("https://es.wikisource.org/wiki/" + title.replace(" ", "_"))]
        ):
            continue
        for doc in wikisource(worker, {**lane, "chapter": title}):
            doc["aliases"].append(key)
            doc["requested_origin_keys"] = [key, *[x for x in doc["aliases"] if "?oldid=" in x]]
            docs.append(doc)
    return docs, nxt, "page" if index else "edition_catalog_unavailable"


def author_key(name):
    words = re.findall(r"[^\W\d_]+", name.casefold())
    return "scientific-author:" + digest(" ".join(words).encode()) if words else None


class ScienceBlocks(Blocks):
    def __init__(self):
        super().__init__("science")
        self.author = None

    def handle_starttag(self, tag, attrs):
        values = dict(attrs)
        if tag == "meta" and values.get("name", "").lower() == "citation_author":
            self.author = self.author or author_key(values.get("content", ""))
        super().handle_starttag(tag, attrs)


def jats_author(data):
    root = ET.fromstring(data)
    author = root.find(".//contrib-group/contrib[@contrib-type='author']/name")
    if author is None:
        return None
    return author_key(
        " ".join([author.findtext("surname", ""), author.findtext("given-names", "")])
    )


def scielo_page(worker, lane, cursor):
    host = lane["host"]
    if ":" not in (cursor or ""):
        cursor = str(cursor or 0) + ":0"
    issue_idx, article_idx = map(int, cursor.split(":"))
    rights_root = endpoint(
        host, "/scielo.php", script="sci_issues", pid=lane["issn"], lng="es", nrm="iso"
    )
    overview = worker.get(rights_root, 700_000)
    if not overview:
        return [], None, "journal_index_unavailable"
    issues = list(
        dict.fromkeys(ISSUE_RE.findall(html.unescape(overview.decode("utf-8", "replace"))))
    )
    if issue_idx >= len(issues):
        return [], None, "journal_index_exhausted"
    toc = worker.get(
        endpoint(
            host, "/scielo.php", script="sci_issuetoc", pid=issues[issue_idx], lng="es", nrm="iso"
        ),
        750_000,
    )
    articles = (
        sorted(set(ARTICLE_RE.findall(html.unescape(toc.decode("utf-8", "replace")))))
        if toc
        else []
    )
    docs = []
    for pid in articles[article_idx : article_idx + 10]:
        key = "scielo-pid:" + pid
        link = endpoint(
            host, "/scielo.php", script="sci_arttext_plus", pid=pid, lng="es", nrm="iso", tlng="es"
        )
        if worker.prior_origin([key, canonical(link)]):
            continue
        raw = worker.get(link, 990_000)
        if not raw:
            continue
        text = raw.decode("utf-8", "replace")
        parser = ScienceBlocks()
        parser.feed(text)
        if {ns_link(x) for x in parser.rel_licenses} != {CC_BY}:
            worker.reject("scielo-" + lane["region"].lower(), "not_individual_cc_by")
            continue
        rendered = "\n" + "".join(parser.text)
        start = START_HEADER.search(rendered)
        stop = STOP_HEADER.search(rendered, start.end()) if start else None
        if not start or not stop:
            continue
        doi = re.search(r"\b10\.\d{4,9}/[a-z0-9._:/()\-]+", text[:30_000], re.I)
        keys = [key]
        if doi:
            keys.append("doi:" + doi[0].lower().rstrip("."))
        doc = source_doc(
            "scielo-" + lane["region"].lower(),
            "es",
            "science",
            link,
            rendered[start.end() : stop.start()],
            license=CC_BY,
            proof=[link],
            revision=digest(raw),
            attribution=link,
            alias=keys,
            author=parser.author,
            region=lane["region"],
            journal=lane["issn"],
            era=pid[10:14],
        )
        docs.append(doc)
    nxt = (
        f"{issue_idx}:{article_idx + 10}"
        if article_idx + 10 < len(articles)
        else f"{issue_idx + 1}:0"
        if issue_idx + 1 < len(issues)
        else None
    )
    return docs, nxt, "page"


def plos_page(worker, lane, cursor):
    start = int(cursor or 0)
    raw = worker.get_json(
        endpoint(
            "api.plos.org",
            "/search",
            q="*:*",
            fq=f'doc_type:full AND journal:"{lane["journal"]}"',
            fl="id,publication_date",
            rows=12,
            start=start,
            sort="id asc",
            wt="json",
        ),
        650_000,
    )
    catalog = raw.get("response", {})
    docs = []
    for entry in catalog.get("docs", []):
        doi = entry["id"]
        key = "doi:" + doi.lower()
        if worker.prior_origin([key]):
            continue
        link = endpoint(
            "journals.plos.org", f"/{lane['section']}/article/file", id=doi, type="manuscript"
        )
        if not (data := worker.get_plos_xml(link, 3_500_000)):
            continue
        doc = jats_document(
            {
                "source": "plos",
                "language": "en",
                "domain": "science",
                "url": link,
                "rights": "https://api.plos.org/text-and-data-mining.html",
                "group": doi,
                "stratum": lane["journal"],
                "year": entry["publication_date"][:4],
            },
            data,
        )
        if doc["reason"] or not doc["license_url"]:
            continue
        docs.append(
            source_doc(
                "plos",
                "en",
                "science",
                link,
                doc["body"],
                license=doc["license_url"],
                proof=[link],
                revision=doc["revision"],
                attribution=link,
                alias=key,
                author=jats_author(data),
                journal=lane["journal"].lower(),
                region="US",
                era=entry["publication_date"][:4],
            )
        )
    return (
        docs,
        start + 12 if start + 12 < catalog.get("numFound", 0) else None,
        ("page" if catalog else "publisher_catalog_unavailable"),
    )


def cedec_page(worker, lane, cursor):
    start = int(cursor or 0)
    catalog = worker.get(
        "https://descargas.intef.es/cedec/series_de_rea/contenido/html/"
        + lane["section"]
        + ".html",
        550_000,
    )
    if not catalog:
        return [], None, "education_catalog_unavailable"
    links = sorted(set(EDIA_LINK.findall(catalog.decode("utf-8", "replace"))))
    docs = []
    for course in links[start : start + 3]:
        root = f"https://descargas.intef.es/cedec/proyectoedia/{course}/"
        shell = worker.get(root + "index.html", 500_000)
        if not shell:
            continue
        names = set(re.findall(rb'href="([a-zA-Z0-9_]+)\.html"', shell))
        safe = [
            n.decode()
            for n in sorted(names)
            if not (n.startswith(b"_") or n in {b"index", b"archivo", b"creditos", b"gua_didctica"})
        ]
        safe = [x for x in safe if not worker.prior_origin([canonical(root + x + ".html")])]
        if safe:
            docs.extend(edia(worker, {"course": course, "domain": lane["domain"], "lessons": safe}))
    return docs, start + 3 if start + 3 < len(links) else None, "page"


def law_page(worker, lane, cursor):
    if lane["kind"] == "boe":
        start = int(cursor or 0)
        url = endpoint(
            "www.boe.es", "/datosabiertos/api/legislacion-consolidada", limit=15, offset=start
        )
        raw = worker.get(url, 650_000, accept="application/xml")
        if not raw:
            return [], None, "laws_catalog_unavailable"
        source = ET.fromstring(raw)
        entries = source.findall("./data/item")
        ids = {e.findtext("identificador") for e in entries}
        jobs = [
            (value, "ES") for value in sorted(ids - {None}) if re.fullmatch(r"BOE-A-\d+-\d+", value)
        ]
        # The API paginates records rather than distinct legal acts.
        nxt = start + len(entries) if len(entries) >= 15 else None
    else:
        number = int(cursor or 1)
        url = endpoint("www.legislation.gov.uk", f"/ukpga/{lane['year']}/data.feed", page=number)
        raw = worker.get(url, 800_000, accept="application/atom+xml")
        if not raw:
            return [], None, "laws_catalog_unavailable"
        jobs = [
            (x.decode(), "GB")
            for x in sorted(set(re.findall(rb"legislation.gov.uk/(?:id/)?ukpga/(\d{4}/\d+)", raw)))
        ]
        nxt = number + 1 if b'rel="next"' in raw and jobs else None
    docs = []
    for identity, region in jobs:
        if not worker.prior_origin([f"law:{region}:{identity}"]):
            docs.extend(government(worker, {"identity": identity, "region": region}))
    return docs, nxt, "page"


def standard_page(worker, cursor):
    n = int(cursor or 1)
    body = worker.get(endpoint("standardebooks.org", "/ebooks", page=n), 750_000)
    if not body:
        return [], None, "publisher_catalog_unavailable"
    entries = sorted(set(re.findall(rb'href="/ebooks/([a-z0-9-]+/[a-z0-9-]+)"', body)))
    docs = []
    for row in entries:
        work = row.decode()
        if not worker.prior_origin(["origin:https://standardebooks.org/ebooks/" + work]):
            docs.extend(standard(worker, {"work": work, "year": 0, "region": None}))
    return docs, n + 1 if entries else None, "page"


def page(worker, lane, cursor):
    kind = lane["kind"]
    if kind in {"wiki", "wikibooks"}:
        return wiki_extract(worker, lane, cursor, kind == "wiki")
    if kind == "wikisource":
        return literature(worker, lane, cursor)
    if kind == "scielo":
        return scielo_page(worker, lane, cursor)
    if kind == "plos":
        return plos_page(worker, lane, cursor)
    if kind == "cedec":
        return cedec_page(worker, lane, cursor)
    if kind in {"boe", "uk"}:
        return law_page(worker, lane, cursor)
    if kind == "standard":
        return standard_page(worker, cursor)
    raise ValueError("unregistered acquisition adapter")
