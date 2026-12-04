"""Source-specific rights checks for DATASET-0002."""

import json
import re
import urllib.parse
from collections.abc import Iterable
from pathlib import Path

from .g11_extract import (
    BOE_TERMS,
    CC_BY,
    CC_BY_SA,
    OGL,
    boe_documents,
    intef_document,
    jats_document,
    uk_documents,
)
from .g11_measure import sha_file
from .g11_select import query, wiki_request
from .g11_transfer import ROOT as PILOT
from .g11_transfer import digest
from .g11b_math import DEVELOPMENT, TEMPLATES, check, parameters, seed, solve
from .g11b_measure import (
    Blocks,
    edia_rows,
    ns_link,
    pile_rows,
    probes,
    scielo_rows,
    spanish_book_rows,
)
from .g12_catalog import canonical, works_key

ALLOWED_HOSTS = {
    "standardebooks.org",
    "es.wikisource.org",
    "es.wikibooks.org",
    "en.wikibooks.org",
    "www.scielo.org.mx",
    "www.boe.es",
    "www.legislation.gov.uk",
    "descargas.intef.es",
    "api.plos.org",
    "journals.plos.org",
    "corpus-prod.f505aadad1e46610c8f8563037eb3c4b.r2.cloudflarestorage.com",
}
WIKI_RIGHTS = "https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use#7._Licensing_of_Content"


def source_doc(
    source,
    lang,
    domain,
    url,
    body,
    *,
    license,
    proof,
    revision,
    attribution,
    alias,
    author=None,
    region=None,
    era=None,
    journal=None,
):
    aliases = alias if isinstance(alias, list) else [alias]
    if key := canonical(url):
        aliases = [*aliases, key]
    return {
        "source": source,
        "language": lang,
        "domain": domain,
        "url": url,
        "text": body,
        "license": license,
        "proof": proof,
        "revision": revision,
        "attribution": attribution,
        "aliases": aliases,
        "author": author,
        "region": region,
        "era": era,
        "journal": journal,
    }


def wiki_endpoint(host, args):
    return query(host, **args)


def chunks(text, cutoff=55_000):
    current = []
    size = 0
    for paragraph in text.splitlines():
        if len(paragraph) > cutoff:
            parts = re.findall(r"\S.{0,54999}(?=\s|$)", paragraph)
        else:
            parts = [paragraph]
        for part in parts:
            if size + len(part) > cutoff and current:
                yield "\n".join(current)
                current, size = [], 0
            current.append(part)
            size += len(part) + 1
    if current and (end := "\n".join(current).strip()):
        yield end


def pilot_sources(worker):
    urls = probes()
    # Curated G1.1b records plus the previously verified JATS, teaching projects and legislation.
    streams = (spanish_book_rows(urls), pile_rows(urls), scielo_rows(urls), edia_rows(urls))
    for stream in streams:
        for row in stream:
            if row["reason"] or not row["right"]:
                continue
            src = row["source"]
            origin = row["origin"]
            if not origin:
                continue
            text = row["text"]
            evidence = (
                [x for x in row["evidence"] if x]
                if isinstance(row["evidence"], list)
                else [row["evidence"]]
            )
            region, journal = None, None
            if src == "scielo-mx/html":
                region = "MX"
                journal = "ciemar" if "0185-3880" in row["url"] else "recit"
            if src == "es.wikisource/ediciones":
                region = "ES"
            if src == "intef-cedec":
                region = "ES"
            aliases = ["origin:" + str(origin)]
            if str(origin).startswith("10."):
                base_doi = re.match(r"10\.\d{4,9}/[a-z0-9._:/()\-]+", origin, re.I)
                if base_doi:
                    aliases.append("doi:" + base_doi[0].lower().rstrip("."))
            if "standard-ebooks" == src:
                author_slug, title = origin.rstrip("/").split("/")[-2:]
                aliases.append(works_key(author_slug, title))
            elif src == "es.wikisource/ediciones":
                author_slug = {
                    "trafalgar": "benito perez galdos",
                    "pepita": "juan valera",
                    "regenta": "leopoldo alas",
                }.get(
                    next(
                        (
                            k
                            for k in ("trafalgar", "pepita", "regenta")
                            if k in str(origin).casefold()
                        ),
                        "",
                    ),
                    "wikisource-edition",
                )
            else:
                author_slug = journal or src
            for section in chunks(text):
                yield source_doc(
                    "scielo-mx" if src == "scielo-mx/html" else src,
                    row["language"],
                    row["domain"],
                    row["url"],
                    section,
                    license=row["right"],
                    proof=[x for x in evidence if x],
                    revision=digest(text.encode()),
                    attribution=str(origin),
                    alias=aliases,
                    author=author_slug,
                    region=region,
                    era=str(row["year"]) if row["year"] else None,
                    journal=journal,
                )


def pilot_jats(worker):
    selection = json.loads((PILOT / "selection.json").read_text())
    for row in selection["requests"]:
        if row["kind"] != "jats" or not row.get("local_payload_key"):
            continue
        binary = row["local_payload_key"]
        if not re.fullmatch(r"[a-f0-9]{64}", binary):
            continue
        cache = PILOT / "http" / binary
        doc = jats_document(row, cache.read_bytes())
        if doc["reason"] or not doc["license_url"]:
            continue
        for part in chunks(doc["body"]):
            yield source_doc(
                "plos",
                "en",
                "science",
                row["url"],
                part,
                license=doc["license_url"],
                proof=[row["url"], row["rights"]],
                revision=doc["revision"],
                attribution=row["url"],
                alias="doi:" + row["group"],
                region="US",
                journal="plos-one",
                era=str(row["year"]),
            )


def procedural(worker):
    import random

    for lang in ("es", "en"):
        for family, variants in TEMPLATES.items():
            for i, template in enumerate(variants[lang]):
                values = parameters(family, random.Random(seed(DEVELOPMENT, lang, family, i)))
                answer = solve(family, values)
                if not check(family, values, answer):
                    raise ValueError("procedural oracle mismatch")
                label = "Respuesta" if lang == "es" else "Answer"
                prompt = template.format(**values) + f"\n{label}: {answer}"
                revision = sha_file(Path(__file__).with_name("g11b_math.py"))
                yield source_doc(
                    "procedural",
                    lang,
                    "mathematics",
                    "",
                    prompt,
                    license="project-original",
                    proof=["repository:scripts/data/g11b_math.py"],
                    revision=revision,
                    attribution="Deterministic original project templates, development namespace",
                    alias=f"procedural:{family}",
                    author="project",
                    region="project",
                )


def standard(worker, job):
    base = "https://standardebooks.org/ebooks/" + job["work"]
    credits = worker.get(base, 400_000)
    body = worker.get(base + "/text/single-page", 2_900_000)
    if not credits or not body:
        return
    notice = credits.decode("utf-8", "replace")
    if (
        "public domain" not in notice.lower()
        or "creativecommons.org/publicdomain/zero/1.0" not in notice
    ):
        worker.reject("standard-ebooks", "work_edition_rights_unverified")
        return
    parser = Blocks("se")
    parser.feed(body.decode("utf-8", "replace"))
    author, title = job["work"].split("/")
    for part in chunks("".join(parser.text)):
        yield source_doc(
            "standard-ebooks",
            "en",
            "prose",
            base + "/text/single-page",
            part,
            license="primary-text-public-domain+edition-CC0",
            proof=[base],
            revision=digest(body),
            attribution=f"{author}, Standard Ebooks edition and source notes",
            alias=["origin:" + base, works_key(author, title)],
            author=author,
            region=job["region"],
            era=str(job["year"] // 10 * 10),
        )


def wikisource(worker, job):
    host = "es.wikisource.org"
    base = "https://" + host + "/wiki/"
    work = job["work"]
    work_url = base + urllib.parse.quote(work.replace(" ", "_"), safe=":/")
    author_url = base + urllib.parse.quote("Autor:" + job["author"].replace(" ", "_"), safe=":/")
    edition = worker.get(work_url, 850_000)
    author = worker.get(author_url, 700_000)
    if not edition or not author:
        return
    confirmed = (
        str(job["year"]) in edition.decode("utf-8", "replace")
        and str(job["death"]) in author.decode("utf-8", "replace")
        and job["death"] <= 1926
        and job["year"] <= 1926
    )
    if not confirmed:
        worker.reject("wikisource-es", "work_edition_or_author_unverified")
        return
    url = wiki_endpoint(
        host,
        {
            "titles": job["chapter"],
            "prop": "info|revisions|extracts|pageprops",
            "rvprop": "ids|timestamp|content",
            "rvslots": "main",
            "explaintext": 1,
            "inprop": "url",
            "redirects": 1,
        },
    )
    response = worker.get_json(url, 850_000)
    for page in response.get("query", {}).get("pages", []):
        rev = next(iter(page.get("revisions", [])), {})
        if not rev or not page.get("extract"):
            continue
        identity = page.get("pageprops", {}).get("wikibase_item")
        aliases = ["origin:" + work_url, works_key(job["author"], work)]
        if identity:
            aliases.append("wikidata:" + identity)
        for part in chunks(page["extract"]):
            yield source_doc(
                "es.wikisource/ediciones",
                "es",
                "prose",
                f"https://{host}/w/index.php?oldid={rev['revid']}",
                part,
                license=CC_BY_SA,
                proof=[work_url, author_url, WIKI_RIGHTS],
                revision=str(rev["revid"]),
                attribution=f"{job['author']}; Wikisource history",
                alias=aliases,
                author=job["author"],
                region=job["region"],
                era=str(job["year"] // 10 * 10),
            )


def wikibooks(worker, job):
    lang = job["language"]
    host = f"{lang}.wikibooks.org"
    terms = wiki_endpoint(host, {"meta": "siteinfo", "siprop": "rightsinfo"})
    actual = worker.get_json(terms, 140_000).get("query", {}).get("rightsinfo", {}).get("url")
    if not actual or ns_link(actual) != CC_BY_SA:
        worker.reject(host, "wikimedia_rights_missing")
        return
    frame = wiki_endpoint(
        host,
        {
            "list": "search",
            "srsearch": job["topic"],
            "srnamespace": 0,
            "srlimit": job["count"],
            "srprop": "size|wordcount|timestamp",
        },
    )
    for entry in worker.get_json(frame, 560_000).get("query", {}).get("search", []):
        worker.check_stop()
        uri = wiki_request(host, [entry["pageid"]])
        for page in worker.get_json(uri, 950_000).get("query", {}).get("pages", []):
            rev = next(iter(page.get("revisions", [])), {})
            if not rev or not page.get("extract") or page.get("redirect"):
                continue
            group = re.split(r"[/#]", page["title"], maxsplit=1)[0].casefold()
            item = page.get("pageprops", {}).get("wikibase_item")
            keys = [f"wikibook:{host}:{group}"]
            if item:
                keys.append("wikidata:" + item)
            for part in chunks(page["extract"]):
                yield source_doc(
                    host,
                    lang,
                    job["domain"],
                    f"https://{host}/w/index.php?oldid={rev['revid']}",
                    part,
                    license=CC_BY_SA,
                    proof=[terms, WIKI_RIGHTS],
                    revision=str(rev["revid"]),
                    attribution=page.get("fullurl") or page["title"],
                    alias=keys,
                    author="wikibooks contributors by history",
                    region="multiregional",
                    era=rev["timestamp"][:4],
                )


def scielo(worker, job):
    host = "https://www.scielo.org.mx/scielo.php?"
    args = {"script": "sci_issuetoc", "pid": job["issue"], "lng": "es", "nrm": "iso"}
    toc = worker.get(host + urllib.parse.urlencode(args), 650_000)
    if not toc:
        return
    records = sorted(set(re.findall(rb"pid=(S\d{4}-\d{4}\d+)", toc)))
    for pid in records[: job["count"]]:
        worker.check_stop()
        args["pid"] = pid.decode()
        args["script"] = "sci_arttext_plus"
        url = host + urllib.parse.urlencode({**args, "tlng": "es"})
        raw = worker.get(url, 850_000)
        if not raw:
            continue
        text = raw.decode("utf-8", "replace")
        parser = Blocks("science")
        parser.feed(text)
        if {ns_link(link) for link in parser.rel_licenses} != {CC_BY}:
            worker.reject("scielo-mx", "not_document_cc_by")
            continue
        from g11b_measure import START_HEADER, STOP_HEADER

        body = "\n" + "".join(parser.text)
        intro = START_HEADER.search(body)
        stop = STOP_HEADER.search(body, intro.end()) if intro else None
        if not intro or not stop:
            worker.reject("scielo-mx", "unverified_structural_body")
            continue
        doi = re.search(r"\b10\.\d{4,9}/[a-z0-9._:/()\-]+", text[:30_000], re.I)
        keys = ["scielo-pid:" + args["pid"]]
        if doi:
            keys.append("doi:" + doi[0].lower().rstrip("."))
        for part in chunks(body[intro.end() : stop.start()]):
            yield source_doc(
                "scielo-mx",
                "es",
                "science",
                url,
                part,
                license=CC_BY,
                proof=[url],
                revision=digest(raw),
                attribution=f"SciELO article metadata and authors, {url}",
                alias=keys,
                author=keys[-1],
                region="MX",
                journal=job["journal"],
                era=job["issue"][9:13],
            )


def edia(worker, job):
    base = "https://descargas.intef.es/cedec/proyectoedia/" + job["course"] + "/"
    credits_url = base + job.get("credits", "_crditos_y_descarga_.html")
    credits = worker.get(credits_url, 450_000)
    if not credits:
        return
    for lesson in job["lessons"]:
        url = base + lesson + ".html"
        raw = worker.get(url, 500_000)
        if not raw:
            continue
        doc = intef_document(
            {
                "source": "intef-cedec",
                "language": "es",
                "domain": job["domain"],
                "url": url,
                "rights": credits_url,
                "stratum": job["course"],
                "group": base.rstrip("/"),
            },
            raw,
            credits_data=credits,
        )
        if doc["reason"]:
            worker.reject("intef-cedec", doc["reason"])
            continue
        for part in chunks(doc["body"]):
            yield source_doc(
                "intef-cedec",
                "es",
                job["domain"],
                url,
                part,
                license=doc["license_url"],
                proof=[credits_url, url],
                revision=digest(raw),
                attribution=credits_url,
                alias="origin:" + base.rstrip("/"),
                author=base,
                region="ES",
            )


def government(worker, job):
    region = job["region"]
    if region == "ES":
        url = f"https://www.boe.es/buscar/act.php?id={job['identity']}"
        proof = BOE_TERMS
        language, source = "es", "boe"
        request = {
            "source": source,
            "language": language,
            "domain": "government",
            "url": url,
            "rights": proof,
            "stratum": job["identity"],
            "group": job["identity"],
        }
        extract = boe_documents
    else:
        url = f"https://www.legislation.gov.uk/ukpga/{job['identity']}/enacted/data.xml"
        proof = url.replace("data.xml", "data.htm")
        language, source = "en", "uk-legislation"
        request = {
            "source": source,
            "language": language,
            "domain": "government",
            "url": url,
            "rights": proof,
            "stratum": job["identity"],
            "group": url,
        }
        extract = uk_documents
        # The established UK parser checks the original rendered edition's OGL notice.
        rendered = worker.get(proof, 3_800_000)
        if not rendered or "open-government-licence/version/3" not in rendered.decode(
            "utf-8", "replace"
        ):
            worker.reject(source, "law_page_has_no_ogl")
            return
        request["rights_html"] = rendered
    raw = worker.get(url, 4_000_000)
    if raw is None:
        return
    for doc in extract(request, raw):
        if doc["reason"]:
            worker.reject(source, doc["reason"])
            continue
        yield source_doc(
            source,
            language,
            "government",
            doc["url"],
            doc["body"],
            license=BOE_TERMS if region == "ES" else OGL,
            proof=[proof, url],
            revision=doc["revision"],
            attribution=doc["rights_anchor"],
            alias=f"law:{region}:{job['identity']}",
            region=region,
            author=job["identity"],
            era=job["identity"][:4] if region != "ES" else job["identity"].split("-")[2],
        )


def adapter(worker, job) -> Iterable[dict]:
    table = {
        "pilot": lambda client, req: pilot_sources(client),
        "pilot_jats": lambda client, req: pilot_jats(client),
        "procedural": lambda client, req: procedural(client),
        "standard": standard,
        "wikisource": wikisource,
        "wikibooks": wikibooks,
        "scielo": scielo,
        "government": government,
        "edia": edia,
    }
    return table[job["adapter"]](worker, job)
