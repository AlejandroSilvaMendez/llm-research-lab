"""Select reproducible strata from the saved G1.1 discovery responses."""

import datetime as dt
import hashlib
import json
import time
import urllib.parse
from html.parser import HTMLParser
from pathlib import Path

from .g11_transfer import ROOT, Ledger, digest, save_json

SEED = "g1.1/20261202"
CAP_WIKI = 950_000
EPOCH = "2023-11-02"


def query(host, **parameters):
    data = {"action": "query", "format": "json", "formatversion": 2, **parameters}
    return f"https://{host}/w/api.php?{urllib.parse.urlencode(data)}"


def ranked(items, key, scope):
    return sorted(
        items,
        key=lambda item: hashlib.sha256(f"{SEED}|{scope}|{key(item)}".encode()).digest(),
    )


def cache(url):
    path = ROOT / "http" / digest(url.encode())
    return path.read_bytes() if path.exists() else None


def payload(url):
    data = cache(url)
    if not data or not data.lstrip().startswith(b"{"):
        return {}
    return json.loads(data)


def wiki_request(host, ids=(), titles=()):
    ids_or_titles = {"pageids": "|".join(map(str, ids))} if ids else {"titles": "|".join(titles)}
    return query(
        host,
        **ids_or_titles,
        prop="info|revisions|extracts|pageprops|langlinks",
        inprop="url",
        rvprop="ids|timestamp|content",
        rvslots="main",
        explaintext=1,
        exlimit="max",
        lllimit=2,
        lllang="en" if host.startswith("es.") else "es",
    )


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []

    def handle_starttag(self, tag, attrs):
        values = dict(attrs)
        if tag == "a" and values.get("href"):
            self.links.append((values["href"], values.get("rel", "")))


def get_wiki_frames(frames):
    seen = set()
    result = []
    for lang in ("es", "en"):
        host = f"{lang}.wikipedia.org"
        # Only fetch external articles whose observed creation date follows the GEN-00 snapshot.
        key = f"new-{lang}-wikipedia"
        candidates = [
            row
            for row in payload(frames[key]).get("query", {}).get("recentchanges", [])
            if not row.get("redirect")
            and row["timestamp"][:10] >= EPOCH
            and row.get("pageid")
            and row.get("old_revid", 0) == 0
        ]
        chosen = ranked(candidates, lambda row: row["pageid"], key)[:24]
        IDs = list(dict.fromkeys(row["pageid"] for row in chosen))
        for page_id in IDs:
            result.append(
                {
                    "url": wiki_request(host, [page_id]),
                    "cap": CAP_WIKI,
                    "kind": "wiki",
                    "source": host,
                    "language": lang,
                    "domain": "encyclopedia",
                    "stratum": "new-post-2023",
                    "frame": frames[key],
                    "rights": frames[f"meta-{lang}-wikipedia"],
                }
            )

        for project in ("wikibooks", "wikiversity"):
            host = f"{lang}.{project}.org"
            prefix = f"{lang}-{project}-"
            for key, url in sorted(frames.items()):
                if not key.startswith(prefix):
                    continue
                candidates = payload(url).get("query", {}).get("search", [])
                selected = []
                for row in ranked(candidates, lambda row: row["pageid"], key):
                    k = (host, row["pageid"])
                    if k not in seen:
                        seen.add(k)
                        selected.append(row["pageid"])
                    if len(selected) == 5:
                        break
                for page_id in selected:
                    result.append(
                        {
                            "url": wiki_request(host, [page_id]),
                            "cap": CAP_WIKI,
                            "kind": "wiki",
                            "source": host,
                            "language": lang,
                            "domain": "education",
                            "stratum": key.removeprefix(prefix),
                            "frame": url,
                            "rights": frames[f"meta-{lang}-{project}"],
                        }
                    )

    # Hold literature for rights-chain and edition review. No full body fetch for uncertain works.
    for lang, titles in (
        (
            "en",
            [
                "Pride and Prejudice",
                "The Time Machine",
                "A Christmas Carol",
                "The Wonderful Wizard of Oz",
            ],
        ),
        (
            "es",
            [
                "Rimas (Bécquer)",
                "La vida es sueño",
                "Peribáñez y el comendador de Ocaña",
                "El alcalde de Zalamea",
            ],
        ),
    ):
        host = f"{lang}.wikisource.org"
        url = query(host, titles="|".join(titles), prop="info|pageprops", inprop="url")
        result.append(
            {
                "url": url,
                "cap": 500_000,
                "kind": "metadata",
                "source": host,
                "language": lang,
                "domain": "prose",
                "stratum": "classics",
                "rights": frames[f"meta-{lang}-wikisource"],
            }
        )
        for page in payload(url).get("query", {}).get("pages", []):
            if page.get("pageid"):
                result.append(
                    {
                        "url": wiki_request(host, [page["pageid"]]),
                        "cap": CAP_WIKI,
                        "kind": "wikisource-rights",
                        "source": host,
                        "language": lang,
                        "domain": "prose",
                        "stratum": "rights-probe",
                        "frame": url,
                        "rights": frames[f"meta-{lang}-wikisource"],
                    }
                )

    return result


def get_intef_frames(frames):
    result = []
    for key, url in sorted(frames.items()):
        if not key.startswith("intef-"):
            continue
        data = cache(url)
        if not data or data.startswith(b"%PDF"):
            continue
        parser = Links()
        parser.feed(data.decode("utf-8", "replace"))
        base = url.rsplit("/", 1)[0] + "/"
        links = {
            urllib.parse.urljoin(base, href)
            for href, _ in parser.links
            if not urllib.parse.urlsplit(href).scheme
        }
        choices = [
            link
            for link in links
            if link.startswith(base)
            and link.endswith(".html")
            and "/" not in link.removeprefix(base)
            and link != url
            and not any(
                word in link.removeprefix(base).lower()
                for word in (
                    "cdita",
                    "crdit",
                    "crdito",
                    "archivo",
                    "descarga",
                    "autora",
                    "autor",
                    "escala",
                    "rubrica",
                    "rbrica",
                    "index",
                    "referencia",
                    "ficha",
                )
            )
        ]
        for link in ranked(choices, str, key)[:4]:
            result.append(
                {
                    "url": link,
                    "cap": 380_000,
                    "kind": "intef",
                    "source": "intef",
                    "language": "es",
                    "domain": "education",
                    "stratum": key.removeprefix("intef-"),
                    "rights": url,
                    "group": base,
                }
            )
    return result


def get_plos_frames(frames):
    result = []
    seen = set()
    for key in ("plos-mathematics", "plos-climate", "plos-education", "plos-ocean"):
        url = frames[key]
        docs = payload(url).get("response", {}).get("docs", [])
        selected = [row for row in ranked(docs, lambda r: r["id"], key) if row["id"] not in seen][
            :5
        ]
        for row in selected:
            doi = row["id"]
            category = doi.split("journal.", maxsplit=1)[-1].split(".", maxsplit=1)[0]
            section = {
                "pone": "plosone",
                "pclm": "climate",
                "pcbi": "ploscompbiol",
                "pbio": "plosbiology",
                "pwat": "water",
                "psus": "sustainabilityworld",
            }
            if category not in section:
                continue
            seen.add(doi)
            base = f"https://journals.plos.org/{section[category]}/article/file?"
            result.append(
                {
                    "url": base
                    + urllib.parse.urlencode(
                        {
                            "id": doi,
                            "type": "manuscript",
                        }
                    ),
                    "cap": 1_400_000,
                    "kind": "jats",
                    "source": "plos",
                    "language": "en",
                    "domain": "science",
                    "stratum": key.removeprefix("plos-"),
                    "rights": frames["plos-policy"],
                    "group": doi,
                    "year": int(row["publication_date"][:4]),
                    "frame": url,
                }
            )
    return result


def get_boe_frames(frames):
    result = []
    for key, url in sorted(frames.items()):
        if key.startswith("boe-html-"):
            group = urllib.parse.parse_qs(urllib.parse.urlsplit(url).query)["id"][0]
            result.append(
                {
                    "url": url,
                    "kind": "boe",
                    "source": "boe",
                    "language": "es",
                    "domain": "government",
                    "stratum": key.removeprefix("boe-html-"),
                    "rights": "https://www.boe.es/informacion/aviso_legal/index.php",
                    "group": group,
                }
            )
    return result


def local_science(frames):
    rows = []
    for key, url in sorted(frames.items()):
        if key.startswith(("mx-", "cl-")):
            rows.append(
                {
                    "url": url,
                    "kind": "scielo-pdf" if url.endswith(".pdf") else "license-control",
                    "source": "scielo-mx" if key.startswith("mx-") else "scielo-cl",
                    "language": "es",
                    "domain": "science",
                    "stratum": key.split("-")[1],
                    "group": url,
                    "year": next(int(part[:4]) for part in key.split("-") if part[:4].isdigit()),
                    "rights": url,
                }
            )
    return rows


def plos_delivery(ledger, record):
    # Authorize only the public publisher's signed XML route for the same DOI.
    state = ledger.load()
    last = next(
        (entry for entry in reversed(state["attempts"]) if entry["url"] == record["url"]), {}
    )
    location = last.get("redirect_location")
    if not location or last.get("http_status") not in (302, 303, 307, 308):
        return None
    loc = urllib.parse.urlsplit(location)
    allowed_host = "corpus-prod.f505aadad1e46610c8f8563037eb3c4b.r2.cloudflarestorage.com"
    if (loc.scheme, loc.netloc) != ("https", allowed_host):
        return None
    if not loc.path.startswith(f"/{record['group']}/") or not loc.path.endswith(".xml"):
        return None
    data = ledger.fetch(location, record["cap"])
    # The signed URL stays in the private transfer ledger. Use its digest as cache pointer.
    if data is not None:
        record["local_payload_key"] = digest(location.encode())
    return data


def get_uk_frames(frames):
    rows = []
    for index, year in enumerate((2008, 2021, 1998, 2000), 1):
        url = frames[f"uk-act-{index}"]
        rows.append(
            {
                "url": url,
                "cap": 2400000,
                "kind": "uk",
                "source": "uk-legislation",
                "language": "en",
                "domain": "government",
                "stratum": str(year),
                "rights": frames[f"uk-act-web-{index}"],
                "group": url,
                "year": year,
            }
        )
    return rows


def main():
    frames = {
        name: url
        for name, url, *_ in json.loads(
            Path("configs/data/g11-pilot-sources.json").read_text(encoding="utf-8")
        )
    }
    candidates = (
        get_wiki_frames(frames)
        + get_intef_frames(frames)
        + get_plos_frames(frames)
        + get_boe_frames(frames)
        + local_science(frames)
        + get_uk_frames(frames)
    )
    selection = {
        "seed": SEED,
        "created": dt.datetime.now(dt.UTC).isoformat(),
        "requests": candidates,
    }

    selected_before = ROOT / "selection.json"
    prior = {}
    if selected_before.exists():
        prior = {
            r["url"]: r for r in json.loads(selected_before.read_text(encoding="utf-8"))["requests"]
        }
    for row in candidates:
        if key := prior.get(row["url"], {}).get("local_payload_key"):
            row["local_payload_key"] = key
    save_json(selected_before, selection)
    ledger = Ledger()

    for row in candidates:
        if "cap" not in row:
            continue
        response = cache(row["url"])
        fetched = response is None and not row.get("local_payload_key")
        if fetched and row["kind"] == "jats":
            if any(a["url"] == row["url"] for a in ledger.load()["attempts"]):
                continue  # Prior bounded delivery attempt is sufficient for the pilot.
        if fetched:
            response = ledger.fetch(row["url"], row["cap"])
            if response is None and row["kind"] == "jats":
                response = plos_delivery(ledger, row)
        state = "cached" if row.get("local_payload_key") and not fetched else len(response or b"")
        print(row["source"], row["stratum"], state, flush=True)
        if row.get("local_payload_key"):
            save_json(ROOT / "selection.json", selection)
        if fetched:
            time.sleep(0.25)


if __name__ == "__main__":
    main()
