"""P6.2 Project Gutenberg (Spanish) route: rights metadata, metered download, extraction.

Transfers go through the ledger Codex started (acquire_net.Transfer, unmodified) so that its
requests stay charged against the phase. Only the user agent is replaced: no personal identifier.
"""
import csv
import json
import re
import sys
import time

import acquire_net

acquire_net.USER_AGENT = "LLMResearchLab-corpus/1.0 (non-commercial research; metered robot)"
ROOT = acquire_net.ROOT
CATALOG = ROOT / "responses/8c06ec1c46751dc184b640b8a8ed5842c873ae3b621d575f8e76837f12f33eb6"
MIRROR = "https://gutenberg.pglaf.org/cache/epub/{0}/pg{0}.txt"
LAST_DEATH = 1955
CORPUS_HOURS = 4 * 3600
OWN_LANGUAGE_CLASSES = ("PQ", "F", "E", "DP", "D", "B", "G", "H", "J", "K", "L", "M", "N",
                        "Q", "R", "S", "T", "U", "V", "C", "A", "Z")
FOREIGN_LITERATURE = ("PA", "PB", "PC", "PD", "PE", "PF", "PG", "PH", "PJ", "PK", "PL", "PM",
                      "PN", "PR", "PS", "PT", "PZ")
TRANSLATION = re.compile(
    r"(?i)\btraducci[oó]n (?:castellana|española|directa|libre|en verso|en prosa|hecha|del? [^\W\d]+ por)|"
    r"\btraducid[oa]s? (?:del\b|de la\b|por\b|directamente|al (?:castellano|español))|"
    r"\bversi[oó]n (?:castellana|española)|\bvertid[oa]s? al (?:castellano|español)|"
    r"\bpuest[oa]s? en (?:castellano|español)|\btranslated (?:by|from)\b")


def contributors(field):
    out = []
    for part in filter(None, (x.strip() for x in field.split(";"))):
        role = re.findall(r"\[([^\]]+)\]", part)
        name = re.sub(r"\s*\[[^\]]+\]", "", part)
        dates = re.search(r",\s*(\d{3,4})?\??\s*(?:BCE)?\s*-\s*(\d{3,4})?\??\s*(BCE)?\s*$", name)
        birth = death = None
        if dates:
            birth = int(dates[1]) if dates[1] else None
            death = int(dates[2]) if dates[2] else None
            if death and dates[3]:
                death = -death
            name = name[:dates.start()]
        out.append({"name": name.strip(), "role": role[0] if role else "Author",
                    "birth": birth, "death": death})
    return out


def catalog_rights(row):
    """Metadata gate. Returns (contributors, problems)."""
    people = contributors(row["Authors"])
    problems = []
    if not people:
        problems.append("sin_autor_identificado")
    for p in people:
        if p["death"] is None:
            problems.append("fallecimiento_desconocido:" + p["role"])
        elif p["death"] > LAST_DEATH:
            problems.append("fallecimiento_posterior_a_1955:" + p["role"])
    classes = [c.strip() for c in row["LoCC"].split(";") if c.strip()]
    translated = any(p["role"] == "Translator" for p in people)
    if not translated and any(c.startswith(FOREIGN_LITERATURE) for c in classes):
        problems.append("literatura_de_otra_lengua_sin_traductor")
    if not classes:
        problems.append("sin_clasificacion")
    return people, list(dict.fromkeys(problems))


def spanish_rows():
    with CATALOG.open(encoding="utf-8", newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r["Type"] == "Text" and r["Language"] == "es"]
    return sorted(rows, key=lambda r: int(r["Text#"]))


def split_book(raw):
    text = raw.decode("utf-8-sig", "replace").replace("\r\n", "\n")
    start = re.search(r"\*\*\* ?START OF TH(?:E|IS) PROJECT GUTENBERG EBOOK.*?\*\*\*", text, re.S)
    end = re.search(r"\*\*\* ?END OF TH(?:E|IS) PROJECT GUTENBERG EBOOK", text)
    if not start or not end or end.start() <= start.end():
        return None
    return text[:start.start()], text[start.end():end.start()]


def header_rights(header, body, people):
    """Per-file evidence: the US public-domain statement, language and translator consistency."""
    problems = []
    flat = " ".join(header.split())
    if "for the use of anyone anywhere in the United States" not in flat:
        problems.append("sin_declaracion_de_dominio_publico_eeuu")
    if re.search(r"(?i)copyrighted project gutenberg|this (?:e-?book|work) is (?:protected by )?copyright",
                 flat + " " + " ".join(body[:20000].split())):
        problems.append("obra_con_derechos_reservados")
    language = re.search(r"(?m)^Language: *(.+)$", header)
    if not language or language[1].strip() != "Spanish":
        problems.append("idioma_de_cabecera")
    listed = {p["role"] for p in people}
    if "Translator" not in listed:
        if re.search(r"(?m)^Translator:", header) or TRANSLATION.search(" ".join(body[:6000].split())):
            problems.append("indicio_de_traduccion_sin_traductor_registrado")
    modern = re.search(r"(?:©|\(c\) ?|copyright,? (?:by )?[^\n]{0,60}?)\b(19[3-9]\d|20\d\d)\b",
                       body[:20000], re.I)
    if modern:
        problems.append("aviso_de_derechos_posterior_a_1930")
    return problems


NOTE = re.compile(r"(?i)^[\[\s_*=]*(?:notas? (?:del?|sobre la) (?:transcrip|transcriptor)|"
                  r"nota de(?:l)? transcrip|transcriber'?s? notes?)")


def extract(body):
    """Unwrap hard-wrapped lines; drop production credits, transcriber notes and image marks."""
    body = re.sub(r"\[(?:Ilustraci[oó]n|Illustration)[^\]]{0,400}\]", " ", body)
    paragraphs = []
    skipping = 0
    for block in re.split(r"\n[ \t]*\n", body):
        flat = " ".join(block.split())
        if not flat:
            continue
        if NOTE.match(flat):
            # A heading is followed by the note itself; both are production material.
            skipping = 4 if len(flat) < 80 else 1
        if skipping:
            skipping -= 1
            continue
        if re.match(r"(?i)^(?:e-?text prepared by|produced by|this e-?book was produced|"
                    r"created by|updated editions)", flat) or "gutenberg" in flat.casefold() \
                or "distributed proofread" in flat.casefold() or "pgdp.net" in flat.casefold():
            continue
        if sum(c.isalpha() for c in flat) < 0.45 * len(flat):
            continue
        flat = re.sub(r"(?<![^\W_])_|_(?![^\W_])", "", flat)
        flat = re.sub(r"\[\d{1,4}\]", "", flat)
        paragraphs.append(flat)
    return "\n".join(paragraphs)


def deadline_left(net):
    return net.deadline - time.time()


def fetch(ids, label):
    net = acquire_net.Transfer()
    done = {}
    failures = 0
    for n, identity in enumerate(ids, 1):
        try:
            path, record = net.fetch(MIRROR.format(identity), source="Project Gutenberg",
                                     kind="body", maximum=4 * acquire_net.MI)
            done[identity] = {"digest": record["digest"], "bytes": record["actual"]}
            failures = 0
        except (acquire_net.RouteUnavailable, ValueError, OSError) as error:
            done[identity] = {"error": str(error)}
            failures += 1
            if failures >= 6:
                print("ruta detenida: seis fallos seguidos", flush=True)
                break
        except acquire_net.LimitReached as error:
            print("limite", error, flush=True)
            break
        if n % 50 == 0:
            print(n, sum(v.get("bytes", 0) for v in done.values()), flush=True)
    net.close()
    (ROOT / f"fetch-{label}.json").write_text(json.dumps(done, indent=1) + "\n")
    return done


if __name__ == "__main__":
    rows = spanish_rows()
    admitted = [r for r in rows if not catalog_rights(r)[1]]
    if sys.argv[1] == "pilot":
        sample = admitted[::max(1, len(admitted) // 12)][:12]
        ids = [r["Text#"] for r in sample]
    else:
        pilot = set(json.loads((ROOT / "fetch-pilot.json").read_text()))
        ids = [r["Text#"] for r in admitted if r["Text#"] not in pilot]
    reasons = {}
    for r in rows:
        for p in catalog_rights(r)[1]:
            reasons[p] = reasons.get(p, 0) + 1
    print("catalogo es", len(rows), "pasan metadatos", len(admitted), reasons, flush=True)
    result = fetch(ids, sys.argv[1])
    ok = [v for v in result.values() if "bytes" in v]
    print("descargados", len(ok), "fallos", len(result) - len(ok), "bytes", sum(v["bytes"] for v in ok))
    for identity, v in result.items():
        if "bytes" not in v:
            print(identity, v["error"])
            continue
        split = split_book((ROOT / "responses" / v["digest"]).read_bytes())
        row = next(r for r in rows if r["Text#"] == identity)
        if sys.argv[1] == "pilot":
            if split is None:
                print(identity, "sin marcadores")
                continue
            text = extract(split[1])
            print(identity, row["Title"][:40], "|", row["LoCC"], v["bytes"], len(text),
                  header_rights(*split, catalog_rights(row)[0]))
