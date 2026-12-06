"""P6.3 §7: heuristic orthography classes for every eligible Spanish TRAIN document. Read only.

H  historic Castilian (medieval or Golden Age forms)
G  pre-modern spelling (quando, muger, dexar ...)
A  modern language with pre-1952 accentuation (á, ó, fué ...)
D  ambiguous: some markers, below the thresholds
O  suspected OCR or extraction damage
M  modern
Documents are never altered.
"""
import collections
import gzip
import json
import multiprocessing as mp
import re
import sys
import time
from hashlib import sha256
from pathlib import Path

import union

ROOT = Path(__file__).resolve().parent
HISTORIC = frozenset("""fazer fazen faze fizo fizieron fecho fechos fasta fablar fabló fablando dixo dixe dixeron
ansí assí assi agora mesmo mesma mesmos mesmas della dello dellos dellas desta deste destos destas vn vna
vnos vnas auia auian auiendo avia avian omne omnes otrosí otrosi aquesto aquesta aquestos aquestas ovo hobo
cibdad cauallero caualleros cavallero cavalleros muncho onde priessa assimismo vuessa merçed dende""".split())
PREMODERN = frozenset("""quando quanto quanta quantos quantas qual quales qualquiera quatro quarenta quarto
muger mugeres dexar dexa dexó dexado dexando dexaron egemplo exemplo exemplos estrangero estrangeros
estrangera relox baxo baxa baxos lexos traxo traxe traxeron executar executó execucion exército exercito
ageno agena agenos paxaro páxaro enxugar quexa quexas caxa xefe gefe muger magestad magestuoso
philosophia theatro christiano christiana christianos""".split())
ACCENT_WORDS = frozenset("fué fuí fuése dió vió".split())
# Common words of neighbouring languages that collide with historic Spanish forms.
FOREIGN = frozenset("il che gli più nel sono dei uma não pelo seu the of and und der ok er".split())
COLLIDING = frozenset("della dello dellos dellas onde".split())
LONE_ACCENT = re.compile(r"(?<![^\W_])[áóúé](?![^\W_])")
WORD = re.compile(r"[^\W\d_]+")
BROKEN = re.compile(r"(?<![^\W\d_])[^\W\d_]+\d+[^\W\d_]+(?![^\W\d_])")
SPLIT_WORD = re.compile(r"[a-záéíóúñ]- [a-záéíóúñ]")
SINGLE = frozenset("a y o e u á é ó ú".split())
OLD_E = re.compile(r"(?<![\w.])e (?!h?[iíIÍ])(?=[a-záéóúñ]{2})")
CEDILLA = re.compile(r"ç[aouáóú]")


def measure(text):
    raw = WORD.findall(text)
    n = max(1, len(raw))
    words = [w.casefold() for w in raw]
    count = collections.Counter(words)
    foreign = 1000 * sum(count[w] for w in FOREIGN if w in count) / n
    mixed_language = foreign >= 8
    historic = {w: count[w] for w in HISTORIC - (COLLIDING if mixed_language else set()) if w in count}
    old_e = 0 if mixed_language else len(OLD_E.findall(text))
    cedilla = 0 if mixed_language else len(CEDILLA.findall(text))
    h = sum(historic.values()) + old_e + cedilla
    kinds = len(historic) + (old_e > 0) + (cedilla > 0)
    g = sum(count[w] for w in PREMODERN if w in count)
    # Only lower-case lone accented letters: capitalised ones include Irish surnames.
    a = sum(count[w] for w in ACCENT_WORDS if w in count) + (0 if mixed_language else len(LONE_ACCENT.findall(text)))
    singles = sum(c for w, c in count.items() if len(w) == 1 and w not in SINGLE)
    damage = {"mixed": 1000 * len(BROKEN.findall(text)) / n, "single": singles / n,
              "split": 1000 * len(SPLIT_WORD.findall(text)) / n,
              "replacement": text.count("�")}
    return {"words": n, "foreign": foreign, "h": 1000 * h / n, "kinds": kinds, "g": 1000 * g / n, "g_n": g,
            "a": 1000 * a / n, "a_n": a, **damage}


def classify(m, domain):
    symbolic = domain in ("mathematics", "science", "government", "encyclopedia")
    if (m["split"] >= 5 or m["replacement"] > 3 or m["mixed"] >= 8
            or (m["single"] >= .08 and not symbolic)):
        return "O"
    if m["h"] >= 3 and m["kinds"] >= 3:
        return "H"
    if m["g"] >= 3 and m["g_n"] >= 3:
        return "G"
    if m["a"] >= 2 and m["a_n"] >= 3:
        return "A"
    if (m["h"] >= .5 and m["kinds"] >= 2) or (m["g"] >= .3 and m["g_n"] >= 2) or (m["a"] >= .7 and m["a_n"] >= 2):
        return "D"
    return "M"


ROOTS = {}


def work(batch):
    out = []
    for identity, origin, content_hash, domain in batch:
        data = (ROOTS[origin] / identity).read_bytes()
        if sha256(data).hexdigest() != content_hash:
            raise ValueError("TRAIN blob digest mismatch")
        m = measure(data.decode("utf-8"))
        out.append((identity, classify(m, domain), round(m["h"], 3), round(m["g"], 3), round(m["a"], 3),
                    round(m["split"], 3), round(m["single"], 4)))
    return out


def load_classes():
    with gzip.open(ROOT / "orthography.tsv.gz", "rt", encoding="ascii") as stream:
        return dict(line.split("\t")[:2] for line in stream)


def main():
    started = time.time()
    ROOTS.update(union.blob_roots())
    db = union.open_union()
    rows = list(db.execute("SELECT id,origin,content_hash,domain,source,content,inputs FROM docs WHERE language='es' ORDER BY id"))
    db.close()
    batches = [[tuple(r)[:4] for r in rows[i:i + 300]] for i in range(0, len(rows), 300)]
    results = {}
    with mp.get_context("fork").Pool(14) as pool:
        for part in pool.imap_unordered(work, batches):
            results.update((r[0], r) for r in part)
    with gzip.open(ROOT / "orthography.tsv.gz", "wt", encoding="ascii") as out:
        for identity in sorted(results):
            out.write("\t".join(map(str, results[identity])) + "\n")
    table = collections.defaultdict(lambda: collections.Counter())
    for r in rows:
        cls = results[r["id"]][1]
        for key in ("TOTAL", f"origin:{r['origin']}", f"domain:{r['domain']}", f"source:{r['source']}"):
            table[key][cls + "|tokens"] += r["content"]
            table[key][cls + "|docs"] += 1
    summary = {}
    for key, c in sorted(table.items()):
        total = sum(v for k, v in c.items() if k.endswith("tokens"))
        summary[key] = {"tokens": total, "classes": {
            x: {"docs": c[x + "|docs"], "tokens": c[x + "|tokens"], "share": round(c[x + "|tokens"] / total, 5)}
            for x in "MAGHDO" if c[x + "|docs"]}}
    (ROOT / "orthography.json").write_text(json.dumps(
        {"documents": len(rows), "seconds": round(time.time() - started), "summary": summary}, indent=1) + "\n")
    print(len(rows), "docs", round(time.time() - started), "s")
    for key, value in summary.items():
        if key.startswith(("TOTAL", "origin", "domain")) or value["tokens"] > 2_000_000:
            print(key, value["tokens"], {k: (v["docs"], v["share"]) for k, v in value["classes"].items()})


if __name__ == "__main__":
    main()
