"""Read-only P6 adapter for eligible TRAIN across DATASET-0003 and R1."""
from collections import Counter, defaultdict
from contextlib import closing
from hashlib import file_digest, sha256
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import json
import re
import sqlite3
import unicodedata

import r1
from llm_lab.data.v2.g12_catalog import canonical, jaccard, unpack

ROOT = Path(__file__).resolve().parent
CONTROL = ROOT.parent
LAB = Path.home() / "src/llm-research-lab"
R1 = CONTROL / "p4b/DATASET-0003-R1"
P5 = CONTROL / "p5"
P5B = CONTROL / "p5b"
DS2 = LAB / "datasets/data-engine-v2/DATASET-0002-work/recovery/catalog.sqlite"
PINS = {
    R1 / "manifest.json": "367f5d8040cdf4ad1569ab922d8738e1d9e1a37fce00593b2b80fb528a396a60",
    CONTROL / "work/catalog.sqlite": "c42a4ac2e267e9a223b0e0fd674240027118fc73a75d6e67ec2cb9054507f51b",
    DS2: "dd1d995fa19f0494540dd1ab6faccd92413da44d7c993ef5560bb2ad39a42352",
    P5 / "manifest.json": "bcf8560a8cd10e600cdfcd814dbe47d098822aaafba79a1fb5cd3d59ffa81ce3",
    P5B / "delivery-manifest.json": "c22a92635edd4a63b414d6bb9e3ed54357e8c49c6f0ad88fc10ee04fd0fc7ad0",
}
LENGTHS = (0, 128, 512, 1024, 4096, 16384)
IDENTITY = re.compile("[a-f0-9]{64}")


def module(name, path):
    spec = spec_from_file_location(name, path)
    loaded = module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


plan = module("control_plan", CONTROL / "tools/plan.py")
wp0 = plan.load_optimizer()


def digest(path):
    with path.open("rb") as inp:
        return file_digest(inp, "sha256").hexdigest()


def load(path):
    return json.loads(path.read_text("utf-8"))


def require_digest(path, expected):
    if not path.is_file() or digest(path) != expected:
        raise ValueError(f"hash mismatch: {path.name}")
    return expected


def protected_inputs():
    # Validate anchored manifests without reading any protected bodies or their answer keys.
    for path in (R1 / "manifest.json", P5 / "manifest.json", P5B / "delivery-manifest.json"):
        require_digest(path, PINS[path])
    original = load(P5 / "manifest.json")
    p5_path = P5 / "exclusions.json"
    specs = [(p5_path, original["files"]["exclusions.json"]["sha256"], "P5")]
    successor = load(P5B / "delivery-manifest.json")
    if successor["sealed_final_test_identity"] is not None or successor["certified"]:
        raise ValueError("expected the certified NO-GO delivery")
    for name, entry in sorted(successor["registries"].items()):
        path = P5B / entry["path"]
        if not path.resolve().is_relative_to(P5B) or path.name not in (
                "exclusion-registry.json", "exclusion-factual.json",
                "exclusion-math.json", "exclusion-generation.json"):
            raise ValueError("expected exclusion metadata only")
        specs.append((path, entry["sha256"], "P5b/" + name))
    return specs


class Protection:
    def __init__(self):
        self.exact = defaultdict(set)
        self.signatures = {}
        self.origins = Counter()

    def add(self, key, value, scope):
        if value:
            if key == "alias" and not specific_alias(value):
                return
            self.exact[key].add(value)
            self.origins[scope, key] += 1

    def registry(self, path, expected, scope):
        require_digest(path, expected)
        data = load(path)
        if data["schema"] != "p5-exclusions-v1":
            raise ValueError("unknown exclusion metadata")
        for row in data["entries"]:
            for field in ("id", "group", "fingerprint", "sha256"):
                self.add(field, row.get(field), scope)
            for field in ("source_text_sha256", "body_sha256"):
                self.add("sha256", row.get(field), scope)
            for alias in row.get("aliases", []):
                self.add("alias", alias.casefold(), scope)
                self.add("alias", canonical(alias).casefold(), scope)
            if row.get("source"):
                self.add("alias", canonical(row["source"]).casefold(), scope)
            if row.get("bands") and row.get("shingles"):
                fingerprint = row["fingerprint"]
                if fingerprint not in self.signatures:
                    self.signatures[fingerprint] = (tuple(row["bands"]), set(row["shingles"]))

    def add_held(self, rows, scope):
        for i, group, content, fp, info in rows:
            for key, value in (("id", i), ("group", group), ("sha256", content), ("fingerprint", fp)):
                self.add(key, value, scope)
            item = json.loads(info) if info else {}
            for alias in alias_keys(item):
                self.add("alias", alias, scope)

    def metadata_matches(self, row, info):
        match = []
        for key, column in (("id", "id"), ("group", "group_id"),
                            ("sha256", "content_hash"), ("fingerprint", "fingerprint")):
            if row[column] and row[column] in self.exact[key]:
                match.append(key)
        if self.exact["alias"].intersection(alias_keys(info)):
            match.append("alias")
        return match

    def bands_matches(self, combined):
        band_references = defaultdict(list)
        for keys, shingles in self.signatures.values():
            for key in keys:
                band_references[key].append(shingles)
        if not band_references:
            return {}, 0
        combined.execute("CREATE TEMP TABLE p6_reference_band (key TEXT PRIMARY KEY) WITHOUT ROWID")
        combined.executemany("INSERT INTO p6_reference_band VALUES (?)", ((key,) for key in band_references))
        # The reference set drives the band-index lookup, then restrict to the TRAIN allowlist.
        found, comparisons = defaultdict(set), 0
        for schema in ("main", "add1"):
            selection = (" AND EXISTS (SELECT 1 FROM base_eligible e WHERE e.id=d.id)"
                         if schema == "main" else "")
            scan = f"""SELECT b.band,d.id,d.shingles
                FROM p6_reference_band k CROSS JOIN {schema}.bands b
                JOIN {schema}.documents d ON d.id=b.document_id
                WHERE b.band=k.key AND d.split='train'{selection}"""
            memo = {}
            for band, identity, packed in combined.execute(scan):
                if identity not in memo:
                    if len(memo) >= 500:
                        memo.clear()
                    memo[identity] = unpack(packed)
                values = memo[identity]
                if not values:
                    continue
                for other in band_references[band]:
                    comparisons += 1
                    shared = len(other & values)
                    if jaccard(other, values) >= .8:
                        found[identity].add("jaccard")
                    if shared / min(len(other), len(values)) >= .10:
                        found[identity].add("containment")
        return dict(found), comparisons


def specific_alias(value):
    # A shared API route is not a work identity after its identifying query is removed.
    return not re.search(r"/(?:w/index\.php|buscar/act\.php|scielo\.php|article/file|rows)$",
                         value.casefold().rstrip("/"))


def alias_keys(info):
    raw = {alias.casefold() for alias in (info.get("aliases") or ()) if isinstance(alias, str)}
    for key in ("url", "origin_url"):
        if isinstance(info.get(key), str):
            raw.add(canonical(info[key]).casefold())
    return {value for value in raw if value and specific_alias(value)}


def author_key(value, source):
    # Other providers put series, docket IDs or pseudonymous fingerprints in author.
    if source not in {"standard-ebooks", "es.wikisource/ediciones"}:
        return ""
    if not value or value.casefold() in {
        "wikibooks contributors by history", "wikipedia contributors", "wikimedia contributors",
        "wikibooks", "unknown", "anonymous", "anon"}:
        return ""
    text = unicodedata.normalize("NFKD", value.casefold())
    return " ".join(re.findall(r"[^\W_]+", "".join(ch for ch in text if not unicodedata.combining(ch))))


def historic_holds(db, protection):
    columns = "id,group_id,content_hash,fingerprint,info"
    protection.add_held(db.execute(f"SELECT {columns} FROM main.documents WHERE split IS NOT 'train'"),
                        "historical DS3 catalog")
    for name in ("validation", "test_reserved"):
        path = CONTROL / "records" / (name + "-ids.tsv")
        for line in path.read_text("utf-8").splitlines():
            identity, group, content, _ = line.split("\t")
            row = db.execute(f"SELECT {columns} FROM main.documents WHERE id=?", (identity,)).fetchone()
            if row is None or tuple(row[:3]) != (identity, group, content):
                raise ValueError("certified holdout identity mismatch")
            protection.add_held([row], "certified DS3 " + name)
    require_digest(DS2, PINS[DS2])
    with closing(r1.readonly(DS2)) as hist:
        protection.add_held(hist.execute(f"SELECT {columns} FROM documents WHERE split IS NOT 'train'"),
                            "historical DS2 catalog")


def checked_blob(meta, root):
    identity = meta["id"]
    if not IDENTITY.fullmatch(identity):
        raise ValueError("invalid blob identity")
    path = root / identity
    info = path.lstat()
    if path.is_symlink() or not path.is_file() or info.st_size != meta["bytes"]:
        raise ValueError(f"TRAIN blob size/path differs: {identity}")
    return path


class Reader:
    """Lookups require membership in the P6 eligible index before touching bytes."""
    def __init__(self, index, roots):
        self.index = index
        self.roots = roots

    def bytes_for(self, identity):
        row = self.index.execute("SELECT id,origin,bytes,content_hash FROM docs WHERE id=?", (identity,)).fetchone()
        if row is None:
            raise ValueError("document does not belong to the P6 TRAIN allowlist")
        path = checked_blob(row, self.roots[row["origin"]])
        data = path.read_bytes()
        if sha256(data).hexdigest() != row["content_hash"]:
            raise ValueError("TRAIN blob digest mismatch")
        return data


SCHEMA = """
CREATE TABLE docs(
    id TEXT PRIMARY KEY, fingerprint TEXT NOT NULL, content_hash TEXT NOT NULL,
    origin TEXT NOT NULL, language TEXT NOT NULL, domain TEXT NOT NULL, source TEXT NOT NULL,
    family TEXT NOT NULL, group_id TEXT NOT NULL, author TEXT NOT NULL, author_key TEXT NOT NULL,
    license TEXT NOT NULL, content INTEGER NOT NULL, inputs INTEGER NOT NULL, targets INTEGER NOT NULL,
    bytes INTEGER NOT NULL, length_bin INTEGER NOT NULL) WITHOUT ROWID;
"""


def inventory(index, protection_log):
    totals = list(index.execute("SELECT COUNT(*),SUM(content),SUM(inputs),SUM(targets),SUM(bytes) FROM docs"))[0]
    items = {
        "totals": dict(zip(("docs","content","inputs","targets","bytes"), totals)),
        "dimensions": {},
        "protection": protection_log,
        "authorizations": "Original certificate and the R1 additions rights assessment; historical labels retained.",
    }
    for name, fields in {
        "language": "language", "domain": "language,domain", "family": "language,family",
        "source": "language,domain,source,family", "rights": "origin,language,source,license",
        "length": "language,domain,length_bin", "origin": "origin,language", "cell": "language,domain,family",
    }.items():
        items["dimensions"][name] = [list(row) for row in index.execute(
            f"SELECT {fields},COUNT(*),SUM(content),SUM(inputs),SUM(targets) FROM docs GROUP BY {fields} ORDER BY {fields}")]
    items["identity"] = {
        "distinct_groups": index.execute("SELECT COUNT(DISTINCT group_id) FROM docs").fetchone()[0],
        "distinct_named_authors": index.execute("SELECT COUNT(DISTINCT author_key) FROM docs WHERE author_key<>''").fetchone()[0],
        "unnamed_docs": index.execute("SELECT COUNT(*) FROM docs WHERE author_key=''").fetchone()[0],
    }
    for lang in ("en","es"):
        items["identity"][lang] = {}
        for label, key in (("works","group_id"),("authors","author_key")):
            cond = f"language=? AND {key}<>''"
            query = f"SELECT {key},SUM(inputs),SUM(content),COUNT(*) FROM docs WHERE {cond} GROUP BY {key} ORDER BY 2 DESC,1 LIMIT 10"
            items["identity"][lang][label] = [list(row) for row in index.execute(query, (lang,))]
    return items


def attach_and_inventory():
    with closing(r1.combined(R1)) as source:
        source.row_factory = sqlite3.Row
        spec = load(R1 / "manifest.json")
        roots = {"base": Path(spec["base"]["blobs"]), "adiciones": R1 / "blobs"}
        guard = Protection()
        files = {}
        for path, expected, scope in protected_inputs():
            guard.registry(path, expected, scope)
            files[scope] = expected
        historic_holds(source, guard)
        from historical_metadata import load_extra
        load_extra(guard)
        near, compares = guard.bands_matches(source)
        counts = Counter()
        cuts = Counter()
        candidate = ROOT / "train-metadata.staging.sqlite"
        if candidate.exists() or (ROOT/"train-metadata.sqlite").exists():
            raise ValueError("existing inventory must be verified before any repeat")
        prior_path = ROOT / "preliminary-endpoints/train-metadata.sqlite"
        prior = {}
        if prior_path.is_file():
            with closing(r1.readonly(prior_path)) as old:
                prior = {r["id"]: (r["origin"],r["bytes"],r["content_hash"])
                         for r in old.execute("SELECT id,origin,bytes,content_hash FROM docs")}
        source_stats = source.execute("SELECT count(*),sum(tokens) FROM r1_train").fetchone()
        if tuple(source_stats) != (670040, 594291174):
            raise ValueError("combined view does not reconcile to P4b")
        index = sqlite3.connect(candidate)
        try:
            index.executescript(SCHEMA)
            with index:
                for row in source.execute("SELECT * FROM r1_train"):
                    counts["union_documents"] += 1
                    info = json.loads(row["info"])
                    reasons = set(guard.metadata_matches(row,info)) | near.get(row["id"], set())
                    if reasons:
                        counts["excluded_documents"] += 1
                        counts["excluded_content"] += row["tokens"]
                        cuts.update(reasons)
                        continue
                    if row["source"] not in wp0.FAMILIES or row["domain"] not in wp0.DOMAINS:
                        raise ValueError("source or domain outside frozen authorized vocabulary")
                    path = checked_blob(row, roots[row["origin"]])
                    if prior.get(row["id"]) == (row["origin"],row["bytes"],row["content_hash"]):
                        counts["same_session_sha_reused"] += 1
                    else:
                        if digest(path) != row["content_hash"]:
                            raise ValueError("eligible TRAIN blob integrity failure")
                        counts["newly_hashed_eligible_blobs"] += 1
                    counts["hashed_eligible_blobs"] += 1
                    content = row["tokens"]
                    length = max(v for v in LENGTHS if content >= v)
                    rights = info.get("license") or ""
                    if not rights:
                        raise ValueError("missing rights in an eligible row")
                    index.execute("INSERT INTO docs VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", (
                        row["id"],row["fingerprint"],row["content_hash"],row["origin"],row["language"],
                        row["domain"],row["source"],wp0.FAMILIES[row["source"]],row["group_id"],
                        row["author"] or "",author_key(row["author"],row["source"]),rights,content,
                        plan.input_tokens(content),content+1,row["bytes"],length))
                    if counts["hashed_eligible_blobs"] % 150000 == 0:
                        print("hashed",counts["hashed_eligible_blobs"],flush=True)
            for key in ("fingerprint","content_hash"):
                if index.execute(f"SELECT 1 FROM docs GROUP BY {key} HAVING count(*)>1 LIMIT 1").fetchone():
                    raise ValueError(f"duplicate {key} in eligible TRAIN")
            assert counts["union_documents"] - counts["excluded_documents"] == counts["hashed_eligible_blobs"]
            index.executescript("""
            CREATE VIEW by_author AS SELECT language,author_key,COUNT(*) AS documents,
                SUM(content) AS content,SUM(inputs) AS inputs,SUM(targets) AS targets
                FROM docs GROUP BY language,author_key;
            CREATE VIEW by_work AS SELECT language,group_id,COUNT(*) AS documents,
                SUM(content) AS content,SUM(inputs) AS inputs,SUM(targets) AS targets
                FROM docs GROUP BY language,group_id;
            """)
            summary = inventory(index, {"pinned_registry_sha256":files,
                "historic_and_current_keys_by_scope": {f"{name}|{field}": n for (name,field),n in guard.origins.items()},
                "reconciliation": dict(counts), "exclusion_reasons":dict(cuts),
                "lsh_pair_checks":compares,"lsh_flagged":len(near),
                "scope": "Exact metadata and group/alias checks against historical heldouts and P5/P5b; approximate P5/P5b comparisons among shared LSH bands only"})
            index.close()
        except BaseException:
            index.close()
            raise
        candidate.rename(ROOT/"train-metadata.sqlite")
        (ROOT/"inventory.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
        print("inventory",summary["totals"],"excluded",counts["excluded_documents"],"LSH",compares,flush=True)


if __name__=="__main__":
    attach_and_inventory()
