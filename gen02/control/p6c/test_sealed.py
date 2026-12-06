"""Synthetic fixtures for the sealed pass. No real dataset is opened."""
import gzip
import json
import random
from hashlib import sha256

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import sealed_pass as s


def words(seed, n, prefix="w"):
    generator = random.Random(seed)
    return [f"{prefix}{generator.randrange(10**9)}" for _ in range(n)]


SECRET = words(1, 400, "zzreservado")        # long reference
SECOND = words(2, 60, "zzreservado")         # TEST reference
TINY = ["zzreservado", "corto", "tres"]      # shorter than five words


def dataset(root, texts=None, rows=None):
    texts = texts or {"validation": [(" ".join(SECRET), "es"), (" ".join(TINY), "es")],
                      "test": [(" ".join(SECOND), "en")], "train": [(" ".join(words(9, 50)), "es")]}
    shards = []
    for split, items in texts.items():
        (root / split).mkdir(parents=True)
        path = root / split / "part-00000.parquet"
        pq.write_table(pa.table({"text": [t for t, _ in items], "language": [x for _, x in items]}), path)
        shards.append({"split": split, "path": f"{split}/part-00000.parquet", "rows": len(items),
                       "sha256": sha256(path.read_bytes()).hexdigest()})
    (root / "manifest.json").write_text(json.dumps({"shards": shards}))
    return root


def training(root, items):
    (root / "base").mkdir(parents=True)
    documents = {}
    for name, (text, group) in items.items():
        data = text.encode()
        identity = sha256(name.encode()).hexdigest()
        (root / "base" / identity).write_bytes(data)
        documents[identity] = {"origin": "base", "content_hash": sha256(data).hexdigest(), "language": "es",
                               "source": "fixture", "inputs": len(text.split()), "group": group}
    return documents, {"base": root / "base"}


def ids(path):
    return set(gzip.decompress(path.read_bytes()).decode().split())


def key(name):
    return sha256(name.encode()).hexdigest()


FIXTURES = {
    "copy": (" ".join(SECRET), "g-copy"),
    # exactly 13 shared words inside a long document: caught by the window only
    "window13": (" ".join(words(3, 900) + SECRET[100:113] + words(4, 900)), "g-window"),
    # 12 shared words in the same setting: below both criteria
    "window12": (" ".join(words(5, 900) + SECRET[100:112] + words(6, 900)), "g-below"),
    # many separate 8-word pieces: containment above 0.10 with no 13-word window
    "scattered": (" ".join(sum((SECRET[i:i + 8] + words(100 + i, 3) for i in range(0, 80, 20)), [])
                           + words(7, 20)), "g-scattered"),
    "sibling": (" ".join(words(8, 80)), "g-copy"),
    "tiny": (" ".join(TINY).upper(), "g-tiny"),
    "second": (" ".join(words(10, 30) + SECOND[5:40] + words(11, 30)), "g-second"),
    "clean": (" ".join(words(12, 300)), "g-clean"),
}


def test_criteria_groups_and_aggregates(tmp_path):
    record = s.access(dataset(tmp_path / "ds"), tmp_path / "out", ("validation", "test"))
    assert record["references"] == 3 and {f["split"] for f in record["files"]} == {"validation", "test"}
    documents, roots = training(tmp_path / "train", FIXTURES)
    summary = s.scan(tmp_path / "out", documents, roots, processes=2)
    affected = ids(tmp_path / "out/affected-train-ids.tsv.gz")
    excluded = ids(tmp_path / "out/excluded-train-ids.tsv.gz")
    assert affected == {key(n) for n in ("copy", "window13", "scattered", "tiny", "second")}
    assert excluded == affected | {key("sibling")}
    ref = s.load(tmp_path / "out")
    flags = {n: [bool(x) for x in s.compare(FIXTURES[n][0].encode(), "", ref)] for n in FIXTURES}
    assert flags["window13"] == [False, True, False]
    assert flags["window12"] == [False, False, False]
    assert flags["scattered"] == [True, False, False]
    assert flags["tiny"] == [False, False, True]
    assert summary["references"]["validation|es"]["references"] == 2
    assert summary["references"]["validation|es"]["shorter_than_5_words"] == 1
    assert summary["references"]["test|en"]["with_any_match"] == 1


def test_nothing_written_or_printed_holds_reference_text(tmp_path, capfd):
    s.access(dataset(tmp_path / "ds"), tmp_path / "out", ("validation", "test"))
    documents, roots = training(tmp_path / "train", {"clean": FIXTURES["clean"], "copy": FIXTURES["copy"]})
    s.scan(tmp_path / "out", documents, roots, processes=2)
    shown = capfd.readouterr()
    assert "zzreservado" not in shown.out + shown.err
    produced = list((tmp_path / "out").iterdir())
    assert sorted(p.name for p in produced) == ["ACCESS.json", "affected-train-ids.tsv.gz",
                                                "excluded-train-ids.tsv.gz", "fingerprints.npz", "summary.json"]
    for path in produced:
        data = path.read_bytes()
        if path.suffix == ".gz":
            data = gzip.decompress(data)
        assert b"zzreservado" not in data and "zzreservado".encode("utf-32-le") not in data
    assert (tmp_path / "out/fingerprints.npz").stat().st_mode & 0o777 == 0o600


def test_second_access_is_refused(tmp_path):
    root = dataset(tmp_path / "ds")
    s.access(root, tmp_path / "out", ("validation", "test"))
    with pytest.raises(s.Refused, match="already accessed"):
        s.access(root, tmp_path / "out", ("validation", "test"))


def test_only_the_allowed_splits_are_opened(tmp_path):
    root = dataset(tmp_path / "ds")
    (root / "train/part-00000.parquet").write_bytes(b"not parquet")
    assert s.access(root, tmp_path / "out", ("validation", "test"))["references"] == 3
    manifest = json.loads((root / "manifest.json").read_text())
    manifest["shards"][0]["path"] = "../blind/part-00000.parquet"
    (root / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(s.Refused, match="unexpected shard path"):
        s.access(root, tmp_path / "other", ("validation", "test"))
    assert not (tmp_path / "other").exists()


@pytest.mark.parametrize("damage", ["digest", "parse", "column"])
def test_failures_report_no_content_and_stay_consumed(tmp_path, damage):
    root = dataset(tmp_path / "ds")
    path = root / "test/part-00000.parquet"
    manifest = json.loads((root / "manifest.json").read_text())
    if damage == "digest":
        path.write_bytes(path.read_bytes() + b"x")
    else:
        if damage == "parse":
            path.write_bytes(b"zzreservado" * 100)
        else:
            pq.write_table(pa.table({"zzreservado": ["zzreservado"]}), path)
        for shard in manifest["shards"]:
            if shard["split"] == "test":
                shard["sha256"] = sha256(path.read_bytes()).hexdigest()
        (root / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(s.Refused) as caught:
        s.access(root, tmp_path / "out", ("validation", "test"))
    assert "zzreservado" not in str(caught.value) and caught.value.__cause__ is None
    assert "zzreservado" not in (tmp_path / "out/ACCESS.json").read_text()
    assert not (tmp_path / "out/fingerprints.npz").exists()
    with pytest.raises(s.Refused, match="already accessed"):
        s.access(root, tmp_path / "out", ("validation", "test"))
    with pytest.raises(s.Refused, match="did not complete"):
        s.load(tmp_path / "out")


def test_changed_sealed_hashes_and_blobs_are_refused(tmp_path):
    s.access(dataset(tmp_path / "ds"), tmp_path / "out", ("validation", "test"))
    documents, roots = training(tmp_path / "train", {"clean": FIXTURES["clean"]})
    (roots["base"] / key("clean")).write_bytes(b"altered")
    with pytest.raises(s.Refused, match="blob digest"):
        s.scan(tmp_path / "out", documents, roots, processes=1)
    sealed = tmp_path / "out/fingerprints.npz"
    sealed.write_bytes(sealed.read_bytes() + b"x")
    with pytest.raises(s.Refused, match="sealed hashes differ"):
        s.load(tmp_path / "out")


def test_unexpected_errors_print_only_their_type(capsys):
    try:
        raise ValueError("zzreservado")
    except ValueError as error:
        s.quiet(type(error), error, error.__traceback__)
    shown = capsys.readouterr().err
    assert "ValueError" in shown and "zzreservado" not in shown
