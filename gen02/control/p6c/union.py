"""The eligible TRAIN union of the three certified components, as P6.2 selected it."""
import json
from pathlib import Path

import catalog as p6
import mix
import r2

ROOT = Path(__file__).resolve().parent
CONTROL = ROOT.parent
P6B = CONTROL / "p6b"
R2 = P6B / r2.DATASET


def open_union():
    return mix.union()


def blob_roots():
    spec = json.loads((p6.R1 / "manifest.json").read_text())
    return {"base": Path(spec["base"]["blobs"]), "adiciones": p6.R1 / "blobs", "adiciones_r2": R2 / "blobs"}


SHINGLE_SOURCES = (
    ("base", CONTROL / "work/catalog.sqlite"),
    ("adiciones", p6.R1 / "additions.sqlite"),
    ("adiciones_r2", R2 / "additions.sqlite"),
)
