"""The FASE 09 design arithmetic agrees with the decoder's own parameter accounting."""

import importlib.util
import json
from pathlib import Path

import pytest

pytest.importorskip("torch")

from llm_lab.model import DecoderConfig  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "gen01_estimates", ROOT / "scripts/design/gen01_estimates.py"
)
estimates = importlib.util.module_from_spec(spec)
spec.loader.exec_module(estimates)


@pytest.mark.parametrize("name", estimates.MODELS)
def test_parameter_formula_matches_the_decoder_configuration(name):
    base = json.loads((ROOT / "configs/model/gen00.json").read_text())
    vocab, d_model, layers, heads, d_ff = estimates.MODELS[name]
    base.update(vocab_size=vocab, d_model=d_model, layers=layers, heads=heads, d_ff=d_ff)
    assert DecoderConfig(**base).parameter_count == estimates.parameters(*estimates.MODELS[name])


def test_candidates_stay_in_the_provisional_range_and_report_is_current():
    for name, shape in estimates.MODELS.items():
        if name != "GEN-00":
            assert 30e6 <= estimates.parameters(*shape) <= 50e6
    published = json.loads((ROOT / "docs/reports/design/gen01-estimates.json").read_text())
    assert published == json.loads(json.dumps(estimates.estimates()))
