"""Check the selected local tokenizer against the GEN-00 decoder with an authored fixture (CPU)."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import torch  # noqa: E402

from llm_lab.model import Decoder, DecoderConfig  # noqa: E402
from llm_lab.model.tokenizer_contract import load_tokenizer  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = [
    "The laboratory builds its own model from random weights. Literal: <|eos|>",
    "El laboratorio verifica cada paso antes de entrenar.\n  ¿Café? 😀",
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--artifact", type=Path, default=ROOT / "artifacts/tokenizer/EXP-TOK-002/bpe-8192"
    )
    args = parser.parse_args()
    opened = []
    sys.addaudithook(lambda event, a: opened.append(str(a[0])) if event == "open" else None)

    config = DecoderConfig.from_json(ROOT / "configs" / "model" / "gen00.json")
    tokenizer, metadata = load_tokenizer(config, args.artifact)
    rows = [tokenizer.encode(text, boundaries=True) for text in FIXTURE]
    if [tokenizer.decode(row) for row in rows] != FIXTURE:
        raise RuntimeError("Fixture round-trip failed")
    length = max(map(len, rows))
    batch = torch.tensor([row + [config.pad_id] * (length - len(row)) for row in rows])
    torch.set_num_threads(4)
    with torch.inference_mode():
        output = Decoder(config).eval()(batch, compute_loss=True)
    forbidden = [p for p in opened if "datasets" in p or p.endswith((".parquet", ".sqlite"))]
    if forbidden or not torch.isfinite(output.logits).all():
        raise RuntimeError(f"Integration check failed: {forbidden}")
    print(
        json.dumps(
            {
                "status": "pass",
                "check": "tokenizer_decoder_integration",
                "device": "cpu",
                "tokenizer_sha256": metadata["tokenizer_sha256"],
                "token_lengths": [len(row) for row in rows],
                "logits_shape": list(output.logits.shape),
                "target_count": output.target_count.item(),
                "untrained_loss": output.loss.item(),
                "dataset_files_opened": 0,
            }
        )
    )


if __name__ == "__main__":
    main()
