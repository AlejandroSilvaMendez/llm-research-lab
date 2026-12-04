# Reproducible CPU examples

Run the tokenizer snippet after installing the base [package](installation.md). The decoder snippet also needs the `model` extra. Both run outside a source checkout, use only synthetic input, and write no artifacts.

## Byte-level tokenizer round-trip

```bash
python - <<'PY'
from llm_lab.tokenizer.core import ByteLevelBPE

texts = ["The laboratory records its inputs.", "El laboratorio registra sus datos."]
tokenizer = ByteLevelBPE.fit(texts, vocab_size=290, min_frequency=1)
sample = "  Café and tea.\n"
encoded = tokenizer.encode(sample)
assert tokenizer.decode(encoded) == sample
print("Exact round-trip:", repr(sample))
PY
```

## Decoder inference with a synthetic input

```bash
python - <<'PY'
import torch

from llm_lab.model import Decoder, DecoderConfig

torch.manual_seed(7)
config = DecoderConfig(
    vocab_size=97, pad_id=0, bos_id=1, eos_id=2, reserved_id=3,
    d_model=32, layers=2, heads=4, d_ff=48, max_context=24, dropout=0.0,
    rope_theta=10000.0, rms_epsilon=1e-5, init_std=0.02, seed=7,
    tokenizer_sha256="0" * 64,  # Placeholder for this synthetic example.
)
model = Decoder(config).eval()
with torch.inference_mode():
    logits = model(torch.tensor([[1, 42, 17, 2]])).logits
assert logits.shape == (1, 4, 97)
print("Logits shape:", tuple(logits.shape))
PY
```

The decoder starts with randomly initialized weights. The example checks the model interface and tensor shape.
