# Model Engine v0.1

Decoder-only causal propio en PyTorch para GEN-00, con pesos inicializados al azar. La [configuración](../configs/model/gen00.json) fija dimensiones, semilla y el SHA-256 del tokenizador seleccionado. Decisiones y alternativas en el [ADR 0004](adr/0004-decoder.md), mediciones en el [informe de FASE 04](reports/phase-04.md).

## Arquitectura

`embedding → 6 × (RMSNorm → atención causal con RoPE → residual → RMSNorm → SwiGLU → residual) → RMSNorm → proyección ligada al embedding`

| Campo | GEN-00 |
| --- | --- |
| Vocabulario | 8.192 (PAD 0, BOS 1, EOS 2, reservado 3) |
| `d_model`, bloques, cabezas | 256, 6, 4 cabezas de 64 |
| `d_ff` | 704 |
| Contexto configurado | 512 |
| Dropout, base RoPE, épsilon RMSNorm | 0, 10.000, 1e-5 |
| Parámetros únicos entrenables | 6.917.376 |

El contexto es un límite de configuración. La capacidad efectiva se desconoce hasta entrenar y evaluar.

## API

```python
from pathlib import Path
from llm_lab.model import Decoder, DecoderConfig

config = DecoderConfig.from_json(Path("configs/model/gen00.json"))
model = Decoder(config, device="cuda", dtype=torch.float32)
output = model(input_ids, compute_loss=True)  # input_ids: torch.long [B,T]
```

- `Decoder.forward(input_ids, *, compute_loss=False, position_offset=0)` devuelve `DecoderOutput(logits, loss, target_count)`.
- `logits` tiene forma `[B,T,8192]` y el dtype del cómputo (BF16 bajo autocast). `loss` es un escalar FP32 y `target_count` el número de objetivos válidos. Ambos son `None` sin `compute_loss`.
- `position_offset` desplaza las posiciones RoPE y exige `offset + T ≤ max_context`. No existe caché de claves y valores ni generación.
- `Decoder(config, device=..., dtype=...)` acepta dtypes de coma flotante. Para precisión mixta, usa parámetros FP32 y `torch.autocast`.

## Contrato de secuencias, máscaras y pérdida

- Cada fila contiene como máximo un segmento de documento. BOS solo puede ocupar la posición 0. Después de EOS solo puede haber PAD. Un fragmento sin BOS o sin EOS es válido.
- PAD es obligatoriamente final (padding a la derecha). Se admiten filas formadas solo por PAD.
- El ID reservado y los IDs fuera de rango se rechazan con `ValueError`.
- El empaquetado de varios documentos en una fila queda diferido. Intentarlo produce un error, de modo que no hay atención cruzada silenciosa. Los cortes de contexto y la construcción de lotes pertenecen a la fase de entrenamiento.
- Sin PAD se usa la ruta `is_causal` de SDPA. Con PAD se construye una máscara booleana causal que excluye claves PAD. Cada consulta PAD atiende a su propia posición para evitar filas sin claves y sus logits se anulan.
- El desplazamiento de siguiente token se aplica una sola vez dentro del modelo: `logits[:, t]` predice `input_ids[:, t+1]`. Entrega los IDs sin desplazar.
- Los objetivos PAD se excluyen. EOS es objetivo, BOS nunca lo es. La pérdida es la suma de entropía cruzada FP32 dividida por `target_count`. Con cero objetivos vale 0 con gradiente nulo. Para acumular gradientes entre lotes, pondera por `target_count`.
- La validación de entradas transfiere cinco booleanos del dispositivo en cada forward (una sincronización).

## Inicialización

La semilla de la configuración alimenta un generador CPU propio, así que el resultado no depende del dispositivo ni altera el RNG global. Pesos lineales y embedding siguen N(0, 0,02²). Las proyecciones residuales (`attention.out` y `feedforward.down`) usan 0,02/√(2·6). Las escalas RMSNorm empiezan en 1. No hay sesgos. La fila PAD del embedding empieza en cero y sus entradas se anulan; como la tabla está ligada a la salida, esa fila puede recibir gradiente a través de la proyección.

## Tokenizador

`llm_lab.model.tokenizer_contract.load_tokenizer(config, directorio)` carga el artefacto local verificado y rechaza diferencias de SHA-256, tamaño o IDs de control. El decoder no importa el tokenizador ni el Data Engine.

## Estado guardado

`state_dict` contiene una sola copia de la tabla ligada (`embedding.weight`). Las tablas RoPE y máscaras son buffers no persistentes que se reconstruyen desde la configuración. El formato de checkpoint con reanudación pertenece a FASE 05.

## Reproducción en Ubuntu WSL

```bash
export PATH="/opt/rocm-7.2.1/bin:$PATH"
export LD_LIBRARY_PATH="/opt/rocm-7.2.1/lib:/opt/rocm/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export HSA_ENABLE_DXG_DETECTION=1

# Suite completa en CPU (intérprete de datos con torch del venv ROCm)
PYTHONPATH=src:.venv/lib/python3.12/site-packages artifacts/.venv-data/bin/python -m pytest
PYTHONPATH=src:.venv/lib/python3.12/site-packages artifacts/.venv-data/bin/python scripts/model/verify_tokenizer.py

.venv/bin/python scripts/model/gpu_smoke.py --output artifacts/model/nueva-corrida/smoke.json
.venv/bin/python scripts/model/benchmark.py --output artifacts/model/nueva-corrida/benchmark.json
```

Ambos scripts usan la GPU por defecto, fallan si no hay HIP y admiten `--device cpu` de forma explícita. El benchmark limita la carga según [su configuración](../configs/model/benchmark.json). La temperatura de GPU se muestrea desde Windows, sin elevación:

```powershell
.\scripts\windows\sample_gpu_telemetry.ps1 -DurationSeconds 120 -OutputPath .\gpu-telemetry.csv
```
