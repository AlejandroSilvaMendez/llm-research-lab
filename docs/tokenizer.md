# Tokenizer Engine v0.1

El comando `llm_lab.tokenizer` usa DATASET-0001 y el intérprete de datos existente en Ubuntu WSL. La [configuración](../configs/tokenizer/gen00.json) fija el hash lógico esperado y la lista de candidatos. El [lock](../configs/tokenizer/requirements.lock.txt) registra las versiones exactas del entorno Python. Tokenizers proporciona el entrenador BPE y el códec ByteLevel en Rust. Se inicializa el modelo vacío, con los 256 símbolos byte-level, frecuencia mínima 2 y cuatro hilos Rayon. No se descarga un vocabulario ni se usa el Hub. [API de entrenadores](https://huggingface.co/docs/tokenizers/en/api/trainers) · [ByteLevel](https://huggingface.co/docs/tokenizers/en/api/pre-tokenizers)

## Uso desde el checkout canónico

```bash
export PYTHONPATH=src
python=artifacts/.venv-data/bin/python
artifact=artifacts/tokenizer/EXP-TOK-002/bpe-8192

"$python" -m llm_lab.tokenizer audit
"$python" -m llm_lab.tokenizer train --vocab-size 8192 --output artifacts/tokenizer/nueva-corrida/bpe-8192
"$python" -m llm_lab.tokenizer evaluate --artifact "$artifact" --split validation
"$python" -m llm_lab.tokenizer evaluate --artifact "$artifact" --split train
printf '  Café\r\n<|eos|> 😀  ' | "$python" -m llm_lab.tokenizer encode --artifact "$artifact" |
  "$python" -m llm_lab.tokenizer decode --artifact "$artifact"
```

Cada artefacto local contiene `tokenizer.json` y `metadata.json` con versión de esquema, configuración, commit, orden real de documentos y hashes. La carga comprueba SHA-256 del archivo, firmas de vocabulario y merges, vocabulario real, alfabeto e IDs. Las nuevas corridas usan un directorio nuevo. La CLI comprueba la revisión aprobada antes de entrenar o evaluar.

`audit` verifica el manifiesto contra la evidencia publicada en FASE 02 y los SHA-256 de todos los fragmentos a nivel de archivo. En ese modo Parquet de `test` se trata como bytes opacos y no se descodifican sus filas. El ajuste abre solo `train`. La evaluación acepta únicamente `train` o `validation`, y la selección usa `validation`.

## Contrato para secuencias futuras

- `ByteLevelBPE.load(Path(...))` devuelve modelo y metadatos comprobados. `encode(text)` y `encode_batch(texts)` conservan Unicode, espacios y saltos. Se desactiva el espacio inicial implícito y no se aplica normalizador. La CLI acepta texto UTF-8 por stdin y emite un array JSON o texto UTF-8 sin añadir salto.
- Los IDs 0, 1, 2 y 3 corresponden a PAD, BOS, EOS y reservado. Los literales que coinciden con esas cadenas se tratan como texto. `encode(..., boundaries=True)` o `--boundaries` permiten añadir BOS y EOS explícitamente. `decode` comprueba los IDs y omite los de control. El round-trip exacto se garantiza para secuencias producidas al codificar texto íntegro, con o sin BOS y EOS.
- El futuro consumidor recibe listas de enteros por documento. Deberá especificar contexto, máscaras, cortes, PAD y fronteras a nivel de lote y mantener el aislamiento entre particiones. En esta fase se mide el coste aproximado de secuencias. El empaquetado y entrenamiento quedan pendientes.

Para todas las mediciones, se cuentan palabras como secuencias Unicode alfanuméricas sin guion bajo y se conserva el apóstrofo interno. Bytes significa UTF-8 real. Tokens por byte y por palabra son cocientes de totales. El p95 usa rango más próximo sobre documentos. Los conteos excluyen tokens de control y padding. [Informe](reports/phase-03.md) · [Resultados agregados](reports/tokenizer/phase-03-results.json)
