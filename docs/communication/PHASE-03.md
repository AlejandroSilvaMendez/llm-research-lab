# Entrega FASE 03 · Tokenizer Engine

2 de diciembre de 2026. Responsable Codex. Base `5f08c1f`, código experimental `3c0a342`. Objetivo autorizado en el [issue #2](https://github.com/AlejandroSilvaMendez/llm-research-lab/issues/2).

Se entrenaron y evaluaron tres candidatos byte-level BPE en CPU. Se eligió 8.192 según métricas de validation y presupuesto de parámetros. Se usó exclusivamente train para el ajuste. No se descodificaron ni contaron documentos test. Pasaron 26 pruebas, Ruff y pip check. La repetición de 8.192 reprodujo el JSON byte por byte. Se comprobó la Radeon mediante HIP.

Artefacto seleccionado y metadatos en `artifacts/tokenizer/EXP-TOK-002/bpe-8192/`. El corpus, los vocabularios completos y logs permanecen locales. Dirección técnica debe auditar métricas, aislamiento de particiones y elección de vocabulario. FASE 04 requiere autorización explícita. [Informe](../reports/phase-03.md) · [ADR](../adr/0003-byte-bpe.md) · [Resultados](../reports/tokenizer/phase-03-results.json)
