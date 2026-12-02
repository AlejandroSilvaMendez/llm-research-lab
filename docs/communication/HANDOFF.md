# Entrega vigente a dirección técnica

2 de diciembre de 2026 · FASE 03 · Responsable Codex. Base 5f08c1f, código experimental 3c0a342. El propietario autorizó la fase y los criterios se leyeron en el [issue #2](https://github.com/AlejandroSilvaMendez/llm-research-lab/issues/2).

## Trabajo y resultados

Se añadieron la CLI de BPE, el acceso acotado a particiones, la configuración fijada, pruebas de reversibilidad y separación, el ADR 0003 y resultados agregados. El entrenamiento comparó 4.096, 8.192 y 16.384 IDs con el mismo train. Se eligió 8.192 mediante validation, donde emitió 1.584.070 tokens, un 11,98 % menos que 4.096. El conjunto test sigue reservado. La repetición de 8.192 produjo el mismo vocabulario, merges y archivo JSON.

Pasaron 26 casos de pytest, Ruff y pip check. La Radeon volvió a enumerarse mediante HIP. Se usó el entorno aislado de datos con Tokenizers 0.23.3. El artefacto local y su SHA figuran en el [informe técnico](../reports/phase-03.md). [CLI y contrato](../tokenizer.md) · [ADR](../adr/0003-byte-bpe.md) · [Resultados agregados](../reports/tokenizer/phase-03-results.json)

## Auditoría y límites

Dirección técnica debe revisar selección, coste teórico, hashes e aislamiento de particiones. Los conteos reflejan el corpus Wikipedia 2023 y las ventanas son estimaciones sin empaquetado. La fuente de datos sigue privada y su redistribución requiere revisión de derechos. El presupuesto total, contexto y demás decisiones del Transformer quedan pendientes. FASE 04 requiere autorización explícita. Antes de entrenamiento prolongado conserva las puertas de termometría y benchmark representativo.

[Protocolo de relevo entre agentes](AGENT_HANDOFF.md)

## Historial por fase

- [FASE 00 · Fundación](PHASE-00.md)
- [FASE 01 · Laboratorio AMD](PHASE-01.md)
- [FASE 02 · Data Engine](PHASE-02.md)
- [FASE 03 · Tokenizer Engine](PHASE-03.md)
