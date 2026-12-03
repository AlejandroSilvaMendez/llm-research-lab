# Entrega vigente a dirección técnica

2 de diciembre de 2026 · FASE 04 · Responsable Claude Code, relevo de Codex. Base 6634673, código experimental 239a5ac. El propietario autorizó continuar y completar la fase; criterios del [issue #3](https://github.com/AlejandroSilvaMendez/llm-research-lab/issues/3). FASE 03 consta como [aprobada por dirección técnica](https://github.com/AlejandroSilvaMendez/llm-research-lab/issues/2#issuecomment-7362252814).

## Trabajo y resultados

Decoder causal propio de 6.917.376 parámetros únicos con RMSNorm, RoPE, SwiGLU y salida ligada, contrato de un documento por fila y vínculo verificado con el tokenizador. Pasaron 86 pruebas CPU, Ruff y pip check. En la RX 9060 XT pasaron paridad con CPU, causalidad, padding y 30 pasos AdamW sintéticos en FP32 y BF16, y se midieron 48 de 48 casos de benchmark. [Informe](../reports/phase-04.md) · [ADR](../adr/0004-decoder.md) · [API](../model.md) · [Resultados](../reports/model/phase-04-results.json)

## Relevo

Codex dejó cuatro archivos sin commit y un bloqueo `codex-phase04-issue3-6634673` sobre 6634673. Tras comprobar ausencia de escrituras y de procesos de cómputo, el propietario autorizó su recuperación. El registro del bloqueo, los originales y sus SHA-256 se conservan en `artifacts/handoffs/` (local).

## Auditoría y límites

Dirección técnica debe revisar arquitectura, contrato de máscaras y pérdida, pruebas y mediciones. La temperatura de CPU no se midió y la de GPU corresponde a una carga de unos 40 s. No hubo preentrenamiento, lectura de DATASET-0001 ni de test, pesos externos, instalaciones ni tareas recurrentes. FASE 05 requiere autorización explícita.

[Protocolo de relevo entre agentes](AGENT_HANDOFF.md)

## Historial por fase

- [FASE 00 · Fundación](PHASE-00.md)
- [FASE 01 · Laboratorio AMD](PHASE-01.md)
- [FASE 02 · Data Engine](PHASE-02.md)
- [FASE 03 · Tokenizer Engine](PHASE-03.md)
- [FASE 04 · Model Engine](PHASE-04.md)
