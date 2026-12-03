# Entrega vigente a dirección técnica

2 de diciembre de 2026 · FASE 06 · Claude Code. Base `00eba6a`; corrida con el código `78b0491`. El propietario autorizó la fase; criterios del [issue #6](https://github.com/AlejandroSilvaMendez/llm-research-lab/issues/6). FASE 05.5 consta como [aprobada con GO condicionado](https://github.com/AlejandroSilvaMendez/llm-research-lab/issues/5).

## Trabajo y resultados

Primer preentrenamiento real de GEN-00 (EXP-PRETRAIN-001): 6.000 pasos, 76,9 M de tokens de entrada, validation completa de 9,042 a 3,445 nats (perplejidad 31,35), por debajo de unigrama (7,399) y bigrama (5,585). Mejor y último checkpoint: paso 6.000. 28 checkpoints locales, 24,4 minutos de GPU, máximo 61 °C. 173 pruebas, Ruff y pip check. [Informe](../reports/phase-06.md) · [ADR 0007](../adr/0007-supervised-pretraining.md) · [Resultados](../reports/training/phase-06-results.json) · [Guía](../training.md)

## Estado y límites

No queda ningún proceso de entrenamiento, supervisor ni muestreador. Test sin abrir y sin muestras de generación. Sin cubrir: `wsl --shutdown`, suspensión manual, reinicio y temperatura de CPU. Pendiente: revisión de dirección técnica. FASE 07 requiere autorización explícita. Reanudar EXP-PRETRAIN-001 no forma parte de ninguna autorización vigente.

[Protocolo de relevo entre agentes](AGENT_HANDOFF.md)

## Historial por fase

- [FASE 00 · Fundación](PHASE-00.md)
- [FASE 01 · Laboratorio AMD](PHASE-01.md)
- [FASE 02 · Data Engine](PHASE-02.md)
- [FASE 03 · Tokenizer Engine](PHASE-03.md)
- [FASE 04 · Model Engine](PHASE-04.md)
- [FASE 05 · Pretraining Engine](PHASE-05.md)
- [FASE 05.5 · Auditoría integral](PHASE-05.5.md)
- [FASE 06 · Preentrenamiento GEN-00](PHASE-06.md)
