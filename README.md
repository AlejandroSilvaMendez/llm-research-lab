# llm-research-lab

Laboratorio local para construir un LLM de propósito general con pesos inicializados aleatoriamente. La base de experimentación incluye infraestructura AMD y un corpus bilingüe propio de preentrenamiento.

| Fase | Estado |
| --- | --- |
| 00 · Project Foundation | Aprobada |
| 01 · Computational Laboratory | Aprobada. Entrenamiento verificado en la Radeon RX 9060 XT con WSL 2. |
| 02 · Data Engine | Aprobada para investigación local GEN-00, con limitaciones. |
| 03 · Tokenizador propio | Aprobada para investigación local GEN-00. BPE de 8.192 seleccionado. |
| 04 · Transformer experimental | Aprobada para GEN-00 experimental. 6.917.376 parámetros. |
| 05 · Motor de entrenamiento | Verificado y auditado (FASE 05.5). |
| 06 · Preentrenamiento GEN-00 | Aprobada. Validation 3,445 nats por objetivo. |
| 07 · Evaluación e inferencia | Aprobada. Test 3,450 nats; texto todavía no útil. |
| 08 · Conversacional | Diferida. |
| 09 · Revisión y diseño de GEN-01 | Propuesta entregada; revisión pendiente. |

- [Estado central](PROJECT_STATUS.md), [entrega a dirección](docs/communication/HANDOFF.md) e [índice experimental](experiments/INDEX.md).
- [Relevo entre Codex y Claude Code](docs/communication/AGENT_HANDOFF.md).
- [Acta del proyecto](PROJECT_CHARTER.md), [requisitos funcionales](docs/01_functional_requirements.md) y [hoja de ruta](ROADMAP.md).
- [Reanudación de WSL, Ubuntu y ROCm](docs/06_environment_strategy.md) y [matriz de compatibilidad](docs/research/amd-wsl-compatibility.md).
- [Inventario Windows](docs/05_hardware_inventory.md), [auditoría inicial](docs/reports/phase-00-01.md) y [aceptación de FASE 01](docs/reports/phase-01-resume.md).
- [CLI de datos](docs/data-engine.md), [informe de FASE 02](docs/reports/phase-02.md) y [auditoría de DATASET-0001](docs/reports/dataset-0001-audit.md).
- [CLI de tokenizador](docs/tokenizer.md) e [informe de FASE 03](docs/reports/phase-03.md).
- [Model Engine](docs/model.md) e [informe de FASE 04](docs/reports/phase-04.md).
- [Guía del motor de entrenamiento](docs/training.md), informes de [FASE 05](docs/reports/phase-05.md), [FASE 05.5](docs/reports/phase-05.5-audit.md) y [FASE 06](docs/reports/phase-06.md).
- [Probar GEN-00 en local](docs/inference.md), [informe de FASE 07](docs/reports/phase-07.md) y [todas sus muestras](docs/reports/evaluation/phase-07-samples.md).
- [Propuesta de GEN-01](docs/reports/phase-09-gen01-design.md) y [fuentes candidatas](docs/research/gen01-data-sources.md).
- [Protocolo experimental](docs/04_research_methodology.md), [plantilla](experiments/TEMPLATE.md) y [decisiones](docs/adr/README.md).

Los diagnósticos Python usan GPU AMD por defecto. Indica `--device cpu` para una ejecución independiente en CPU. Los resultados brutos se guardan en `artifacts/`; los informes revisados viven en `docs/reports/`.
