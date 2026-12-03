# Entrega vigente a dirección técnica

2 de diciembre de 2026 · G1.2 · Codex. Base f814660. [Decisión a 150 M](https://github.com/AlejandroSilvaMendez/llm-research-lab/issues/10#issuecomment-7368894378) y [adquisición por hitos autorizada](https://github.com/AlejandroSilvaMendez/llm-research-lab/issues/11).

## Trabajo y resultados

El motor de datos v0.2 descargó y validó material real en CPU, sin costes de servicios. Se detuvo en el hito del 10 %. El corpus parcial contiene 6.430.216 tokens TRAIN BPE 8.192, con déficit de español y de varias celdas. Se consumieron 193.561.284 B conservadores adicionales. GEN-00 mantiene sus hashes. [Informe](../reports/g1.2-data-engine.md) · [Agregados](../reports/data/g1.2-results.json)

El catálogo, la caché, el libro y el snapshot parcial están en datasets/data-engine-v2/DATASET-0002-work/. El manifiesto lógico empieza por f0694f0e. Las asignaciones anteriores se preservaron al corregir alias de endpoints compartidos. La reconstrucción se validó sin red. El trabajador quedó detenido. [Guía del motor](../data-engine.md#data-engine-v02-para-dataset-0002)

## Pendiente de decisión

G1.2 no superó su puerta de cobertura, balance ni ciego. Acreditar un índice que excluya orígenes de benchmarks sin abrir ejemplos, cubrir celdas y resolver la eventual contingencia de 60 M. El alcance vigente sigue en 150 M. G1.3, G1.4a y entrenamiento siguen pendientes.

## Historial por fase

- [FASE 00 · Fundación](PHASE-00.md)
- [FASE 01 · Laboratorio AMD](PHASE-01.md)
- [FASE 02 · Data Engine](PHASE-02.md)
- [FASE 03 · Tokenizer Engine](PHASE-03.md)
- [FASE 04 · Model Engine](PHASE-04.md)
- [FASE 05 · Pretraining Engine](PHASE-05.md)
- [FASE 05.5 · Auditoría integral](PHASE-05.5.md)
- [FASE 06 · Preentrenamiento GEN-00](PHASE-06.md)
- [FASE 07 · Inferencia y evaluación](PHASE-07.md)
- [FASE 09 · Revisión y diseño de GEN-01](PHASE-09.md)
- [G1.1 · Piloto de datos](../reports/g1.1-data-pilot.md)
- [G1.1b · Viabilidad de DATASET-0002](../reports/g1.1b-data-viability.md)
- [G1.2 · Data Engine v0.2](../reports/g1.2-data-engine.md)
