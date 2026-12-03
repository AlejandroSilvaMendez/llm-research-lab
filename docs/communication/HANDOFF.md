# Entrega vigente a dirección técnica

3 de diciembre de 2026 · G1.2r · Codex · Base `3079cdd`. [Decisión técnica](https://github.com/AlejandroSilvaMendez/llm-research-lab/issues/11#issuecomment-7380841582) · [Issue #12](https://github.com/AlejandroSilvaMendez/llm-research-lab/issues/12)

## Trabajo y resultados

6.212.689 tokens TRAIN BPE 8.192, 3.106.345 EN y 3.106.344 ES. NO-GO para G1.3. Se admitieron 330 entradas nuevas de Wikipedia con evidencia por revisión. G1.2r cargó 1.468.928.284 B y la adquisición acumulada asciende a 1.662.489.568 B. Cero GPU y costes. [Informe](../reports/g1.2r-data-recovery.md) · [Agregados](../reports/data/g1.2r-results.json)

El trabajador terminó y dejó un manifiesto con SHA-256 lógico `ef4efdfdaea859284f7706070cae0df0d89a962e2976c3761b87a19b6bd95ce3`. Conservar el catálogo, los snapshots, las evidencias y el libro compartido en `datasets/data-engine-v2/DATASET-0002-work/`. La recuperación y su respaldo versionado están en `recovery/`. Se verificaron el parcial original, GEN-00 y la reconstrucción sin red. [Guía del motor](../data-engine.md)

## Pendiente de decisión

El hito del 10 % es el último registrado. El objetivo sigue siendo 150 M y los cambios de tamaño, mezcla y arquitectura requieren aprobación explícita. G1.3, G1.4a y el entrenamiento siguen pendientes. El informe incluye déficits por celda, cobertura de las particiones, motivos de cierre por ruta y un escenario cuantificado para revisión. El contenido reservado permanece sellado y cualquier benchmark externo exige origen independiente documentado.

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
- [G1.2r · Recuperación adaptativa](../reports/g1.2r-data-recovery.md)
