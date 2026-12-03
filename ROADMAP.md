# Hoja de ruta de fases

| Fase | Objetivo | Evidencia de salida |
| --- | --- | --- |
| 00 | Fundación | Git local, restricciones, ciencia, riesgos y generaciones |
| 01 | Laboratorio | WSL 2, runtime reproducible, prueba neuronal GPU y benchmarks |
| 02 | Data Engine mínimo | Corpus pequeño con procedencia, licencias y particiones |
| 03 | Tokenizador propio | Vocabulario versionado, evaluación bilingüe y round-trip |
| 04 | Transformer experimental | Arquitectura y pruebas de formas, causalidad y gradientes |
| 05 | Motor de entrenamiento | Reanudación de checkpoint y registro reproducible |
| 06 | Preentrenamiento GEN-00 | Corrida acotada con pesos propios y manifiesto |
| 07 | Evaluación e inferencia | Generación y métricas sobre conjunto reservado |
| 08 | Primer modelo conversacional | Postentrenamiento propio y evaluación diferenciada |
| 09 | Revisión científica | Decisión basada en evidencia sobre GEN-01 |

La FASE 02 completó su ejecución con DATASET-0001 y recibió aprobación de dirección técnica para investigación local GEN-00, con limitaciones. FASE 03 recibió aprobación de dirección técnica para investigación local GEN-00. FASE 04 recibió aprobación de dirección técnica para GEN-00 experimental. FASE 05 completó sus pruebas bajo autorización del propietario y pasó a auditoría. La auditoría integral FASE 05.5, intercalada antes del primer entrenamiento real, corrigió los defectos comprobados y emitió un GO condicionado ([informe](docs/reports/phase-05.5-audit.md)). El propietario autorizó FASE 06, que completó la primera corrida real de GEN-00 ([informe](docs/reports/phase-06.md)). FASE 07 evaluó GEN-00 en el conjunto reservado y publicó sus primeras muestras ([informe](docs/reports/phase-07.md)). El propietario difirió FASE 08 conversacional, sin cancelarla, y adelantó FASE 09: la [revisión científica y propuesta de GEN-01](docs/reports/phase-09-gen01-design.md) está pendiente de revisión. Ninguna subfase de GEN-01 está autorizada. Las metas de tamaño y las puertas de escalado están en [generaciones](docs/12_generation_roadmap.md).
