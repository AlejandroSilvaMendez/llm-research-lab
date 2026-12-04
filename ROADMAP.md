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

La FASE 02 completó su ejecución con DATASET-0001 y recibió aprobación de dirección técnica para investigación local GEN-00, con limitaciones. FASE 03 recibió aprobación de dirección técnica para investigación local GEN-00. FASE 04 recibió aprobación de dirección técnica para GEN-00 experimental. FASE 05 completó sus pruebas bajo autorización del propietario y pasó a auditoría. La auditoría integral FASE 05.5, intercalada antes del primer entrenamiento real, corrigió los defectos comprobados y emitió un GO condicionado ([informe](docs/reports/phase-05.5-audit.md)). El propietario autorizó FASE 06, que completó la primera corrida real de GEN-00 ([informe](docs/reports/phase-06.md)). FASE 07 evaluó GEN-00 en el conjunto reservado y publicó sus primeras muestras ([informe](docs/reports/phase-07.md)). El propietario difirió FASE 08 conversacional, sin cancelarla, y adelantó FASE 09: la [revisión científica y propuesta de GEN-01](docs/reports/phase-09-gen01-design.md) fue [aprobada como diseño provisional](https://github.com/AlejandroSilvaMendez/llm-research-lab/issues/8#issuecomment-7367362921). G1.1 y G1.1b se completaron. El propietario autorizó G1.2 a 150 M de tokens y el motor se detuvo en el primero de sus hitos. La ejecución de las subfases siguientes requiere autorización del propietario. Las metas de tamaño y las puertas de escalado están en [generaciones](docs/12_generation_roadmap.md).

## GEN-01

| Subfase | Alcance | Puerta |
| --- | --- | --- |
| G1.1 | Piloto de datos bilingüe, CPU, máximo 5 GB de transferencia acumulada | [Informe y decisión](docs/reports/g1.1-data-pilot.md) |
| G1.1b | Viabilidad de fuentes y proyección por celda, CPU, con cargo dentro del mismo límite acumulado | [Dictamen y alternativa](docs/reports/g1.1b-data-viability.md) |
| G1.2 | Data Engine v0.2 y construcción incremental de DATASET-0002 | [Autorización a 150 M](https://github.com/AlejandroSilvaMendez/llm-research-lab/issues/11). Hito del 10 % incumplido. [Parcial y puerta pendiente](docs/reports/g1.2-data-engine.md) |
| G1.2r | Recuperación adaptativa de DATASET-0002, Wikipedia con procedencia verificada y ciego propio | NO-GO para G1.3. [Criterios](https://github.com/AlejandroSilvaMendez/llm-research-lab/issues/12) · [Informe y decisión](docs/reports/g1.2r-data-recovery.md) |
| G1.3 | Selección y verificación del tokenizador | Corpus autorizado y evidencia reproducible |
| G1.4a | Runner local y validación de independencia, primero con procesos simulados y CPU | Aprobación independiente y pruebas de cierre, fallos, exclusividad y recuperación |
| G1.4b | Arquitectura B y benchmark sintético GPU | G1.4a aceptada y GPU autorizada por separado |

**Requisito permanente de ejecución.** La adquisición, el entrenamiento y su supervisión deben ser locales, deterministas e independientes de Codex, Claude Code y cualquier agente de IA. G1.4a debe demostrar latido bidireccional, parada segura ante pérdida del supervisor o de controles obligatorios, presupuesto persistente con reserva y conciliación conservadora, identidad de corrida e intento y bloqueo exclusivo. Las decisiones científicas imprevistas exigen revisión humana tras la parada segura. El futuro Training Center empezará leyendo estado y evidencia locales. La activación de servicios, tareas persistentes, elevación o cambios de política requiere autorización específica.

El tope global provisional de 60 GB incluye el piloto acumulado, corpus y evaluación. El objetivo de adquisición vigente es 150 M (75 M por idioma). Los 250 M quedan como ampliación posterior. Los cambios de tamaño, mezcla y arquitectura requieren decisión separada y ciego operativo. [Cobertura y decisión](docs/reports/g1.2r-data-recovery.md)


## GEN-02

Decoder causal convencional de 111,7 M de parámetros e inicialización aleatoria. DATASET-0003 apunta a 1.000 M de tokens únicos TRAIN, con un primer hito de 500 M y equilibrio EN/ES. El benchmark sintético y la sonda de telemetría terminaron. El primer tramo de adquisición productiva está en ejecución. El hito de 500 M equilibrados necesita más fuentes verificadas no enciclopédicas. El entrenamiento con corpus requiere autorización separada. [Preparación y resultados](docs/reports/gen02-preparation.md)

Los escalones posteriores de 250 M, 500 M y 1 B requieren volver a medir VRAM, velocidad y viabilidad de los datos. La meta de 20 B depende de infraestructura futura y de la reinversión ligada a una aplicación especializada.
