# Estado de llm-research-lab

Actualizado el 4 de diciembre de 2026. GEN-01 experimental tiene 20.453.760 parámetros, BPE de 16.384 IDs y un corpus DATASET-0002 de 98.399.827 tokens TRAIN equilibrados. La recuperación a 0,00002 terminó con un checkpoint válido tras perder telemetría, con 432.606.618 tokens de entrada y 4,3803 épocas.

El paso 69.097 quedó congelado como candidato definitivo. Logró 3,43189 nats en VALIDATION completa, frente a 3,53788 en la primera época. El paso terminal 69.643 es estadísticamente equivalente en esa medición. Dirección técnica aprobó el cierre experimental. El acceso ciego se interrumpió sin métricas y su recibo quedó preservado. GEN-02 completó el piloto sintético y el piloto real de DATASET-0003. DATASET-0003 reanudó la adquisición con el segundo tramo autorizado, el mismo catálogo y un único trabajador local mantenido por Windows. [Tramo 2](docs/reports/gen02-data-tranche-02.md). El [tramo 3 en español](docs/reports/gen02-data-tranche-03.md) está preparado para aprobación. [Tramo 1](docs/reports/gen02-data-tranche-01.md) [Evaluación y telemetría G1.7](docs/reports/g1.7-gen01-review.md) · [Propuesta GEN-02](docs/reports/g1.7-gen02-proposal.md)

El [issue #14](https://github.com/AlejandroSilvaMendez/llm-research-lab/issues/14) tiene una [integración en pruebas](docs/reports/gen02-issue14-integration.md). El trabajador operativo conserva su checkout y el preentrenamiento prolongado sigue sin aprobarse.

## Visión y objetivos

Construir un modelo de lenguaje general con pesos inicializados desde cero, datos trazables y evaluación reproducible. GEN-00 es el primer objetivo. Dirección técnica [aprobó FASE 04](https://github.com/AlejandroSilvaMendez/llm-research-lab/issues/3#issuecomment-7363402557) para GEN-00 experimental. FASE 05 cumple sus criterios técnicos con límites declarados. La auditoría independiente FASE 05.5 corrigió 7 defectos de gravedad alta o media y emitió un **GO condicionado** para el preentrenamiento ([auditoría](docs/reports/phase-05.5-audit.md)). Con autorización del propietario, FASE 06 completó el primer preentrenamiento real: 6.000 pasos y validation de 9,042 a 3,445 nats por objetivo. [Informe de FASE 06](docs/reports/phase-06.md). FASE 07 midió GEN-00 en test (3,450 nats) y generó sus primeras muestras: generaliza la distribución del corpus, pero no produce texto útil. [Informe de FASE 07](docs/reports/phase-07.md). El propietario difirió FASE 08 y adelantó FASE 09, que propone GEN-01 (46,9 M de parámetros y 250 M de tokens bilingües) sin implementarlo. [Propuesta](docs/reports/phase-09-gen01-design.md)

| Fase | Estado |
| --- | --- |
| 00 · Fundación | Aprobada por dirección técnica |
| 01 · Laboratorio computacional | Aprobada por dirección técnica |
| 02 · Data Engine | Aprobada por dirección técnica para investigación local GEN-00, con limitaciones |
| 03 · Tokenizador propio | Aprobada por dirección técnica para investigación local GEN-00 ([decisión](https://github.com/AlejandroSilvaMendez/llm-research-lab/issues/2#issuecomment-7362252814)) |
| 04 · Transformer experimental | Aprobada por dirección técnica para GEN-00 experimental ([decisión](https://github.com/AlejandroSilvaMendez/llm-research-lab/issues/3#issuecomment-7363402557)) |
| 05 · Motor de entrenamiento | Criterios técnicos cumplidos; aceptada para auditoría ([issue #4](https://github.com/AlejandroSilvaMendez/llm-research-lab/issues/4)) |
| 05.5 · Auditoría integral | Aprobada por dirección técnica con GO condicionado ([issue #5](https://github.com/AlejandroSilvaMendez/llm-research-lab/issues/5)) |
| 06 · Preentrenamiento GEN-00 | Aprobada por dirección técnica para GEN-00 experimental ([issue #6](https://github.com/AlejandroSilvaMendez/llm-research-lab/issues/6)) |
| 07 · Evaluación e inferencia | Aprobada como evaluación de GEN-00 experimental ([issue #7](https://github.com/AlejandroSilvaMendez/llm-research-lab/issues/7)) |
| 08 · Modelo conversacional | Diferida por el propietario |
| 09 · Revisión científica y diseño GEN-01 | [Aprobada como diseño provisional](https://github.com/AlejandroSilvaMendez/llm-research-lab/issues/8#issuecomment-7367362921) |
| G1.1 · Piloto de datos GEN-01 | [Aceptado por dirección técnica](https://github.com/AlejandroSilvaMendez/llm-research-lab/issues/9#issuecomment-7367944150) como piloto. G1.2 requiere cerrar déficits de cobertura. [Informe](docs/reports/g1.1-data-pilot.md) |
| G1.1b · Viabilidad de DATASET-0002 | [Aceptada por dirección técnica](https://github.com/AlejandroSilvaMendez/llm-research-lab/issues/10#issuecomment-7368894378) y GO condicionado para G1.2 a 150 M, con hitos. [Informe](docs/reports/g1.1b-data-viability.md) |
| G1.2 · Data Engine v0.2 | Implementada y ejecutada en CPU. Hito del 10 % incumplido. Parcial verificado de 6.430.216 tokens TRAIN BPE 8.192 y NO-GO para G1.3. [Informe](docs/reports/g1.2-data-engine.md) · [Issue #11](https://github.com/AlejandroSilvaMendez/llm-research-lab/issues/11) |
| G1.2r · Recuperación adaptativa | Ejecutada en CPU. 6.212.689 tokens TRAIN BPE 8.192, 3.106.345 EN y 3.106.344 ES. NO-GO para G1.3. [Informe](docs/reports/g1.2r-data-recovery.md) · [Issue #12](https://github.com/AlejandroSilvaMendez/llm-research-lab/issues/12) |

La auditoría contrastó remotamente documentación, código y métricas publicadas. Las pruebas y la reconstrucción se ejecutaron en el laboratorio local. Dirección técnica no las reejecutó de forma independiente.

El tokenizador de FASE 03 se ejecutó con el código 3c0a342. Se eligió byte-level BPE de 8.192 IDs. [Informe técnico](docs/reports/phase-03.md) · [ADR 0003](docs/adr/0003-byte-bpe.md)

El propietario autorizó continuar y completar FASE 04 ([issue #3](https://github.com/AlejandroSilvaMendez/llm-research-lab/issues/3)). Codex la inició y Claude Code la completó tras recuperar el bloqueo con autorización. El decoder GEN-00 tiene 6.917.376 parámetros únicos, código experimental 239a5ac. [Informe](docs/reports/phase-04.md) · [ADR 0004](docs/adr/0004-decoder.md) · [API](docs/model.md)

El propietario autorizó FASE 05 ([issue #4](https://github.com/AlejandroSilvaMendez/llm-research-lab/issues/4)). El Pretraining Engine v0.1 prepara una caché de tokens, entrena en un proceso local propio, se detiene de forma segura y reanuda desde checkpoint. No se actualizó ningún peso con el corpus. [Informe](docs/reports/phase-05.md) · [ADR 0005](docs/adr/0005-training-engine.md) · [Guía](docs/training.md)

## Laboratorio y arquitectura

Windows 11 Pro con Ubuntu 24.04.5 sobre WSL 2. El checkout de desarrollo y entrenamiento vive en ext4 de Ubuntu. Hardware validado: Ryzen 7 7800X3D, 32 GiB de RAM, SSD de 1 TB y Radeon RX 9060 XT de 16 GB nominales. [Inventario](docs/05_hardware_inventory.md) · [Sincronización](docs/communication/SYNC.md)

Python 3.12.3, PyTorch AMD 2.9.1, ROCm 7.2.1 y ROCDXG 1.2.0 en el entorno GPU. El Data Engine v0.1 usa HTTPS, SQLite, SHA-256 y PyArrow 26.0.1 en un entorno separado. Incluye adquisición de fuentes fijadas, filtros de privacidad y calidad, deduplicación y almacenamiento Parquet. La lectura de documentos admite proyección y selección de idioma. [Entorno](docs/06_environment_strategy.md) · [Arquitectura](docs/03_system_architecture.md) · [ADR de datos](docs/adr/0002-data-engine.md)

Codex y Claude Code comparten las instrucciones canónicas, el checkout WSL y los entornos validados. El trabajo alternado usa un responsable y un bloqueo de escritura por checkout. [Protocolo de relevo](docs/communication/AGENT_HANDOFF.md)

## Evidencia verificada

- En FASE 01, 24 pasos de AdamW en la Radeon redujeron la pérdida FP32 de 1,327543 a 0,002540. Pasaron FP16 y BF16 mixtas, 4 casos de benchmark CPU y 12 de GPU. [Informe AMD](docs/reports/phase-01-resume.md)
- En FASE 02, DATASET-0001 alcanzó 109.999.554 bytes UTF-8 y 34.718 documentos. El balance de bytes fue prácticamente 50/50 entre inglés y español. La reconstrucción coincidió en hash lógico y particiones. Pasaron 15 pruebas, Ruff y pip check. [Informe](docs/reports/phase-02.md) · [Auditoría](docs/reports/dataset-0001-audit.md) · [Resumen del manifiesto](docs/reports/data/dataset-0001.manifest.json)
- En FASE 03, los tres BPE hicieron round-trip íntegro en train y validation. El de 8.192 emitió 29.052.609 tokens train y 1.584.070 validation. Una segunda corrida reprodujo su JSON. En esa fase, test permaneció reservado. FASE 07 lo consumió para GEN-00. [Resultados agregados](docs/reports/tokenizer/phase-03-results.json)
- En FASE 04 pasaron 86 pruebas CPU, Ruff y pip check. La Radeon superó paridad, causalidad, padding y 30 pasos AdamW sintéticos en FP32 y BF16, y 48 casos de benchmark en 39,5 s de carga. A contexto 512 y lote 8, el paso completo alcanzó 23,7 ktok/s en FP32 y 68,9 ktok/s en BF16, con 1,2 a 1,4 GiB reservados. GPU máxima 55 °C. [Resultados](docs/reports/model/phase-04-results.json)
- En FASE 05 pasaron 138 pruebas, Ruff y pip check. La caché real cubre 29.083.989 transiciones train y 1.585.676 validation sin abrir test. La reanudación fue idéntica bit a bit en CPU FP32 y en dos corridas GPU cortas. El dry-run real midió 4,0 % de padding y 169 ktok/s de forward sin actualizar pesos; el paso de entrenamiento sintético alcanzó 71 ktok/s. GPU máxima 59 °C en cargas cortas. [Resultados](docs/reports/training/phase-05-results.json)
- En FASE 05.5, 11 sondas sobre `3a42899` reprodujeron 10 defectos; tras las correcciones no se reproduce ninguno. Pasaron 164 pruebas, Ruff y pip check. La reanudación sigue idéntica bit a bit en CPU FP32 y GPU BF16 con las mismas pérdidas que FASE 05. El muestreador independiente sobrevivió al shell del agente y su parada detuvo una corrida GPU con checkpoint. Corpus, tokenizador y caché real se verificaron de forma independiente; las referencias de conteo en validation son 7,399 (unigrama) y 5,585 (bigrama) nats. [Informe](docs/reports/phase-05.5-audit.md) · [Resultados](docs/reports/audit/phase-05.5-results.json)
- En FASE 06, EXP-PRETRAIN-001 entrenó 76,9 M de tokens de entrada (2,64 épocas). Validation completa: 3,445 nats, perplejidad 31,35, frente a 7,399 (unigrama) y 5,585 (bigrama). Unos 70 ktok/s, 2,97 GiB reservados, GPU máxima 61 °C y 24,4 minutos de carga GPU. 173 pruebas, Ruff y pip check. Test sin abrir. [Resultados](docs/reports/training/phase-06-results.json)
- En FASE 07, con protocolo congelado en `4d63943`: test 3,450 nats (perplejidad 31,49; EN 3,534, ES 3,364) frente a validation 3,445, unigrama 7,399 y bigrama 5,583. 32 salidas publicadas sin selección: bucles en greedy y texto sin sentido o falso en muestreo. Hechos simples: 2/20 generando y 11/20 eligiendo entre cuatro. Inferencia CPU de 40 a 190 tok/s. 203 pruebas. [Resultados](docs/reports/evaluation/phase-07-results.json)
- Se conservan los detalles y métricas resumidas en el [índice experimental](experiments/INDEX.md). Las fuentes completas, logs y resultados pesados se conservan en el laboratorio.

## Condiciones para la siguiente fase

- El objetivo de ampliación del corpus sigue en 150 M. La evaluación sobre VALIDATION completa está terminada. El cierre está aprobado. No se repetirá el acceso ciego sin una nueva decisión. [Preparación GEN-02](docs/reports/gen02-preparation.md) Cualquier entrenamiento adicional y el inicio de GEN-02 requieren aprobación explícita. [Informe](docs/reports/g1.2r-data-recovery.md) · [Hoja de ruta](ROADMAP.md#gen-01). FASE 08 sigue diferida.
- GEN-00 queda congelado como referencia: [inventario de hashes](docs/reports/design/gen00-baseline.json). Su test está consumido.
- El corpus, la caché de tokens y los checkpoints permanecen privados y locales. Wikipedia 2023 es la única fuente de DATASET-0001. DATASET-0002 registra sus fuentes y licencias por documento. Los filtros lingüísticos y de privacidad son heurísticos y el sketch monolingüe de 24 hashes puede omitir paráfrasis y equivalencias multilingües. La licencia CC BY-SA 3.0 es la declarada por el derivado y la atribución se conserva por artículo. Revisar los derechos aplicables al corpus y a los pesos antes de cualquier distribución o comercialización. [Gobernanza](docs/07_data_governance.md) · [Riesgos](docs/10_risk_register.md) · [Entrega vigente](docs/communication/HANDOFF.md)
