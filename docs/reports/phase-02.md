# Aceptación de FASE 02 · Data Engine v0.1

**Aprobada por dirección técnica para investigación local GEN-00, con limitaciones.** La revisión remota se basó en evidencia local reportada. [Decisión](https://github.com/AlejandroSilvaMendez/llm-research-lab/issues/1#issuecomment-7361687467) DATASET-0001 supera el mínimo de 100 MB de texto UTF-8 limpio, con trazabilidad por documento, controles de calidad y privacidad, dos idiomas equilibrados y conjuntos independientes. Se construyó con el checkout de Ubuntu sobre ext4 y el commit local original `34ba0cfc22fb83075ec70ed0ed820fe42a586a0a`. Su equivalente en la historia saneada es `4ff470a`. Se verificó una repetición lógica completa desde el commit de construcción.

## Implementación

Se crearon `src/llm_lab/data/`, `configs/data/`, `tests/test_data_engine.py`, la guía de la CLI, el informe de fuentes, la auditoría y el ADR 0002. Se actualizaron README, reglas de agentes, gobernanza, hoja de ruta, riesgos y CHANGELOG. Las interfaces cubren registro, adquisición acotada, normalización, verificación lingüística, filtros, deduplicación, particiones, almacenamiento, manifiesto, estadística y validación.

PyArrow 26.0.1 es la única nueva dependencia del motor y se instaló en `artifacts/.venv-data/` con Python 3.12.3. SQLite, HTTPS y hashing usan la biblioteca estándar. El entorno ROCm quedó en su venv original. El adaptador adquiere objetos HTTPS estáticos y lee Parquet en lotes, sin loaders remotos. Los documentos de prueba son fixtures de verificación. Ninguno alimenta el corpus real. [ADR 0002](../adr/0002-data-engine.md) · [CLI](../data-engine.md)

## Experimentos y recursos

| Experimento | Resultado | Transferencia de corpus | Tiempo de construcción | RSS máximo observado |
| --- | --- | ---: | ---: | ---: |
| EXP-DATA-001 | Pipeline offline, interrupción y reanudación, reproducción, manipulación de Parquet y fixtures de privacidad | 0 | 12 casos nuevos pasaron en 0,55 s | Sin medición específica |
| EXP-DATA-002 | 7.999.735 bytes limpios en 2.213 documentos | 395.053.516 bytes | 20,507 s | 124.370.944 bytes |
| EXP-DATA-003 | 109.999.554 bytes limpios en 34.718 documentos | 382.215.556 bytes nuevos, 777.269.072 acumulados | 101,351 s | 151.654.400 bytes |

El máximo medido con staging en la publicación final fue de 1.098.218.397 bytes. El área del motor ocupaba 831.626.754 bytes lógicos después de publicar. Se mantuvo por debajo del presupuesto de 5 GB y el plan de descargas del corpus por debajo de 2 GB. La medición HTTP cubre cuerpos de respuesta observados, con exclusión de cabeceras, TLS y demás sobrecarga de transporte. El wheel de PyArrow descargado fuera del corpus fue de aproximadamente 55 MB. El coste externo fue cero. La CPU procesó los datos y la GPU se comprobó después por separado.

La [auditoría del corpus](dataset-0001-audit.md) recoge procedencia, distribución, descarte, duplicados, inspección estratificada y sus límites. Los hashes binarios y el hash lógico están en el manifiesto de DATASET-0001.

## Validación y repositorio

Pasaron los 15 casos de pytest, Ruff, pip check, el piloto en Internet, las validaciones de los dos conjuntos, el recálculo de similitud en el corpus final y la reconstrucción limpia de su hash lógico. Se corrigió el formato de cinco líneas detectadas por Ruff durante la implementación. No fue necesario ejecutar entrenamiento de modelo en esta fase. La comprobación final de ROCm y PyTorch enumeró RX 9060 XT `gfx1200`, HIP `7.2.53211-e1a6bc5663` y dispositivo `cuda:0`. La utilidad opcional hipconfig continúa ausente.

Corpus y tarjeta en `~/src/llm-research-lab/datasets/data-engine/DATASET-0001/` dentro de Ubuntu 24.04.5. Los tres experimentos conservan sus resultados en `artifacts/data-engine/`. El historial y los informes se versionan en Git, con Ubuntu como checkout canónico y Windows como copia local de solo consulta y fast-forward. Los datos, las cachés y la evidencia cruda quedan excluidos de Git.

## Preparación para FASE 03

La interfaz documentada lee documentos completos por fragmento, con filtros de idioma, proyección y muestreo reproducible. Para ajustar el tokenizador se deberá usar `train` exclusivamente. Quedan por decidir vocabulario y algoritmo y por medir tokens reales, cobertura bilingüe y round-trip. Antes de entrenamientos prolongados GEN-00 se requieren telemetría térmica utilizable y un benchmark con el Transformer futuro. FASE 03 requiere autorización explícita.
