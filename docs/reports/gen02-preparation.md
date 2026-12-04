# Preparación de GEN-02

## Puerta de datos

DATASET-0003 apunta a 1.000 M de tokens únicos TRAIN con primer hito de 500 M y equilibrio entre inglés y español. El catálogo nuevo solo cuenta como inventario lo medido con un tokenizer fijado. Antes de congelar el corpus se debe aplicar el tokenizer candidato y volver a verificar balance, cobertura y deduplicación. Un hito de inventario no autoriza entrenamiento.

`scripts/data/gen02_intake.py` reutiliza el diario con reserva previa a cada descarga, el catálogo SQLite, la limpieza, los filtros de privacidad y benchmarks, el dedup por huella exacta y MinHash, y la asignación determinista por grupo. Admite shards HTTPS de JSONL comprimido con hash, bytes, revisión, licencia, enlace de evidencia, atribución y aprobación por origen. Limita tamaño de entrada y expansión. El bloqueo local, el cursor por shard y la validación del hash permiten reanudar desde un límite de documento. Prioriza el idioma deficitario y mantiene aisladas las huellas de los grupos reservados anteriores. La sonda local admitió 3.792 huellas protegidas sin materializar su texto.

El plan versionado está vacío y la precomprobación bloquea la adquisición hasta recibir un manifiesto y techo explícitos. Se verificaron en frío la negativa a descargar por defecto, el rechazo de licencias y esquemas no admitidos, el límite de expansión y la importación de exclusiones reales. Todavía falta medir la tasa de admisión y crecimiento del catálogo con shards reales. El inventario y la resolución de grupos conservan la implementación SQLite existente. Antes de ampliar a 1.000 M hay que medir tamaño de índices, latencia y disco temporal, y revisar particionado si el costo de reasignar grupos se vuelve dominante. Esta ruta no certifica ausencia de todo solapamiento semántico ni entre idiomas.

| Fuente candidata | Evidencia pública y condición de admisión |
| --- | --- |
| Wikimedia EN/ES | La ficha declara CC BY-SA 3.0 y GFDL. Solo revisar shards y revisiones fijados, con atribución, límites por dominio y exclusión de los grupos reservados. [Ficha Wikimedia](https://huggingface.co/datasets/wikimedia/wikipedia) |
| arXiv | Licencia por artículo. Revisar solo textos vinculados a una licencia compatible y a su versión exacta. El permiso de distribución de arXiv por sí solo no se admite. [Opciones de licencia](https://support.arxiv.org/help/license/index.html) |
| Project Gutenberg | La propia fuente diferencia el dominio público de EE. UU. de las obligaciones en otras jurisdicciones. Queda pendiente una revisión por obra y jurisdicción; ningún shard está aprobado. [Política de licencia](https://www.gutenberg.org/policy/license.html) |

Para aprobación, propongo un primer tramo de hasta **80 GB contabilizados** en el diario conservador, **200 GB de espacio de trabajo** y un mínimo de **100 GB libres**. El diario puede cargar hasta unos dos bytes por byte de cuerpo más margen de transporte, de modo que no se deben confundir estos 80 GB con 80 GB de texto útil. Por ese motivo, estos límites autorizables corresponden a un tramo sujeto a revisión por rendimiento y no garantizan 500 M tokens. Fijar cobertura y límites de concentración antes de aprobar la lista. El techo de transferencia para el corpus completo se recalcula al cerrar el primer tramo. Al 4 de diciembre el host tenía aproximadamente 803 GiB libres en C: y 905 GiB reportados por ext4 de WSL; gobierna la capacidad física menor.

Precomprobación desde el checkout WSL:

```bash
"$HOME/src/llm-research-lab/artifacts/.venv-data/bin/python" \
  scripts/data/gen02_intake.py configs/data/gen02-intake.json
```

## GEN-01 · acta del acceso único

El candidato definitivo de la corrida es el checkpoint 69.097, SHA-256 del estado `0707ba7bae8493410ec989271b6dea3566ae534e11fc56b1ecc7f39932959adf`. Se registró el protocolo `GEN01-BLIND-FINAL-v1` con hash `a097b81455faa795d7e72e78063e535384cf61aae3d0b6dd61c47c5aff494106` antes de abrir los textos. Fijaba ROCm BF16, bits por byte de los mismos documentos para GEN-00 y GEN-01, resultados EN/ES y remuestreo por grupo.

El acceso único se abrió y se interrumpió en el primer lote por una importación omitida en el evaluador. El recibo se conserva. No se obtuvo una métrica ciega ni se utilizó el contenido para elegir el modelo. La ejecución permanece cerrada y cualquier nuevo acceso requiere decisión de dirección técnica. El cierre experimental del preentrenamiento se mantiene.

## Benchmark de arquitectura

111.695.616 parámetros, contexto 512, vocabulario sintético de 16.384 IDs, misma semilla, AdamW y 8.192 tokens de entrada por actualización. Radeon RX 9060 XT y PyTorch 2.9.1 sobre ROCm 7.2.1. Los pesos de prueba nacieron aleatoriamente y no se usó corpus.

| Precisión | Microlote × acumulación | Tokens/s | Pico reservado |
| --- | ---: | ---: | ---: |
| BF16 | 2 × 8 | 8.942 | 3,16 GiB |
| BF16 | 4 × 4 | 9.135 | 4,32 GiB |
| BF16 | 8 × 2 | 9.479 | 6,36 GiB |
| FP32 | 4 × 4 | 1.964 | 4,61 GiB |

A igual lote, BF16 fue 4,65 veces más rápido. Se recomienda probar primero **8 × 2** con datos reales. En 90 s y 113 pasos sintéticos produjo **10.245 tokens/s**, **6,36 GiB reservados** y **62 °C** de máxima. El ensayo no demuestra estabilidad durante horas ni descarta que otro lote funcione mejor en el corpus.

| Tokens de entrada | Horas a ritmo sintético | Horas a 65–80 % del ritmo sintético |
| --- | ---: | ---: |
| 500 M | 13,6 | 17–21 |
| 1.000 M | 27,1 | 34–42 |
| 2.000 M | 54,2 | 68–84 |

La segunda columna es extrapolación del benchmark. La tercera es un supuesto de presupuesto que deja margen para corpus real, evaluaciones y guardados. Se requiere un tramo real pequeño autorizado para medir dichos costos.

El vigilante de Windows suministró muestras durante el benchmark. En una corrida sintética aparte se interrumpió la copia de telemetría que recibía el entrenador. El sensor principal quedó activo. El entrenador paró por `telemetry_unavailable` al caducar las muestras y guardó el checkpoint sintético 80, verificado por huella. El desencadenante original de la desaparición del muestreador en GEN-01 sigue sin identificarse.
