# FASE 03 · Tokenizer Engine v0.1

**Criterios técnicos cumplidos.** El propietario autorizó FASE 03 y la dirección especificó el alcance en el [issue #2](https://github.com/AlejandroSilvaMendez/llm-research-lab/issues/2). Se selecciona byte-level BPE de **8.192 IDs totales** para GEN-00. La auditoría de dirección queda pendiente. FASE 04 espera autorización.

## Integridad y aislamiento

La auditoría comparó manifiesto, hash lógico, estadísticas, fuentes e inventario SHA-256 de DATASET-0001 con la línea base verificada de FASE 02. Se comprobaron 21 fragmentos de `train`, 2 de `validation` y 2 de `test`. El hash lógico se ancló al manifiesto aprobado y a los bytes de esos fragmentos. `test` solo se leyó como bytes opacos para integridad. Sus filas no se abrieron para ajuste, selección, comparación ni conteo.

Los tres entrenamientos consumieron exclusivamente los 31.380 documentos de `train`, en el mismo orden de fragmento y fila, con hash de orden `7cfc97f37fcbe0de8825cf6010e6045329306404f397915570e64d3f2deddb14`. No hay muestreo ni semilla aplicable al entrenador. Se usó Python 3.12.3, Tokenizers 0.23.3 y PyArrow 26.0.1, en CPU con cuatro hilos Rayon. El código ejecutado fue `3c0a342`, con árbol limpio. [Configuración](../../configs/tokenizer/gen00.json) · [Hash de corpus y resultados detallados](tokenizer/phase-03-results.json)

## Conteos reales

Cada celda muestra total y desglose español / inglés. Los conteos son tokens reales emitidos por cada artefacto, sin padding ni tokens de control.

| IDs | Train | Validation |
| ---: | --- | --- |
| 4.096 | 32.976.260 · 16.362.220 / 16.614.040 | 1.799.652 · 890.969 / 908.683 |
| 8.192 | 29.052.609 · 14.417.303 / 14.635.306 | 1.584.070 · 785.767 / 798.303 |
| 16.384 | 25.922.929 · 12.866.957 / 13.055.972 | 1.415.710 · 702.930 / 712.780 |

## Compresión en validation

En las columnas triples se muestra global / español / inglés. «IDs usados» cuenta IDs de contenido distintos en validation. Los 256 símbolos base están presentes para todos los candidatos y no hubo controles emitidos desde texto literal.

| IDs | Tokens/byte | Bytes/token | Tokens/palabra | Longitud p95 global | Ventanas globales de 512 | IDs usados |
| ---: | --- | --- | --- | ---: | ---: | ---: |
| 4.096 | 0,329 / 0,327 / 0,331 | 3,040 / 3,057 / 3,024 | 2,052 / 2,040 / 2,064 | 3.401 | 4.308 | 4.036 |
| 8.192 | 0,290 / 0,289 / 0,291 | 3,454 / 3,466 / 3,442 | 1,806 / 1,799 / 1,813 | 2.999 | 3.892 | 8.095 |
| 16.384 | 0,259 / 0,258 / 0,259 | 3,865 / 3,875 / 3,855 | 1,614 / 1,609 / 1,619 | 2.667 | 3.590 | 16.112 |

Español e inglés muestran mejoras con mayor vocabulario. El español de este corpus usa algo más de bytes por token en las tres configuraciones. Eso depende de textos UTF-8 y de la mezcla del corpus. Las ventanas cuentan el techo de longitud/512 por documento sin solapamiento. El JSON registra también cuantiles por idioma, ventanas de 256 y 1.024 y suma de longitudes al cuadrado como estimación de coste. No se midió atención ni se empaquetaron secuencias.

## Presupuesto y recursos

El embedding compartido y los logits son cálculos teóricos. Los logits se expresan para una secuencia de 512 posiciones en FP32.

| IDs | Parámetros d=128 / 192 / 256 | Logits FP32, MiB | Entrenamiento CPU, s | RSS máximo, MB | JSON, bytes |
| ---: | --- | ---: | ---: | ---: | ---: |
| 4.096 | 524.288 / 786.432 / 1.048.576 | 8 | 6,334 | 691,2 | 104.072 |
| 8.192 | 1.048.576 / 1.572.864 / 2.097.152 | 16 | 6,941 | 725,6 | 223.260 |
| 16.384 | 2.097.152 / 3.145.728 / 4.194.304 | 32 | 7,882 | 729,2 | 481.034 |

Con 8.192, validation usa **11,98 % menos tokens** que 4.096. Subir a 16.384 elimina **10,63 %** adicional y duplica el coste de embedding y el ancho de salida. Se eligió el punto intermedio para mantener margen dentro de 5–10 M de parámetros. [ADR 0003](../adr/0003-byte-bpe.md)

## Reproducibilidad y entrega

Los tres artefactos restauraron exactamente los 31.380 documentos train y los 1.606 validation cada uno. Pasaron 26 casos de pytest, incluidos controles de partición, literales reservados, UTF-8, casos vacíos y save/load. Pasaron Ruff y pip check. Una segunda corrida de 8.192 en proceso separado reprodujo orden, vocabulario, merges y JSON byte por byte. SHA-256 de `tokenizer.json` seleccionado `b87a13c52362d90ccb2d14744083c531458127a027c491e100ca9b6bc919c8c4`. La repetición duró 6,939 s con RSS 721,1 MB.

La ruta local es `artifacts/tokenizer/EXP-TOK-002/bpe-8192/`. `artifacts/tokenizer/selected.json` apunta a ese artefacto. El JSON publicado contiene únicamente metadatos, hashes y mediciones agregadas. Se comprobó que ROCm conserva la detección de la RX 9060 XT mediante HIP. La fase se limitó a entrenamiento y evaluación de tokenizadores. [CLI y contrato de integración](../tokenizer.md)
