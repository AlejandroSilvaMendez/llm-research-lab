# Informe FASE 04 · Model Engine v0.1

2 de diciembre de 2026. Código experimental `239a5ac`, árbol limpio durante las corridas. Alcance del [issue #3](https://github.com/AlejandroSilvaMendez/llm-research-lab/issues/3). Resultados agregados y hashes de los artefactos locales en [phase-04-results.json](model/phase-04-results.json). [API y contrato](../model.md) · [ADR 0004](../adr/0004-decoder.md)

No se preentrenó ningún modelo, no se usaron pesos externos, no se leyó DATASET-0001 ni la partición test y no se instaló ninguna dependencia.

## Procedencia

Codex dejó cuatro archivos sin commit (`configs/model/gen00.json` y `src/llm_lab/model/{__init__,config,decoder}.py`) al agotar sus límites. El propietario autorizó recuperar el bloqueo abandonado. Los originales se archivaron en el laboratorio local antes de editar. Claude Code conservó el diseño, cambió la rotación RoPE para calcular en FP32, documentó el kernel de atención, normalizó finales de línea y estilo, y añadió el contrato con el tokenizador, las pruebas, los scripts y la documentación.

## Modelo

6.917.376 parámetros únicos entrenables, verificados por fórmula y código, con la tabla de embedding y salida como un mismo `Parameter`. SHA-256 de la configuración: `5d439beb8704bc13add5809ff74bd534e598b027394bf27be710e361879cd18d`.

## Pruebas CPU (EXP-MODEL-001)

86 casos de pytest superados (26 previos y 60 nuevos), Ruff y `pip check` en ambos entornos. Los nuevos cubren conteo y ligadura, formas, causalidad por prefijos y por gradiente, atención frente a una referencia manual, padding y filas solo PAD, RoPE frente a rotación compleja, invariancia a desplazamiento y límites, pérdida frente a referencia en FP64, contrato de entradas, gradientes finitos y no nulos en todos los parámetros, actualización AdamW, inicialización reproducible, `state_dict`, dtype, dropout, configuraciones inválidas, aislamiento respecto de datos y contrato con el tokenizador.

La integración con el artefacto real BPE 8.192 verificó el SHA-256 `b87a13c5…c8c4`, hizo round-trip de dos textos propios y un forward CPU sin entrenar (pérdida 9,013; ln 8192 = 9,011). La auditoría de aperturas de archivo no registró accesos a datos.

## Smoke HIP en RX 9060 XT (EXP-MODEL-002)

PyTorch 2.9.1 + ROCm 7.2.1, `gfx1200`. Lote sintético fijo `[4,128]`, 412 objetivos, 30 pasos AdamW (lr 1e-3, recorte 1,0).

| Medida | FP32 | BF16 autocast |
| --- | --- | --- |
| Diferencia máxima de logits frente a CPU FP32 | 2,4e-6 | 0,0145 (tolerancia 0,08) |
| Cambio en el pasado al alterar tokens futuros | 0 | 0 |
| Diferencia fila con PAD frente a fila sola | 1,2e-6 | 0,0156 |
| Pérdida paso 1 → 30 | 9,057 → 1,140 | 9,057 → 0,980 |
| Pico asignado / reservado | 387 / 428 MiB | 451 / 506 MiB |
| Ida y vuelta de `state_dict` | exacta | exacta |

Todos los gradientes fueron finitos, todos los tensores de parámetros cambiaron y la pérdida FP32 se calculó en FP32. La caída de pérdida muestra memorización de un lote aleatorio y no mide capacidad lingüística. La diferencia entre FP32 y BF16 al paso 30 no permite compararlos. FP16 no se ejecutó: BF16 fue estable y el issue lo dejaba opcional.

## Benchmark (EXP-MODEL-003)

IDs sintéticos sin PAD, 3 llamadas de calentamiento y 10 medidas por caso, sincronización GPU antes y después. “Paso” incluye forward, pérdida, backward, recorte y AdamW (`foreach=False`). Tokens/s son tokens de entrada sobre la mediana. Memoria en MiB, asignada / reservada, con límite de proceso de 4 GiB. Se midieron los 48 casos; la sesión de carga duró 39,5 s (límite autorizado 10 min). La primera llamada de cada caso se registra aparte en el JSON y llegó a 1,4 s.

### Forward (`inference_mode`)

| T | B | FP32 ms | FP32 ktok/s | FP32 MiB | BF16 ms | BF16 ktok/s | BF16 MiB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 128 | 1 | 3,98 | 32,2 | 107 / 120 | 3,85 | 33,3 | 118 / 128 |
| 128 | 4 | 7,31 | 70,0 | 119 / 138 | 3,87 | 132,2 | 125 / 134 |
| 128 | 8 | 13,49 | 75,9 | 136 / 160 | 4,44 | 230,8 | 134 / 154 |
| 256 | 1 | 5,03 | 50,9 | 111 / 124 | 3,75 | 68,2 | 120 / 128 |
| 256 | 4 | 14,33 | 71,5 | 137 / 160 | 4,98 | 205,8 | 134 / 152 |
| 256 | 8 | 26,99 | 75,9 | 171 / 228 | 7,51 | 272,7 | 153 / 204 |
| 512 | 1 | 8,56 | 59,8 | 120 / 138 | 4,83 | 105,9 | 125 / 134 |
| 512 | 4 | 30,22 | 67,8 | 171 / 244 | 11,27 | 181,7 | 166 / 222 |
| 512 | 8 | 60,95 | 67,2 | 239 / 346 | 22,23 | 184,3 | 218 / 296 |
| 1024 | 1 | 19,53 | 52,4 | 154 / 194 | 10,35 | 98,9 | 161 / 172 |
| 1024 | 4 | 79,84 | 51,3 | 285 / 428 | 41,51 | 98,7 | 295 / 314 |
| 1024 | 8 | 158,23 | 51,8 | 461 / 752 | 83,02 | 98,7 | 473 / 498 |

### Paso de entrenamiento completo

| T | B | FP32 ms | FP32 ktok/s | FP32 MiB | BF16 ms | BF16 ktok/s | BF16 MiB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 128 | 1 | 11,89 | 10,8 | 274 / 314 | 14,42 | 8,9 | 274 / 312 |
| 128 | 4 | 22,76 | 22,5 | 345 / 378 | 12,79 | 40,0 | 337 / 352 |
| 128 | 8 | 35,99 | 28,5 | 457 / 506 | 14,47 | 70,8 | 435 / 448 |
| 256 | 1 | 14,69 | 17,4 | 293 / 326 | 12,85 | 19,9 | 294 / 314 |
| 256 | 4 | 37,60 | 27,2 | 471 / 528 | 15,12 | 67,7 | 443 / 462 |
| 256 | 8 | 72,26 | 28,3 | 712 / 764 | 22,34 | 91,7 | 643 / 710 |
| 512 | 1 | 25,69 | 19,9 | 371 / 416 | 13,32 | 38,4 | 355 / 372 |
| 512 | 4 | 79,27 | 25,8 | 761 / 868 | 31,77 | 64,5 | 693 / 758 |
| 512 | 8 | 173,10 | 23,7 | 1288 / 1472 | 59,45 | 68,9 | 1135 / 1244 |
| 1024 | 1 | 49,07 | 20,9 | 554 / 616 | 28,31 | 36,2 | 516 / 574 |
| 1024 | 4 | 205,86 | 19,9 | 1475 / 1554 | 98,26 | 41,7 | 1326 / 1498 |
| 1024 | 8 | 458,77 | 17,9 | 2698 / 2854 | 191,36 | 42,8 | 2398 / 2722 |

Con contexto 512 y lote 8, BF16 procesó 2,9 veces más tokens por segundo que FP32 en el paso completo. Con lotes pequeños la ventaja se reduce o desaparece (T=128, B=1). 1024 se midió construyendo la misma red con tablas RoPE mayores; la configuración GEN-00 sigue en 512.

**Estimación, no medición:** a 68,9 ktok/s, recorrer una vez los 29.052.609 tokens de train costaría unos 7 minutos de cómputo puro. No incluye carga de datos, empaquetado, evaluación, checkpoints ni posibles reducciones térmicas.

## Telemetría

Muestreo de solo lectura desde Windows cada segundo mediante los datos de rendimiento del adaptador WDDM, sin elevación ni software nuevo.

| Fase | GPU media / máxima | Ventilador máximo |
| --- | --- | --- |
| Reposo previo | 39,9 / 40 °C | 0 rpm |
| Smoke | 41,1 / 42 °C | 0 rpm |
| Benchmark | 50,1 / 55 °C | 1.225 rpm |
| Después (unos 19 s) | 49,1 / 53 °C | 1.553 rpm |

La temperatura de CPU no se midió: no hay un sensor fiable sin software de terceros o elevación. La potencia devolvió 0 en todas las muestras y se considera no disponible. Se desconoce qué sensor de GPU (borde o punto caliente) expone esta consulta.

## Criterios del issue #3

| Criterio | Estado |
| --- | --- |
| Decoder propio, 5–10 M, configuración validada, API | Cumplido |
| Máscaras, fronteras y contrato multidocumento | Cumplido; empaquetado diferido |
| Pruebas CPU FP32 | Cumplido |
| Smoke HIP FP32 y BF16, 20–50 pasos | Cumplido (30) |
| Benchmark acotado con memoria y latencias | Cumplido, 48 de 48 casos |
| Temperaturas | Parcial: GPU medida, CPU bloqueada |
| Integración con tokenizador y reserva de test | Cumplido |
| ADR, documentación, informe y hashes | Cumplido |

## Limitaciones

- La carga fue corta. No hay evidencia térmica ni de estabilidad para corridas prolongadas.
- Una sola sesión de benchmark; la variabilidad entre sesiones no se midió.
- Los datos sintéticos no representan longitudes, padding ni coste de E/S reales.
- Sin caché de generación, empaquetado multidocumento ni checkpoints reanudables.
- La atención `MATH` escala en memoria con T².
- Dirección técnica no ha reejecutado ni auditado estos resultados.
