# Informe FASE 05 · Pretraining Engine v0.1

2 de diciembre de 2026. Base `2fb55d9`. Motor en `c997037`, validación de reanudación CPU y GPU en `5cf6a28`. Alcance del [issue #4](https://github.com/AlejandroSilvaMendez/llm-research-lab/issues/4), tras la [aprobación de FASE 04](https://github.com/AlejandroSilvaMendez/llm-research-lab/issues/3#issuecomment-7363402557). Responsable: Claude Code. [Resultados agregados](training/phase-05-results.json) · [Guía](../training.md) · [ADR 0005](../adr/0005-training-engine.md)

**No hubo preentrenamiento real.** Ningún peso se actualizó con tokens del corpus. Test no se abrió ni se tokenizó. No hubo pesos externos, fuentes nuevas, gastos, dependencias nuevas, cambios de ROCm ni tareas recurrentes.

## Criterios de aceptación

| Criterio del issue #4 | Estado | Evidencia |
| --- | --- | --- |
| Caché local reproducible de train y validation, test sin abrir | Cumplido | EXP-TRAIN-001 |
| Fragmentos sin cruces, cobertura exhaustiva, padding medido | Cumplido | Pruebas y EXP-TRAIN-005 |
| Motor, acumulación ponderada, calendario, paradas seguras | Cumplido | Pruebas |
| Checkpoints atómicos, verificables y compatibles | Cumplido | Pruebas |
| CLI prepare, start, status, stop, resume, evaluate | Cumplido, además de pause, unpause y dry-run | [Guía](../training.md) |
| Reanudación CPU FP32 frente a continua | Cumplido, igualdad bit a bit | EXP-TRAIN-002 |
| Smoke HIP FP32 y BF16 con reanudación | Cumplido | EXP-TRAIN-003 |
| Proceso independiente, parada y recuperación | Cumplido con límites declarados | EXP-TRAIN-004 |
| Control de memoria, disco, tiempo y temperatura de GPU | Cumplido. CPU sin medir. Prueba térmica gradual pendiente antes de la corrida larga | Pruebas y telemetría |
| Dry-run real sin actualizar pesos y propuesta para FASE 06 | Cumplido | EXP-TRAIN-005 y 006 |

## Pruebas

138 casos de pytest superados (86 previos y 52 nuevos), Ruff limpio y `pip check` limpio en ambos entornos. HIP sigue disponible con PyTorch 2.9.1+rocm7.2.1. Los casos nuevos cubren límites exactos y fragmentos cortos, cobertura de transiciones, padding, aislamiento de splits, planes reproducibles y cursor entre épocas, equivalencia de acumulación con objetivos distintos, calendario, grupos de decay, reanudación CPU con dropout a través de un cambio de época, rechazo de configuración y caché incompatibles, checkpoints dañados o incompletos, fallo de escritura, gradiente no finito, disco bajo, temperatura alta o telemetría caducada, autorización de corpus y un proceso desacoplado con pausa, parada, SIGTERM, SIGKILL, reanudación y evaluación.

## Caché real (EXP-TRAIN-001)

| Medida | Train | Validation |
| --- | --- | --- |
| Documentos | 31.380 (en 15.736, es 15.644) | 1.606 (en 780, es 826) |
| Tokens de contenido | 29.052.609 | 1.584.070 |
| IDs almacenados con BOS y EOS | 29.115.369 | 1.587.282 |
| Transiciones | 29.083.989 | 1.585.676 |
| Fragmentos de contexto 512 (completos) | 72.775 (41.446) | 3.899 (2.295) |

Los tokens de contenido coinciden con FASE 03 y el hash del orden de entrenamiento (`7cfc97f3…cb14`) con el del tokenizador. La caché ocupa 59 MB. Dos construcciones dieron splits idénticos. Cada una tardó unos 10 s según el contador interno (`/usr/bin/time` registró 8,73 s en la primera) con un máximo de unos 195 MB de RAM. El gancho de auditoría contó cero archivos reservados abiertos. Hash lógico del corpus `b8c163ca…7798` y tokenizador `b87a13c5…c8c4`.

## Reanudación (EXP-TRAIN-002 y 003)

Cada tramo es un proceso CLI distinto y los datos son documentos sintéticos.

| Medida | CPU FP32 | GPU FP32 | GPU BF16 |
| --- | --- | --- | --- |
| Pasos (interrupción) | 6 (3) | 40 (20) | 40 (20) |
| Microlote × acumulación | 2 × 2 | 8 × 2 | 8 × 2 |
| Diferencia máxima en modelo, optimizador, calendario, cursor, RNG y pérdida | 0 | 0 | 0 |
| Pérdida primer → último paso | 9,062 → 8,634 | 9,067 → 8,226 | 9,067 → 8,257 |
| Paso mediano | 0,237 s | 0,190 s | 0,071 s |
| Reservado en GPU | — | 1,77 GB | 1,64 GB |
| Temperatura máxima de GPU | — | 47 °C | 50 °C |

La igualdad en CPU es un requisito de la prueba. La igualdad en GPU se observó en estas dos corridas cortas y no demuestra determinismo general de HIP. La bajada de pérdida sobre fixtures no mide capacidad lingüística. Un checkpoint de GEN-00 con AdamW ocupa 83 MB y se guardó en 0,04–0,26 s en estas corridas.

## Proceso desacoplado y paradas (EXP-TRAIN-004)

Una corrida BF16 sintética lanzada con `--detach` siguió activa tras cerrar el shell. Desde shells nuevos se observó y se detuvo con `stop` (paso 1), se reanudó y se detuvo con SIGTERM (paso 2), se reanudó y terminó sola por `max_seconds` (paso 787, 2.972.788 tokens de entrada). La evaluación del checkpoint 787 dio pérdida 0,691 sobre el fixture de validación.

Después se reanudó y se detuvo el muestreador de temperatura. Unos 30 s tras la última muestra la corrida terminó con `telemetry_unavailable` en el paso 1.273 y dejó un checkpoint. La pausa, SIGKILL y la recuperación se comprobaron en las pruebas CPU.

## Dry-run con la caché real (EXP-TRAIN-005)

Lectura de una época completa y forward BF16 sin gradientes. Los pesos permanecieron iguales y hubo cero actualizaciones.

| Microlote | Padding sin agrupar | Padding con grupos de 64 | Lectura y collate de la época | Forward, ktok/s (100 lotes) | Reservado |
| --- | --- | --- | --- | --- | --- |
| 8 | 21,7 % | 4,0 % | 0,19 s | 153 | 0,73 GB |
| 16 | 21,7 % | 4,1 % | 0,15 s | 169 | 1,27 GB |
| 32 | 21,7 % | 4,0 % | 0,14 s | 164 | 2,34 GB |

Una época tiene 29.156.764 tokens de entrada y 29.083.989 objetivos, con 0,957 objetivos por posición al agrupar. La lectura es del orden del 0,2 % del tiempo de forward. La caché de 59 MB cabe en la caché de páginas, así que no se midió lectura en frío. La validación completa sin entrenar dio pérdida 9,042 (perplejidad 8.450; ln 8192 = 9,011) sobre 1.585.676 objetivos en 9,1 s.

## Calibración sintética del paso de entrenamiento (EXP-TRAIN-006)

30 pasos por variante sobre documentos sintéticos largos, 32 fragmentos por paso; se miden los 22 posteriores al arranque.

| Microlote × acumulación | ktok/s de entrada | Paso mediano | Padding | Reservado | GPU máx. |
| --- | --- | --- | --- | --- | --- |
| 8 × 4 | 69,6 | 0,181 s | 5,3 % | 1,62 GB | 56 °C |
| 16 × 2 | 71,0 | 0,164 s | 6,5 % | 2,99 GB | 55 °C |
| 32 × 1 | 68,1 | 0,235 s | 12,1 % | 5,31 GB | 56 °C |

## Propuesta para FASE 06

[`gen00-pretrain.json`](../../configs/train/gen00-pretrain.json): BF16, 16 × 2, 6.000 pasos. Son unas 2.274,5 actualizaciones por época, 2,64 épocas y unos 77 millones de tokens de entrada. **Estimación**: unos 18 minutos de cómputo de entrenamiento al ritmo sintético, más del orden de 1–2 minutos de evaluaciones y checkpoints. El entrenamiento real de extremo a extremo no se ha medido. LR, calentamiento y duración no tienen evidencia de calidad.

Antes de la corrida larga: autorización de FASE 06; decidir cómo se mantiene el muestreador de GPU; prueba térmica gradual (por ejemplo 2, 5 y 10 minutos reanudando entre tramos); calibrar rendimiento y pérdida en los primeros cientos de pasos; evitar la suspensión del equipo durante la corrida.

## Tiempo de GPU y temperatura

La carga de validación de la fase quedó por debajo de 10 minutos: las ventanas de pared de las corridas HIP suman unos 4 minutos, incluidos arranques de proceso. La telemetría registró 354 muestras entre 38 y 59 °C (mediana 49 °C), con ventilador hasta 2.318 rpm. Son cargas de alrededor de un minuto o menos y no representan el comportamiento térmico sostenido. La potencia no está disponible en este sensor y la temperatura de CPU no se midió.

## Incidencias

- `powershell.exe` invocado desde un proceso WSL desacoplado se quedó sin responder. El motor pasó a leer un CSV. La política de ejecución de PowerShell no se cambió ni se eludió.
- El muestreador admitía como máximo 900 s, insuficiente para la corrida propuesta. Se amplió a 21.600 s y se comprobó que acepta ese valor y se detiene con el archivo de parada.
- El intérprete de datos no tiene NumPy; el escritor de la caché usa la biblioteca estándar.

## Limitaciones

- La independencia del proceso cubre el cierre del shell. El apagado de WSL, su apagado por inactividad, la suspensión y el reinicio no están cubiertos, y otros procesos `wsl.exe` mantenían viva la distribución durante la prueba.
- El muestreador vive en Windows y hoy lo lanza el agente. Si termina, la corrida se detiene de forma segura.
- Los fragmentos posteriores al primero de un documento largo no ven el texto anterior al corte.
- La reanudación exige la misma configuración de trayectoria, caché, tipo de dispositivo y versiones de PyTorch y NumPy.
- Pausar conserva memoria de GPU y bloqueos; suspender el proceso no crea un checkpoint.
- Los checkpoints, la caché, los logs y la telemetría permanecen en el laboratorio local. Sus hashes están en el resumen agregado.
- Dirección técnica no ha auditado esta entrega. FASE 06 requiere autorización nueva.
