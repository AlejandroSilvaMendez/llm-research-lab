# Informe FASE 05.5 · Auditoría integral independiente de GEN-00

3 de diciembre de 2026. Auditor: Claude Code (Claude Opus, sesión nueva distinta de la implementadora de FASE 05). Base `3a42899`. Alcance del [issue #5](https://github.com/AlejandroSilvaMendez/llm-research-lab/issues/5), autorizado por el propietario; hallazgos previos de dirección técnica en el [issue #4](https://github.com/AlejandroSilvaMendez/llm-research-lab/issues/4). [Resultados agregados](audit/phase-05.5-results.json) · [ADR 0006](../adr/0006-audit-hardening.md) · [Guía](../training.md)

**Dictamen: GO condicionado** para iniciar el preentrenamiento de GEN-00, sujeto a la autorización explícita de FASE 06 por el propietario y al protocolo de calibración y prueba térmica de este informe. Esta auditoría no autoriza el entrenamiento.

No hubo entrenamiento con el corpus real ni apertura de filas de test, pesos externos, descargas, compras, dependencias nuevas, cambios de ROCm, servicios ni tareas recurrentes. Test solo se comprobó por SHA-256 de archivos opacos.

## Método

1. Lectura crítica de documentación, ADR, issues #1–#5 y del código completo de `data`, `tokenizer`, `model` y `train`, más los scripts de Windows.
2. Un [script de reproducción](../../scripts/audit/reproduce_phase055.py) con 11 sondas que usan solo interfaces existentes en `3a42899`. Se ejecutó sobre el código original (10 defectos reproducidos) y tras las correcciones (0 reproducidos).
3. Correcciones acotadas con 26 pruebas nuevas. Las pruebas existentes no se debilitaron.
4. Verificación independiente, de solo lectura, del corpus, el tokenizador y la caché real con un [segundo script](../../scripts/audit/verify_data_phase055.py).
5. Revalidación de la reanudación en CPU y GPU y prueba de extremo a extremo del muestreador independiente con datos sintéticos.

## Hallazgos por gravedad

Gravedad según impacto real sobre integridad de datos, trayectoria, seguridad térmica o reproducibilidad. Todos los defectos comprobados quedan corregidos.

| ID | Gravedad | Componente | Defecto comprobado | Evidencia (antes → después) | Corrección |
| --- | --- | --- | --- | --- | --- |
| A-01 | Alta | `train/engine.py` `save` | Un estado con pesos u optimizador no finitos se guardaba como checkpoint íntegro. Al reanudar se elegía ese checkpoint, el más reciente válido, y la corrida abortaba en bucle sin recuperación automática | F04: `step-000000002` con NaN pasaba `verify` → se rechaza con `non_finite_state` | Comprobación de finitud de pesos y estado de AdamW antes de guardar y al restaurar |
| A-02 | Alta | `train/control.py` `Thermal` | Una lectura `nan` o `0.0` contaba como fresca y segura (`nan >= 80` es falso). WDDM devuelve 0 cuando el sensor no está disponible, así que un fallo del sensor desactivaba la protección térmica en silencio | F01/F02: `(None, nan)` y `(None, 0.0)` → `telemetry_unavailable` | La muestra más reciente decide; no finita o inferior a 5 °C es telemetría ausente. Cualquier lectura finita en el límite o por encima detiene. El muestreador deja de escribir lecturas 0 |
| M-01 | Media | `Thermal.latest` | Un error de E/S al leer el CSV escapaba como `OSError`: la corrida terminaba `failed` sin checkpoint final y perdía hasta 250 pasos | F03: `OSError` → `telemetry_unavailable` y parada con checkpoint | Los errores de lectura cuentan como telemetría ausente |
| M-02 | Media | `engine.evaluate` | La evaluación interna no comprobaba temperatura, señales ni petición de parada entre lotes | F05: evaluación completada con la GPU a 95 °C → interrumpida, checkpoint y `thermal_limit` | Guarda antes de cada lote; la interrupción guarda checkpoint con los pesos intactos |
| M-03 | Media | `train/__main__.py` `evaluate` | La evaluación independiente no tomaba el bloqueo de la corrida ni el de cómputo ni leía telemetría; podía cargar la GPU junto a un entrenamiento activo | F06: salida 0 con `run.lock` tomado → salida 1 | Bloqueo de corrida, bloqueo de cómputo en GPU, `--telemetry` y guarda térmica |
| M-04 | Media | `train/cache.py` `build_corpus` | El gancho de auditoría que debía impedir abrir Parquet de test no ve las aperturas de PyArrow (C++). La cifra `held_out_files_opened: 0` no demostraba nada. El aislamiento real dependía de que el código solo recorre train y validation, lo que sí se cumple | F10: una lectura de test inyectada pasó sin bloqueo → `PermissionError` | El lector de almacenamiento queda envuelto durante la construcción; el gancho se conserva para aperturas de Python |
| M-05 | Media | `train/cache.py` | La caché se publicaba con `COMPLETE` antes de comprobar el número de documentos y el orden de train. Un fallo dejaba una caché inválida pero verificable | F11: caché publicada tras el error → no se publica | Validación sobre la caché en preparación, antes del renombrado |
| B-01 | Baja | `engine.fingerprint` | La compatibilidad de checkpoints ignoraba el código: una reanudación tras cambiar el decoder o el motor se aceptaba | F07: sin clave `code` → SHA-256 de 5 fuentes de trayectoria | `code.trajectory_sha256` en la huella; `--allow-code-change` explícito y registrado. Commit y estado Git como procedencia informativa |
| B-02 | Baja | `train/config.py` | `min_lr` mayor que el pico se aceptaba y el coseno subía la LR | F08: aceptado → rechazado | Validación cruzada |
| B-03 | Baja | `launch` | Ventana de arranque entre la comprobación de actividad y la toma de `run.lock`: un segundo lanzador podía borrar peticiones o `status.json`. No reproducido con tres lanzadores simultáneos | F09: no reproducido antes ni después | Bloqueo `launch.lock` y aceptación del estado solo si su PID es el del hijo |
| B-04 | Baja | `run_settings` | Una corrida GPU sobre el corpus podía arrancar con `require_telemetry: false` o sin `--telemetry` | Prueba unitaria | Rechazo explícito; la protección no puede desactivarse para el corpus |
| O-01 | Operativa | Muestreador de Windows | Lo lanzaba el agente desde su PowerShell, que corre dentro de un Job Object de la app; sus hijos pueden morir con la sesión del agente | `IsProcessInJob`: shell del agente `True` | Nuevo lanzador independiente (ver abajo) |

## Muestreador térmico independiente

[`start_gpu_sampler.ps1`](../../scripts/windows/start_gpu_sampler.ps1) crea el muestreador una vez por corrida mediante el método documentado `Win32_Process.Create` de CIM, como proceso del mismo usuario y sin elevación. Su padre es `WmiPrvSE.exe` y queda fuera de cualquier Job Object, de modo que cerrar el agente, el shell o la app no lo termina. Copia el script en el directorio de telemetría con su SHA-256, escribe `launch.json` y `sampler.json` (PID, inicio, fin, motivo y número de muestras) y mantiene un cliente `wsl.exe` acotado para que la distribución siga activa aunque no haya otro cliente. La parada coordinada es el archivo `stop`; al detener o perder el sensor, el entrenador para con checkpoint unos 30 s después.

| Comprobación | Resultado |
| --- | --- |
| Padre y Job Object del muestreador | `WmiPrvSE.exe`; `IsProcessInJob` falso. Shell del agente: verdadero |
| Supervivencia al shell que lo lanzó | Siguió muestreando en llamadas posteriores del agente |
| Cliente `wsl.exe` de mantenimiento | Activo durante el muestreo y cerrado al parar (`end_reason: stop_file`) |
| Pérdida del sensor durante una corrida GPU (EXP-AUDIT-055-03) | Parada `telemetry_unavailable` en el paso 710, 31 s después, con checkpoint |
| Política de ejecución | Sin cambios en máquina ni usuario. El hijo recibe `-ExecutionPolicy Bypass` de ámbito de proceso, el mismo mecanismo con el que ya se ejecuta la herramienta PowerShell del agente |

Incidencia: la app de escritorio está empaquetada y su vista de `AppData\Local` está virtualizada. Un proceso independiente no ve esa ruta, así que el directorio de telemetría debe estar fuera de `AppData` (por ejemplo bajo `Documents`). El lanzador lo detecta porque exige una muestra antes de declarar `ready`.

No se probó el apagado por inactividad de WSL sin clientes porque la terminal del propietario mantiene uno abierto y no corresponde cerrarla. `wsl --shutdown`, la suspensión y el reinicio de Windows siguen sin cubrir; con checkpoints cada 250 pasos la pérdida máxima esperada es de alrededor de un minuto de cómputo.

## Verificación independiente de datos, tokenizador y caché

| Comprobación | Resultado |
| --- | --- |
| Hash lógico de DATASET-0001 y 25 shards (test como bytes opacos) | Coinciden `b8c163ca…7798` y el manifiesto publicado |
| Tokenizador | SHA-256 `b87a13c5…c8c4`; ajustado solo con 31.380 documentos de train |
| Caché real: integridad y procedencia | Hashes, tokenizador, corpus y orden de train coinciden; construida en `c997037` sin cambios locales |
| Invariantes de IDs | BOS en cada inicio, EOS en cada final, ningún control dentro, todos los IDs < 8.192 |
| Documentos idénticos entre train y validation | 0 (31.380 y 1.606 distintos) |
| Ventanas de 32 tokens de validation presentes en train | 0,81 % de 1.534.284 (plantillas de Wikipedia) |
| Referencias de conteo ajustadas en train, medidas en validation | Uniforme 9,011, unigrama 7,399 y bigrama 5,585 nats por objetivo |
| Prefijos UTF-8 (textos propios) | 15 de 48 cortes decodifican U+FFFD; las secuencias completas son exactas |

El conteo 6.917.376 se rehízo: 8.192×256 + 6×(4×256² + 3×256×704 + 2×256) + 256. El decoder desplaza los objetivos una sola vez, excluye PAD, rechaza fronteras múltiples y calcula la pérdida en FP32. La acumulación pondera por objetivos reales y coincide con el lote combinado; el calendario avanza solo tras pasos válidos; el recorte se aplica antes de AdamW y aborta ante normas no finitas. La cobertura de transiciones del corte con paso 511 es exacta y está probada exhaustivamente.

## Revalidación

| Experimento | Resultado |
| --- | --- |
| Suite completa | 164 pruebas (138 previas, 26 nuevas), Ruff y pip check en ambos entornos |
| EXP-AUDIT-055-01 · Reanudación CPU FP32, 6 pasos cortados en 3 | Diferencia 0 en modelo, optimizador, calendario, cursor y RNG; pérdida 9,062 → 8,634, igual que FASE 05 |
| EXP-AUDIT-055-02 · Reanudación GPU BF16, 40 pasos cortados en 20 | Diferencia 0; pérdida 9,067 → 8,257, igual que FASE 05; GPU máx. 45 °C |
| EXP-AUDIT-055-03 · Corrida GPU desacoplada y pérdida del sensor | Parada segura en el paso 710; GPU máx. 54 °C |

Carga HIP total de la auditoría: unos 1,5 minutos, bajo el límite de 10. Las correcciones no cambian la trayectoria: las pérdidas coinciden con las de FASE 05. Los checkpoints de FASE 05 no incluyen identidad de código y no se reanudan sin `--allow-code-change`; eran corridas sintéticas.

## Metodología y configuración propuesta para FASE 06

[`gen00-pretrain.json`](../../configs/train/gen00-pretrain.json) se mantiene: BF16, 16 × 2, contexto 512, AdamW 6e-4 (β 0,9/0,95, decay 0,1), calentamiento 200, coseno hasta 6e-5, 6.000 pasos. Cada paso consume unos 12.800 tokens de entrada y otros tantos objetivos (0,957 objetivos por posición tras el padding); en total 2,64 épocas, unos 77 M de tokens de entrada y 76,8 M de objetivos, alrededor de 11 tokens por parámetro. Repetir menos de 4 épocas es razonable para datos únicos de 29 M; no se asume que más épocas mejoren. Cambios de esta auditoría:

- `keep_last` 3 → 25: conserva todos los checkpoints de evaluación (unos 2,1 GB) para curvas completas de validation a posteriori y para retroceder a uno anterior si hay sobreajuste.
- `max_seconds` 2.400 por sesión, alrededor del doble de la estimación, como presupuesto acotado. La corrida se reanuda si se alcanza.

La LR de 6e-4 es conservadora para 7 M de parámetros. No es un bloqueo: la calibración real la confirmará o justificará una prueba corta de LR en FASE 06, seleccionando siempre sobre validation.

### Protocolo recomendado para la primera corrida real

1. **Preparación.** Autorización explícita de FASE 06. Muestreador con `start_gpu_sampler.ps1` en un directorio fuera de `AppData`; equipo sin suspensión durante la corrida; ninguna otra carga GPU. Evaluar el checkpoint inicial con `evaluate --telemetry` para registrar la línea base (se espera ≈9,04).
2. **Prueba térmica gradual con datos reales.** Tramos con `--max-seconds` de 120, 300 y 600 s, reanudando entre tramos y revisando temperatura, ritmo y pérdida. Parar si la GPU supera 75 °C de forma sostenida o se acerca al límite de 80 °C.
3. **Puertas de calibración.** Stop si el rendimiento real cae por debajo de 30 ktok/s, si la pérdida de validation no baja del unigrama (7,40) en el paso 500 o si la pérdida sube más de 0,5 nats en 100 pasos. Se espera superar el bigrama (5,59) hacia el paso 2.000; si no ocurre, revisar LR antes de seguir.
4. **Indicadores de sobreajuste.** Comparar la media móvil de train con validation en cada evaluación; prestar atención tras cada cambio de época (pasos ~2.275 y ~4.550). Dos subidas consecutivas de validation de más de 0,02 nats tras la primera época justifican parar y elegir un checkpoint anterior.
5. **Cierre.** Evaluación completa de validation sobre los checkpoints conservados, test cerrado. Muestras de generación quedan para FASE 07 y requieren un decodificador incremental de UTF-8.

## Riesgos residuales

| Riesgo | Valoración |
| --- | --- |
| La pérdida se calcula en FP32 a partir de logits producidos en BF16 bajo autocast | Práctica habitual; la diferencia BF16/FP32 medida en FASE 04 fue 0,0145 en logits. Observar en FASE 06 |
| Fila PAD del embedding ligado | Recibe gradiente por la salida (aprende a no predecir PAD) aunque su entrada esté enmascarada. Inocuo |
| Fragmentos sin contexto anterior y sin métricas por idioma | Limitación aceptada. La caché no guarda idioma por documento; añadirlo es una mejora para fases posteriores |
| Solapamiento validation–train del 0,81 % y test sin medir | Validation puede ser algo optimista; test se reserva para FASE 07 |
| Apagado de WSL, suspensión, reinicio; temperatura de CPU sin medir | Mitigado con checkpoints cada 250 pasos, cliente de mantenimiento y supervisión |
| Determinismo general de HIP | No se afirma; solo las corridas medidas |
| Política de ejecución de ámbito de proceso para el muestreador | Decisión del propietario si prefiere firmar el script u otra alternativa |
| Fuente única, licencias y filtros heurísticos de FASE 02 | Sin cambios; revisar derechos antes de distribuir |

## Archivos

Código: `train/control.py`, `train/engine.py`, `train/checkpoint.py`, `train/cache.py`, `train/config.py`, `train/__main__.py`. Windows: `sample_gpu_telemetry.ps1` y el nuevo `start_gpu_sampler.ps1`. Pruebas: `tests/test_audit_phase055.py` y `tests/test_audit_phase055_corpus.py`. Auditoría: `scripts/audit/`. La evidencia local (runs, checkpoints, CSV de telemetría y JSON crudos) queda en `artifacts/` y fuera de Git.
