# Pretraining Engine v0.1 · guía de operación

Motor local de preentrenamiento causal para GEN-00. FASE 05 lo construyó y FASE 05.5 lo auditó. El propietario autorizó FASE 06, el primer preentrenamiento con el corpus ([issue #6](https://github.com/AlejandroSilvaMendez/llm-research-lab/issues/6)); FASE 07 no está autorizada. [Informe](reports/phase-05.md) · [ADR 0005](adr/0005-training-engine.md) · [Contrato del modelo](model.md)

## Componentes

| Módulo (`src/llm_lab/train`) | Responsabilidad |
| --- | --- |
| `cache.py` | Caché de IDs `uint16` por split, con manifiesto, hashes y marca de completitud |
| `batching.py` | Fragmentos sin cruces de documento, plan por época, cursor y padding |
| `config.py` | Configuración declarativa estricta y calendario de LR |
| `engine.py` | AdamW, acumulación ponderada, evaluación, parada segura |
| `checkpoint.py` | Checkpoints atómicos con hash, retención y validación de compatibilidad |
| `control.py` | Directorio de corrida, estado, eventos, señales y entrada térmica |
| `dry_run.py` | Lectura y forward sobre una caché sin actualizar pesos |

## Entornos

`scripts/linux/train.sh` configura ROCm y elige el intérprete: `prepare` usa `artifacts/.venv-data` (PyArrow y Tokenizers) y el resto usa `.venv` (PyTorch HIP). Todos los comandos se ejecutan en Ubuntu desde el checkout canónico. No hay dependencias nuevas.

## Caché de tokens

```bash
scripts/linux/train.sh prepare --output datasets/token-cache/DATASET-0001-bpe8192
scripts/linux/train.sh prepare --output artifacts/train/fixture --fixture
```

`prepare` verifica corpus, tokenizador y orden de entrenamiento antes de escribir. Solo abre train y validation. Durante la construcción, el lector de Parquet rechaza cualquier shard de test (PyArrow abre en C++ y un gancho de auditoría de Python no lo vería) y el gancho cubre las aperturas de Python. El número de documentos y el orden se validan antes de publicar la caché. La salida debe ser un directorio nuevo. La caché se queda en local (`datasets/` está excluido de Git).

Cada documento se guarda como `[BOS, contenido, EOS]`. Un documento de n IDs aporta n−1 transiciones. Los fragmentos tienen como máximo 512 IDs y empiezan cada 511, de modo que comparten un ID y cada transición es objetivo una sola vez. Hay un fragmento por fila, con PAD a la derecha.

## Comandos de corrida

```bash
scripts/linux/train.sh start --run-dir artifacts/train/mi-corrida/run \
  --config configs/train/smoke.json --cache artifacts/train/fixture \
  --telemetry <csv de telemetría> --detach
scripts/linux/train.sh status --run-dir artifacts/train/mi-corrida/run
scripts/linux/train.sh pause --run-dir artifacts/train/mi-corrida/run
scripts/linux/train.sh unpause --run-dir artifacts/train/mi-corrida/run
scripts/linux/train.sh stop --run-dir artifacts/train/mi-corrida/run        # añade --signal para enviar SIGTERM
scripts/linux/train.sh resume --run-dir artifacts/train/mi-corrida/run --telemetry <csv> --detach
scripts/linux/train.sh evaluate --run-dir artifacts/train/mi-corrida/run --telemetry <csv>
scripts/linux/train.sh dry-run --cache datasets/token-cache/DATASET-0001-bpe8192 \
  --config configs/train/gen00-pretrain.json --telemetry <csv> --output artifacts/train/dry-run.json
```

- `--device gpu` es el valor por defecto. Si no hay HIP o no aparece la RX 9060 XT, la corrida falla; no cambia a CPU. `--device cpu` se pide de forma explícita.
- `--max-steps` y `--max-seconds` sustituyen los límites de la configuración. `max_steps` y `max_input_tokens` son totales de la corrida; `max_seconds` cuenta por sesión de proceso.
- Una caché de tipo `corpus` rechaza `start` y `resume` sin `--authorize-corpus-training FASE-06`. Ese indicador solo debe usarse con autorización expresa del propietario. En GPU, una caché `corpus` exige además `require_telemetry: true` y `--telemetry`.
- Dos lanzadores simultáneos de la misma corrida no pueden solaparse: `launch.lock` cubre el arranque y el lanzador solo informa del estado escrito por su propio proceso.
- `evaluate` toma el bloqueo de la corrida (falla si hay un entrenador activo) y, en GPU, el bloqueo de cómputo. Con `--telemetry` se niega a empezar con la GPU caliente y se detiene entre lotes si se alcanza el límite.

### Directorio de corrida

`run.json` (configuración, caché y dispositivo), `status.json`, `events.jsonl`, `console.log`, `process.json` (PID y sesión), `run.lock` y `checkpoints/`. En GPU la corrida también toma `artifacts/diagnostic.lock`, compartido con los diagnósticos, para evitar dos cargas simultáneas.

### Parada, pausa y reanudación

| Acción | Efecto |
| --- | --- |
| `stop` o SIGTERM, SIGINT, SIGHUP | Termina el paso en curso, guarda un checkpoint y sale |
| `pause` | Guarda un checkpoint y espera. El proceso sigue vivo y conserva memoria de GPU y bloqueos |
| `SIGSTOP` o suspender el proceso | No guarda nada. No equivale a un checkpoint |
| SIGKILL, apagado o caída | Se pierde lo posterior al último checkpoint. `status` muestra `dead_without_final_status` |

`resume` carga el checkpoint íntegro más reciente. Los dañados o incompletos se renombran a `.rejected-*` sin borrarlos. Un estado con pesos o momentos de AdamW no finitos nunca se guarda (`aborted`, `non_finite_state`) y se rechaza al restaurar. Se rechaza la reanudación si cambian el modelo, la configuración que determina la trayectoria (semilla, precisión, microlote, acumulación, recorte, optimizador, calendario y batching), la caché, el tipo de dispositivo, las versiones de PyTorch y NumPy o el código de trayectoria (`code.trajectory_sha256`: configuración y decoder del modelo, batching, configuración y motor). Tras revisar un cambio de código, `resume --allow-code-change` lo acepta y registra el evento `code_changed`. Cada checkpoint guarda además el commit y el estado Git como procedencia informativa. Al reanudar, los límites de pasos y de tiempo pueden cambiarse con `--max-steps` y `--max-seconds`; el resto de la configuración se lee de `run.json`. Solo se cargan checkpoints producidos localmente por este motor.

### Motivos de terminación

| Estado | Motivos | ¿Checkpoint final? |
| --- | --- | --- |
| `completed` | `max_steps`, `max_input_tokens`, `max_seconds` | Sí |
| `stopped` | `stop_request`, `signal_*`, `thermal_limit`, `telemetry_unavailable`, también durante una evaluación (`evaluation_interrupted`) | Sí |
| `aborted` | `non_finite_loss`, `non_finite_gradient`, `non_finite_state`, `disk_space`, `out_of_memory` y similares | No; se conserva el último válido |
| `failed` | `disk_full`, `os_error` u otra excepción | No |

## Telemetría y seguridad térmica

El motor lee la temperatura de GPU de un CSV escrito por `scripts/windows/sample_gpu_telemetry.ps1`, lector WDDM de solo lectura y sin elevación. Decide la muestra más reciente. Con `require_telemetry` activo, una muestra ausente, ilegible, con más de `telemetry_stale_s` segundos, no finita o inferior a 5 °C detiene la corrida (`telemetry_unavailable`); WDDM devuelve 0 cuando no hay sensor y el muestreador ya no escribe esas lecturas. Cualquier lectura en `max_gpu_c` o por encima la detiene (`thermal_limit`). La comprobación se hace antes de cada paso y antes de cada lote de evaluación.

El muestreador se inicia desde Windows, una vez por corrida, con el lanzador independiente:

```powershell
& .\scripts\windows\start_gpu_sampler.ps1 -TelemetryDirectory <carpeta nueva fuera de AppData> -DurationSeconds 3600
```

El lanzador crea el proceso con `Win32_Process.Create` de CIM, como el mismo usuario y sin elevación. Su padre es el proveedor WMI y no el agente ni la terminal, así que cerrar la sesión del agente, el shell o la app no lo detiene. Copia el script en la carpeta con su SHA-256 y escribe `launch.json` (PID, ruta WSL del CSV, archivo de parada) y `sampler.json` (inicio, fin, motivo y número de muestras). Mantiene un cliente `wsl.exe` acotado a la duración para que la distribución no se apague por falta de clientes, y lo cierra al terminar. Para detenerlo, crea el archivo `stop` de la carpeta. No cambia la política de ejecución de máquina ni de usuario. La política efectiva del equipo es `Restricted`; en FASE 06 el propietario autorizó una excepción `RemoteSigned` de ámbito de proceso para el lanzador y el muestreador, que desaparece al terminar cada proceso. El lanzador se invoca desde el espejo local con `powershell.exe -NoProfile -ExecutionPolicy RemoteSigned -File <lanzador>`.

La carpeta debe quedar fuera de `AppData`: la app de escritorio está empaquetada y su vista de `AppData\Local` está virtualizada, de modo que un proceso independiente no la ve. El lanzador falla si no aparece una muestra en 30 s. Pasa a WSL la ruta `csv_wsl` de `launch.json` con `--telemetry`.

La duración máxima es de 21.600 s. Al terminar o detener el muestreador, la corrida se para sola con checkpoint unos `telemetry_stale_s` segundos después. La temperatura de CPU no se mide.

## Independencia del proceso

`--detach` inicia el entrenador en una sesión propia, de modo que sobrevive al cierre del shell que lo lanzó. El cliente `wsl.exe` del muestreador mitiga el apagado por falta de clientes, que no se pudo provocar en la auditoría porque la terminal del propietario mantenía otro abierto. No se afirma que sobreviva a `wsl --shutdown`, a la suspensión o al reinicio de Windows. No se configuraron tareas recurrentes ni servicios.

## Configuración

Ejemplos: [`configs/train/smoke.json`](../configs/train/smoke.json) para fixtures y [`configs/train/gen00-pretrain.json`](../configs/train/gen00-pretrain.json), configuración de FASE 06 (retención de 40 checkpoints). Las claves desconocidas o los valores fuera de rango se rechazan. El calendario de LR es calentamiento lineal y coseno hasta `min_lr`. Se aplica weight decay a las matrices, incluido el embedding ligado, y se excluyen las escalas de RMSNorm.

## Supervisión y selección de checkpoints (FASE 06)

```bash
scripts/linux/train.sh script scripts/train/evaluate_checkpoints.py --run-dir <run> --baselines --output <baselines.json>
scripts/linux/train.sh script scripts/train/pretrain_supervisor.py --run-dir <run> --telemetry <csv>   --baselines <baselines.json> --state <supervisor.json> --ledger <gpu-ledger.json> --segments 2400 --detach
scripts/linux/train.sh script scripts/train/evaluate_checkpoints.py --run-dir <run> --telemetry <csv> --output <validation.json>
```

El supervisor encadena tramos `resume` sin un agente en el circuito y pide parada con checkpoint ante temperatura media de 75 °C o más durante 30 s, menos de 30.000 tokens de entrada/s en 200 pasos, subida mayor de 0,5 nats entre ventanas de 100 pasos, validation fija en el paso 500 sin mejorar el unigrama del mismo subconjunto, o dos subidas consecutivas mayores de 0,02 después de la primera época. No cambia pesos, LR, semilla ni configuración, y no reanuda tras un criterio incumplido. Lleva el presupuesto de GPU en un registro que las reanudaciones no reinician. Si el supervisor falla, pide la parada de la corrida; si se mata sin aviso, quedan las guardas del motor (80 °C, telemetría, no finitos) y `max_seconds`.

## Validación de reanudación

```bash
.venv/bin/python scripts/train/validate_resume.py --device cpu --precision fp32 \
  --steps 6 --split 3 --microbatch 2 --output artifacts/train/resume-cpu
```

En GPU, ejecútalo con el entorno ROCm cargado y `--telemetry`. Usa solo documentos sintéticos.
