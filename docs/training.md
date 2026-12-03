# Pretraining Engine v0.1 · guía de operación

Motor local de preentrenamiento causal para GEN-00. FASE 05 autoriza construirlo y validarlo. Actualizar pesos con el corpus real pertenece a FASE 06, que requiere una autorización nueva. [Informe](reports/phase-05.md) · [ADR 0005](adr/0005-training-engine.md) · [Contrato del modelo](model.md)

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

`prepare` verifica corpus, tokenizador y orden de entrenamiento antes de escribir. Solo abre train y validation; un gancho de auditoría rechaza cualquier apertura de Parquet de test durante la construcción. La salida debe ser un directorio nuevo. La caché se queda en local (`datasets/` está excluido de Git).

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
scripts/linux/train.sh evaluate --run-dir artifacts/train/mi-corrida/run
scripts/linux/train.sh dry-run --cache datasets/token-cache/DATASET-0001-bpe8192 \
  --config configs/train/gen00-pretrain.json --telemetry <csv> --output artifacts/train/dry-run.json
```

- `--device gpu` es el valor por defecto. Si no hay HIP o no aparece la RX 9060 XT, la corrida falla; no cambia a CPU. `--device cpu` se pide de forma explícita.
- `--max-steps` y `--max-seconds` sustituyen los límites de la configuración. `max_steps` y `max_input_tokens` son totales de la corrida; `max_seconds` cuenta por sesión de proceso.
- Una caché de tipo `corpus` rechaza `start` y `resume` sin `--authorize-corpus-training FASE-06`. Ese indicador solo debe usarse con autorización expresa del propietario.

### Directorio de corrida

`run.json` (configuración, caché y dispositivo), `status.json`, `events.jsonl`, `console.log`, `process.json` (PID y sesión), `run.lock` y `checkpoints/`. En GPU la corrida también toma `artifacts/diagnostic.lock`, compartido con los diagnósticos, para evitar dos cargas simultáneas.

### Parada, pausa y reanudación

| Acción | Efecto |
| --- | --- |
| `stop` o SIGTERM, SIGINT, SIGHUP | Termina el paso en curso, guarda un checkpoint y sale |
| `pause` | Guarda un checkpoint y espera. El proceso sigue vivo y conserva memoria de GPU y bloqueos |
| `SIGSTOP` o suspender el proceso | No guarda nada. No equivale a un checkpoint |
| SIGKILL, apagado o caída | Se pierde lo posterior al último checkpoint. `status` muestra `dead_without_final_status` |

`resume` carga el checkpoint íntegro más reciente. Los dañados o incompletos se renombran a `.rejected-*` sin borrarlos. Se rechaza la reanudación si cambian el modelo, la configuración que determina la trayectoria (semilla, precisión, microlote, acumulación, recorte, optimizador, calendario y batching), la caché, el tipo de dispositivo o las versiones de PyTorch y NumPy. Al reanudar, los límites de pasos y de tiempo pueden cambiarse con `--max-steps` y `--max-seconds`; el resto de la configuración se lee de `run.json`. Solo se cargan checkpoints producidos localmente por este motor.

### Motivos de terminación

| Estado | Motivos | ¿Checkpoint final? |
| --- | --- | --- |
| `completed` | `max_steps`, `max_input_tokens`, `max_seconds` | Sí |
| `stopped` | `stop_request`, `signal_*`, `thermal_limit`, `telemetry_unavailable` | Sí |
| `aborted` | `non_finite_loss`, `non_finite_gradient`, `disk_space`, `out_of_memory` y similares | No; se conserva el último válido |
| `failed` | `disk_full`, `os_error` u otra excepción | No |

## Telemetría y seguridad térmica

El motor lee la temperatura de GPU de un CSV escrito por `scripts/windows/sample_gpu_telemetry.ps1`, lector WDDM de solo lectura y sin elevación. Con `require_telemetry` activo, una muestra ausente o con más de `telemetry_stale_s` segundos detiene la corrida (`telemetry_unavailable`), y alcanzar `max_gpu_c` la detiene (`thermal_limit`).

El muestreador debe iniciarse desde Windows. Un proceso desacoplado de WSL se quedó colgado al invocar `powershell.exe`, así que el entrenador no lo lanza. En esta sesión lo inició el agente desde su herramienta de PowerShell. La política de ejecución de scripts del equipo está sin definir y no se modificó ni se eludió. Cómo mantener el muestreador durante una corrida larga sin depender del agente queda como decisión del propietario antes de FASE 06.

```powershell
& .\scripts\windows\sample_gpu_telemetry.ps1 -DurationSeconds 3600 -OutputPath C:\ruta\gpu.csv -StopFile C:\ruta\stop
```

La duración máxima es de 21.600 s. Al terminar o detener el muestreador, la corrida se para sola con checkpoint. La temperatura de CPU no se mide.

## Independencia del proceso

`--detach` inicia el entrenador en una sesión propia, de modo que sobrevive al cierre del shell que lo lanzó. No se afirma que sobreviva a `wsl --shutdown`, al apagado por inactividad de WSL, a la suspensión o al reinicio de Windows. Durante las pruebas había otros procesos `wsl.exe` abiertos que mantenían viva la distribución. No se configuraron tareas recurrentes ni servicios.

## Configuración

Ejemplos: [`configs/train/smoke.json`](../configs/train/smoke.json) para fixtures y [`configs/train/gen00-pretrain.json`](../configs/train/gen00-pretrain.json), propuesta para FASE 06 todavía no usada para entrenar el corpus. Las claves desconocidas o los valores fuera de rango se rechazan. El calendario de LR es calentamiento lineal y coseno hasta `min_lr`. Se aplica weight decay a las matrices, incluido el embedding ligado, y se excluyen las escalas de RMSNorm.

## Validación de reanudación

```bash
.venv/bin/python scripts/train/validate_resume.py --device cpu --precision fp32 \
  --steps 6 --split 3 --microbatch 2 --output artifacts/train/resume-cpu
```

En GPU, ejecútalo con el entorno ROCm cargado y `--telemetry`. Usa solo documentos sintéticos.
