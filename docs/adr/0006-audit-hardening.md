# ADR 0006 · Endurecimiento tras la auditoría FASE 05.5

- Fecha: 2 de diciembre de 2026
- Estado: aceptada en FASE 05.5, pendiente de revisión de dirección técnica
- Contexto: [issue #5](https://github.com/AlejandroSilvaMendez/llm-research-lab/issues/5), [informe de auditoría](../reports/phase-05.5-audit.md) y [ADR 0005](0005-training-engine.md), que esta decisión complementa sin reemplazar.

## Decisiones

| Tema | Decisión | Alternativas y motivo |
| --- | --- | --- |
| Validez térmica | La muestra más reciente decide. No finita o inferior a 5 °C cuenta como telemetría ausente; un error de lectura también. Cualquier lectura finita en el límite o por encima detiene | Saltar a una muestra anterior ocultaría un sensor caído hasta 30 s. Tratar 0 como válido desactiva la protección cuando WDDM no tiene sensor |
| Estado sospechoso | Pesos o estado de AdamW no finitos abortan antes de guardar y se rechazan al restaurar | Guardarlo convierte el checkpoint más reciente en un punto de reanudación inútil |
| Evaluación | Guarda de parada, señales y temperatura antes de cada lote. La evaluación independiente toma el bloqueo de corrida y el de cómputo y acepta `--telemetry` | Evaluar sin guardas era la única carga GPU sin protección |
| Compatibilidad | La huella incluye `code.trajectory_sha256` de `model/config.py`, `model/decoder.py`, `train/batching.py`, `train/config.py` y `train/engine.py`. `--allow-code-change` permite reanudar tras un cambio revisado y lo registra. Commit y estado Git se guardan como procedencia informativa | Comparar el commit rechazaría cambios de documentación; ignorar el código aceptaría cambios de trayectoria en silencio |
| Caché | La validación de documentos y orden se ejecuta antes de publicar. El aislamiento de test envuelve el lector de Parquet, porque PyArrow abre archivos en C++ sin eventos de auditoría de Python | Validar después de publicar deja cachés inválidas con marca de completitud |
| Arranque | `launch.lock` cubre la ventana previa a `run.lock`, y el lanzador solo acepta un estado escrito por su propio hijo | Basta un bloqueo de archivo existente; no hace falta un supervisor |
| Corpus en GPU | Exige `require_telemetry` y `--telemetry` | La protección térmica no se desactiva para el entrenamiento real |
| Muestreador | Proceso de usuario creado con `Win32_Process.Create` una vez por corrida, con copia del script y su hash, identidad, cliente `wsl.exe` acotado y archivo de parada. Telemetría fuera de `AppData` | Lanzarlo desde el agente lo deja dentro del Job Object de la app. Servicios, tareas programadas o elevación están fuera del alcance autorizado |

## Consecuencias

Los checkpoints anteriores carecen de identidad de código y requieren `--allow-code-change` para reanudarse. La trayectoria no cambia: las reanudaciones CPU y GPU reproducen las pérdidas de FASE 05. El muestreador independiente usa una política de ejecución de ámbito de proceso para su copia del script, igual que la herramienta PowerShell del agente; no cambia la política de máquina ni de usuario.

Revisar si se adopta una firma de scripts, otro sensor o empaquetado multidocumento.
