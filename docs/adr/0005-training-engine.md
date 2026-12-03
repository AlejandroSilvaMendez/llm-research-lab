# ADR 0005 · Motor de preentrenamiento local

- Fecha: 2 de diciembre de 2026
- Estado: aceptada para FASE 05, pendiente de auditoría de dirección técnica
- Contexto: [issue #4](https://github.com/AlejandroSilvaMendez/llm-research-lab/issues/4), [aprobación de FASE 04](https://github.com/AlejandroSilvaMendez/llm-research-lab/issues/3#issuecomment-7363402557), decoder de [ADR 0004](0004-decoder.md) y WSL 2 con ROCm.

## Decisiones

| Tema | Decisión | Alternativas y motivo |
| --- | --- | --- |
| Caché | IDs `uint16` en un binario por split, offsets `uint64`, manifiesto con hashes y marca `COMPLETE`, lectura con `memmap` | Tokenizar al vuelo repite trabajo y mezcla los dos intérpretes. El vocabulario de 8.192 cabe en 16 bits |
| Secuencias | Un fragmento por fila, paso 511 sobre contexto 512, PAD a la derecha | El empaquetado multidocumento requeriría máscaras y posiciones nuevas. El solape de un ID cubre cada transición una vez, a cambio de perder el contexto anterior al corte |
| Orden | Permutación PCG64 por `(semilla, época)`, grupos de 64 lotes ordenados por longitud y orden de lotes barajado. Último lote menor, sin descartes | Sin agrupar, el padding medido sube del 4,0 % al 21,7 % |
| Acumulación | Cada microlote se escala por su fracción de objetivos del paso | La media simple de medias pondera de más los lotes cortos |
| Optimizador | AdamW (`foreach=False`), decay en matrices y embedding ligado, nunca en RMSNorm. Calentamiento lineal y coseno por paso de optimizador | Sin búsqueda de hiperparámetros en esta fase |
| Precisión | Autocast BF16 con pesos y pérdida FP32; FP32 como referencia | Indicado por la aprobación de FASE 04 y la medición sintética |
| Checkpoints | Directorio temporal, `fsync`, hash, marca de completitud y renombrado atómico. Retención de los últimos verificados, cuarentena sin borrar. Validación del manifiesto antes de deserializar con `weights_only=True` | Un único archivo sobrescrito puede dejar la corrida sin estado válido |
| Proceso | Sesión propia (`start_new_session`), bloqueo por corrida y control mediante archivos y señales | Un servicio o tarea programada ampliaría el alcance y crearía una automatización persistente |
| Temperatura | El entrenador lee un CSV producido en Windows y se detiene si falta | Invocar `powershell.exe` desde un proceso WSL desacoplado se colgó. No se instalaron herramientas ni se tocó la política de ejecución |
| Corpus | Entrenar sobre una caché de corpus exige un indicador explícito de FASE 06 | Evita actualizar pesos con datos reales por accidente |

## Configuración propuesta para FASE 06

[`configs/train/gen00-pretrain.json`](../../configs/train/gen00-pretrain.json): BF16, microlote 16, acumulación 2 (32 fragmentos por paso), AdamW lr 6e-4, betas 0,9/0,95, decay 0,1, recorte 1,0, calentamiento 200 y 6.000 pasos hasta 6e-5, checkpoint y evaluación cada 250 pasos, límite de GPU 80 °C. El microlote se eligió por una calibración sintética corta: 71,0 ktok/s y 3,0 GB reservados, frente a 69,6 con 8 y 68,1 con 32. Las diferencias son pequeñas. LR y duración son una propuesta sin evidencia de calidad y deben calibrarse al inicio de FASE 06.

## Consecuencias y revisión

Los checkpoints no son portables entre versiones de PyTorch o NumPy sin una decisión explícita. Revisar al introducir empaquetado, varias GPU, otra generación, una versión nueva de ROCm, o si se decide un mecanismo permanente de telemetría.
