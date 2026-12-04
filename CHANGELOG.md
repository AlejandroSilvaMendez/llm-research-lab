# Historial de cambios

## 2026-12-04

- DATASET-0003. Adquisición recuperada con una tarea de Windows de inicio manual. Tercer tramo de narrativa española preparado con ELTeC y candidatos masivos condicionados por derechos. [Recuperación](docs/reports/gen02-data-tranche-02.md#recuperación-y-activación) · [Tramo 3](docs/reports/gen02-data-tranche-03.md).

- DATASET-0003. Segundo manifiesto preparado con Wikilibros ES/EN y un archivo de arXiv de texto completo. [Revisión y presupuestos](docs/reports/gen02-data-tranche-02.md).

## 2026-12-03

- Preparación de la primera distribución de código. Apache 2.0 para el material propio, contribución y seguridad, pruebas CPU en GitHub Actions y paquete con instalación base y opción `model`. Los recursos del laboratorio conservan sus condiciones y almacenamiento separado.

- Issue #13. Consolidación flexible con adquisición autónoma en CPU y Wikimedia de texto completo por shards fijados. Objetivo 150 M y mínimo experimental 60 M equilibrados. [Operación](docs/data-engine.md#consolidación-flexible-de-dataset-0002)

- G1.2r. Adquisición adaptativa en CPU por déficit con catálogos paginados. Wikipedia recuperada con procedencia y licencia por revisión, migración auditada y ciego nuevo por grupos. 6.212.689 tokens TRAIN BPE 8.192, 3.106.345 EN y 3.106.344 ES. NO-GO para G1.3. [Informe](docs/reports/g1.2r-data-recovery.md)

## 2026-12-02

- G1.2. Data Engine v0.2 en CPU con presupuesto por hitos, bloqueo exclusivo, reanudación, deduplicación por grupos y manifiesto local. Hito del 10 % incumplido. Corpus parcial verificable de 6.430.216 tokens TRAIN BPE 8.192. G1.3 queda pendiente. [Informe](docs/reports/g1.2-data-engine.md)

- G1.1b. Reconocimiento selectivo de Common Corpus, Common Pile y alternativas, medición CPU de prosa y ciencia/educación ES, y evaluación bilingüe de matemáticas procedurales. El libro de G1.1 conserva su prefijo y el límite compartido. Dictamen NO-GO para G1.2 a 250 M con la mezcla actual. [Informe](docs/reports/g1.1b-data-viability.md) · [Métricas](docs/reports/data/g1.1b-results.json)

- G1.1. Piloto CPU con transferencia acotada, verificación de permisos por documento y proyecciones bilingües de 250 M y 500 M. [Informe](docs/reports/g1.1-data-pilot.md) y [métricas](docs/reports/data/g1.1-results.json).
- Registrada la [aprobación provisional de FASE 09](https://github.com/AlejandroSilvaMendez/llm-research-lab/issues/8#issuecomment-7367362921). Se incorpora la independencia de agentes como requisito permanente y se separa G1.4a (runner y validación CPU) de G1.4b (arquitectura y benchmark GPU).

- FASE 09: revisión científica de GEN-00 y propuesta de GEN-01 (arquitectura, DATASET-0002, ciego nuevo, matriz de experimentos, presupuestos y puertas), registro de fuentes candidatas, estimaciones reproducibles e inventario congelado de GEN-00 con copia protegida del checkpoint final. FASE 08 diferida. Registrada la aprobación de FASE 07.

- FASE 07: Inference Engine v0.1 (carga verificada, muestreo, UTF-8 incremental, CLI y página local), evaluador congelado de validation y test, batería de 32 salidas y 20 sondas, solapamiento y memorización, paridad CPU/GPU, lanzador de Windows, 30 pruebas nuevas y ADR 0008. Registrada la aprobación de FASE 06: el supervisor no protege ante SIGKILL y la corrida no se reanuda.

- FASE 06: primer preentrenamiento real de GEN-00 (EXP-PRETRAIN-001), 6.000 pasos, validation completa de 9,042 a 3,445 nats. Supervisor de tramos y puertas, evaluación y selección de checkpoints, retención de 40, muestreador con `RemoteSigned` de proceso autorizado, 9 pruebas nuevas, ADR 0007 e informe.

- Auditoría integral FASE 05.5 con dictamen GO condicionado. Correcciones: checkpoints con estado no finito, lecturas térmicas `nan`, 0 o ilegibles, guardas térmicas y bloqueos en la evaluación, aislamiento de test frente a PyArrow, validación de la caché antes de publicarla, identidad de código en la huella de checkpoints (`--allow-code-change`), `min_lr` acotado, bloqueo de arranque y telemetría obligatoria para el corpus en GPU. Lanzador independiente del muestreador de Windows, scripts de reproducción y verificación de datos, 26 pruebas nuevas y ADR 0006. La propuesta de FASE 06 conserva 25 checkpoints y limita cada sesión a 2.400 s.

- Pretraining Engine v0.1: caché local de tokens, fragmentos sin cruces de documento, AdamW con acumulación ponderada, checkpoints atómicos reanudables, CLI con proceso desacoplado, dry-run sin actualizar pesos, ADR 0005 y propuesta de configuración para FASE 06. El muestreador de GPU admite hasta 21.600 s. Registrada la aprobación de FASE 04.

- Model Engine v0.1: decoder causal GEN-00 de 6.917.376 parámetros, contrato de secuencias, pruebas CPU, smoke HIP, benchmark acotado, muestreo de temperatura de GPU y ADR 0004. Registrada la aprobación de FASE 03 y la pauta de autonomía operativa del propietario.

- Tokenizer Engine v0.1, evaluación bilingüe reproducible y elección de BPE de 8.192 IDs para GEN-00.

- Referencia canónica para Claude Code y protocolo de relevo con Codex sobre el checkout WSL compartido.

- Registrada la aprobación de dirección técnica de FASE 02 para investigación local GEN-00 y las condiciones para una futura FASE 03.

- Estado central, handoffs por fase, índice experimental y protocolo de colaboración sobre GitHub privado.
- Resúmenes publicables de DATASET-0001 y saneamiento de una ruta de usuario en la copia del historial.

- Data Engine v0.1, adquisición Wikipedia acotada, corpus bilingüe DATASET-0001 y validación reproducible.
- Ubuntu ext4 como checkout canónico y Windows como espejo de código y documentación.

- Preparación de la reanudación administrativa de WSL 2 y Ubuntu 24.04 con UAC, logs locales y registro del punto de reinicio.
- Verificación de Ubuntu 24.04 en WSL 2 y preparación de las dependencias APT para el laboratorio AMD.
- Validación del entrenamiento AMD en FP32, FP16 mixto y BF16 mixto, benchmarks CPU/GPU y registro de las versiones exactas.

- Constitución de llm-research-lab, protocolo experimental y registros de arquitectura.
- Auditoría Windows y selección documentada de una combinación WSL, AMD y PyTorch.
- Diagnósticos reutilizables y benchmark sintético con resultados JSON, CSV y Markdown.
- Registro de validación preliminar en Windows y de los requisitos pendientes de FASE 01.
