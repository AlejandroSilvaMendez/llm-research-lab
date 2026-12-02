# Informe de aceptación de FASE 00 y FASE 01

Fecha de ejecución 2026-12-02, hora de Los Ángeles. Repositorio local `llm-research-lab`.

Este informe conserva la auditoría inicial. La [validación AMD posterior](phase-01-resume.md) registra la aceptación de FASE 01.

## Estado general

| Fase | Estado | Criterio |
| --- | --- | --- |
| 00 · Project Foundation | **Aprobada** | Repositorio local, acta, objetivos, restricciones, hoja de ruta, metodología, reglas de agentes, ADR, investigación primaria y riesgos registrados. |
| 01 · Computational Laboratory | **Parcial** | Auditoría Windows, entorno CPU exacto, diagnósticos y benchmark sintético disponibles. WSL 2, Ubuntu y el backend AMD están pendientes. |

## Trabajo realizado

- Se creó el repositorio en un subdirectorio propio del espacio de trabajo vacío. El inventario, las políticas, la hoja de ruta, las fuentes primarias y el procedimiento de recuperación están en `docs/`. El ADR inicial registra la decisión de mantener Windows y alojar el entorno de entrenamiento futuro en ext4.
- Se crearon los ocho diagnósticos solicitados, un benchmark configurable, tres pruebas de selección de dispositivo, la configuración de versiones, la plantilla experimental y las exclusiones Git. Los directorios operativos son locales y se crean al usarlos o durante la preparación de Ubuntu.
- Se instalaron paquetes por pip dentro de `.venv-windows` usando Python 3.12.16 ya disponible en Codex. Se instaló PyTorch 2.9.1+cpu desde el índice CPU oficial, más NumPy 2.5.5, psutil 7.2.2, pytest 9.2.0, Ruff 0.17.6 y dependencias resueltas, incluido filelock. El [lock Windows](../../configs/environment/windows-cpu.lock.txt) coincidió con `pip freeze --all`. Se configuró la rama `main` del repositorio local. Se conservaron los ajustes de Windows, controlador gráfico y WSL.
- Se consultaron CIM y el registro, se ejecutó DxDiag en XML, se consultaron `git --version`, Python global y de Codex, comandos en PATH, `amd-smi version` y `amd-smi static --vram`. Se ejecutaron `wsl --version`, `wsl --status`, `wsl --list --verbose` y `wsl --list --online`. Se comprobó vía HTTPS la disponibilidad de los wheels AMD de PyTorch y Triton y del paquete de alta de repositorio. El digest de ROCDXG se obtuvo de los metadatos de la publicación oficial.
- Se ejecutaron `audit_host.ps1`, `check_wsl.ps1`, el analizador PowerShell, `bash -n`, las comprobaciones locales de Python y `git diff --check`. El procedimiento de instalación WSL y ROCm quedó preparado en la [guía](../06_environment_strategy.md).

## Entorno validado

| Componente | Evidencia |
| --- | --- |
| Windows | Windows 11 Pro 26H2, x64, compilación 26300.10075 |
| Hardware | Ryzen 7 7800X3D, 32 GiB instalados, SSD Samsung 990 PRO de 1 TB |
| GPU en Windows | RX 9060 XT reconocida, 16 253 MB dedicados según DxDiag y controlador 32.0.31044.16 |
| WSL y Ubuntu | Ejecutable presente. El subsistema respondió que no está instalado. Ubuntu y `/dev/dxg` quedan pendientes |
| Python y PyTorch | Python 3.12.16 y PyTorch 2.9.1+cpu probados bajo Windows en un venv |
| ROCm/HIP y GPU en PyTorch | Ruta de producción de AMD documentada. Instalación y ejecución local pendientes |

Consulta [inventario](../05_hardware_inventory.md) y [matriz de compatibilidad](../research/amd-wsl-compatibility.md) para detalle de lecturas, driver de referencia y fuentes.

## Resultados experimentales

**EXP-2026-12-02-001 · Diagnóstico de referencia Windows CPU.** La hipótesis fue que el arnés podía detectar errores de backend y ejecutar un paso neuronal reproducible en CPU FP32. El conjunto de prueba consiste en una identidad repetida de cuatro clases y tensores sintéticos, con semilla 20261202 y backend CPU explícito. Las corridas se hicieron sobre los archivos iniciales antes del commit de fundación.

| Comprobación | Estado | Resultado |
| --- | --- | --- |
| Inventario Windows | Pasó | Auditoría retornó 0 y reportó ambos adaptadores |
| Auditoría WSL | Falló | Retornó 1. `The Windows Subsystem for Linux is not installed.` |
| Windows PowerShell 5.1 con `-File` | Falló | La política de ejecución impidió lanzar el script. Se ejecutó con PowerShell 7. |
| GPU solicitada usando wheel CPU | Pasó como control negativo | Retornó 1. `RuntimeError: PyTorch has no HIP runtime (torch.version.hip=None)` |
| Aritmética y activaciones CPU FP32 | Pasó | Creación, multiplicación, reducción y GELU comprobadas con referencias numéricas |
| Atención causal CPU FP32 | Pasó | Concordancia con referencia en CPU y gradientes finitos y no nulos para Q, K y V |
| Entrenamiento CPU FP32 | Pasó | Forward, cross-entropy, backward, actualización de pesos en el primer paso AdamW y gradientes finitos. Pérdida 1,3162116 → 0,0040659 en 24 pasos |
| Checkpoint CPU FP32 | Pasó | Estado de modelo y optimizador recuperados, con igualdad de salida y del estado verificado |
| Benchmark CPU FP32 | Pasó | Cuatro casos, cinco mediciones por caso después del calentamiento |
| Análisis estático y pruebas unitarias | Pasó | Ruff, sintaxis Bash y PowerShell, 3 pruebas pytest y `pip check` |
| Ubuntu, GPU, transferencia CPU↔GPU, precisiones GPU | Pendiente | Instalación elevada de WSL y arranque de Ubuntu requeridos |
| Temperatura y VRAM libre desde HIP | Pendiente | AMD SMI Windows devolvió `Invalid platform` o avisos de WMIC. La VRAM dedicada de DxDiag sí está inventariada |

Matmul FP32 de 512 × 512 y atención causal sintética. Las cifras son medianas de pared en Windows y dependen del equipo y del estado del sistema. RSS es muestreada. VRAM queda sin valor para CPU.

| Batch | Secuencia | Matmul (ms) | GFLOP/s | Forward (ms) | Backward (ms) | AdamW (ms) | RSS (MiB) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 32 | 0,8713 | 308,086 | 0,0987 | 0,1556 | 0,1349 | 259,75 |
| 1 | 128 | 0,9289 | 288,982 | 0,1679 | 0,2658 | 0,1365 | 260,44 |
| 4 | 32 | 0,8775 | 305,909 | 0,1380 | 0,2218 | 0,1353 | 260,44 |
| 4 | 128 | 0,8827 | 304,107 | 0,3818 | 0,6335 | 0,1359 | 260,77 |

Evidencia cruda en `artifacts/host-windows.json`, `artifacts/wsl-preflight.jsonl`, `artifacts/pytorch-gpu-negative.jsonl`, `artifacts/smoke-windows-cpu-final.jsonl` y `artifacts/benchmark-windows-cpu-final/` en JSON, CSV y Markdown. Estos datos respaldan la ejecución local de los diagnósticos de CPU. Conclusión experimental: continuar con prueba AMD al disponer de WSL.

## Decisiones técnicas

El candidato usa Ubuntu 24.04 y CPython 3.12, ROCm 7.2.1, ROCDXG 1.2.0 y PyTorch 2.9.1 de AMD. La guía de producción usa Adrenalin 26.2.2 como referencia. El driver encontrado tiene otra numeración y su compatibilidad concreta queda por medir. Conservar el controlador actual permite observar la configuración del equipo antes de evaluar cambios. Se prefirió ext4 para cómputo y almacenamiento intensivo y se eligió una prueba de CPU explícita para verificar el arnés durante el bloqueo WSL. La [matriz](../research/amd-wsl-compatibility.md) registra alternativas y el [presupuesto](../11_resource_budget.md) recoge límites sobre duración, RAM, VRAM, disco y concurrencia.

## Estado del repositorio y criterios pendientes

La base local se conserva en `main` con un commit de fundación y sin remoto configurado. La documentación publicada en el árbol local incluye acta, estrategia, investigación, ADR e informe. Los datos, checkpoints, entornos y resultados crudos se mantienen fuera del historial. Quedan pendientes la validación Linux operativa de los scripts, los paquetes exactos de WSL y AMD, detección HIP de la Radeon, entrenamiento GPU FP32 y precisión mixta, exploración BF16 condicional y mediciones GPU documentadas.

## Reanudación y próxima fase

Desde PowerShell elevado ejecuta `wsl.exe --install -d Ubuntu-24.04`, reinicia si Windows lo solicita y abre Ubuntu para crear el usuario Linux. Continúa en [Entorno y punto de reanudación](../06_environment_strategy.md), donde se describen la verificación posterior, el checkout ext4, la instalación AMD y los comandos de prueba. El riesgo inicial del controlador se resuelve verificando `/dev/dxg`, `rocminfo` y PyTorch antes de una carga limitada. Abre FASE 02 solo después de revisar los requisitos pendientes y recibir autorización explícita del propietario.
