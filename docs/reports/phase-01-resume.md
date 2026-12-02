# Reanudación administrativa de FASE 01

**FASE 01 aprobada.** Se verificó un ciclo completo de entrenamiento neuronal en la RX 9060 XT mediante HIP sobre WSL 2. La documentación y el diseño experimental de FASE 00 conservan la aprobación provisional de dirección técnica.

## Estado al 2 de diciembre de 2026

La elevación UAC se completó. El instalador activó `VirtualMachinePlatform` e instaló WSL 3.0.5.0 con kernel 6.18.58.1-1. Windows indicó que el componente de virtualización surtirá efecto tras reiniciar y el indicador de reinicio pendiente de Component Based Servicing está presente. La lista de WSL aún no muestra Ubuntu 24.04.

El log local `artifacts/wsl-install/20261202T2227080737Z.log` registra la salida de WSL. La primera versión del script propagó el código 0 de la instalación porque no reconocía el texto de reinicio devuelto. Se ajustó el detector para clasificar ese mensaje con código 3010. La FASE 01 sigue abierta.

Con autorización del propietario, Windows reinició a las 14:30:20 PST. WSL 3.0.5.0 respondió tras arrancar. Se completó la instalación separada de Ubuntu 24.04, registrada como WSL 2. Desde Linux se comprobó el kernel `6.18.58.1-microsoft-standard-WSL2` y la presencia de `/dev/dxg`. El controlador Windows observado fue `32.0.31044.16`. La comprobación posterior quedó en `artifacts/wsl-install/post-reboot-verification.log`.

La etapa APT base devolvió 0 e instaló o actualizó Python 3.12.3, Git 2.43.0, pip, venv y herramientas de compilación. El usuario completó el asistente interactivo y Windows registró el usuario Linux estándar con UID 1000. Con ello se desbloqueó la etapa APT de ROCm.

La primera instalación de ROCm permitió identificar la RX 9060 XT (`gfx1200`) con `rocminfo`. La importación inicial de PyTorch falló con `libroctx64.so.4: cannot open shared object file`. El análisis con `ldd` identificó ROCTracer y otras bibliotecas HIP. El instalador ahora selecciona esas versiones desde el repositorio 7.2.1 y los diagnósticos añaden la ruta de bibliotecas de ROCm a su propio proceso. [AMD · biblioteca ROC-TX](https://rocm.docs.amd.com/projects/roctracer/en/docs-7.0.0/reference/roctx-spec.html).

La descarga separada de Ubuntu tuvo un error al escribir el log con una ruta relativa tras el reinicio. El comando de instalación devolvió 0 y se comprobó el registro de Ubuntu con una ruta absoluta para el log posterior. El venv Windows del informe inicial perdió su intérprete tras el reinicio. Las pruebas automatizadas y ambas mediciones comparativas se ejecutaron con el entorno WSL.

## Entorno verificado

| Componente | Versión o medición |
| --- | --- |
| Host | Windows 11 Pro 26H2, 26300.10075 y controlador Radeon 32.0.31044.16 |
| Subsistema | WSL 3.0.5.0, kernel 6.18.58.1-microsoft-standard-WSL2 |
| Distribución | Ubuntu 24.04.5 LTS, WSL 2, checkout Linux en ext4 |
| Python | 3.12.3, pip 24.0 en el venv |
| ROCm y puente | ROCm 7.2.1, ROCDXG 1.2.0 |
| PyTorch y Triton | Wheel AMD PyTorch 2.9.1+rocm7.2.1.lw.gitff65f5bc, Triton 3.5.1+rocm7.2.1.gita272dfa8 |
| HIP y dispositivo | HIP 7.2.53211-e1a6bc5663, RX 9060 XT (`gfx1200`), `cuda:0` |
| VRAM según HIP | 17 043 537 920 bytes totales y 16 449 998 848 libres al verificar |

Las versiones exactas de las dependencias principales APT están en [wsl-apt.versions.txt](../../configs/environment/wsl-apt.versions.txt) y las de Python en [wsl-rocm.lock.txt](../../configs/environment/wsl-rocm.lock.txt). La captura completa de paquetes se conserva con la evidencia local.

## Entrenamiento en GPU

**EXP-2026-12-02-002.** Con semilla 20261202, tensores sintéticos y pesos aleatorios, cada modo comprobó transferencia CPU↔GPU, matmul, reducción, activación, atención causal, forward, cross-entropy, backward, gradientes finitos y no nulos, actualización AdamW y recuperación exacta de estados de modelo y optimizador. Se comprobaron los dispositivos de tensores, salidas, pérdidas y gradientes. Se usaron referencias CPU explícitas para las comprobaciones numéricas.

| Modo | Pasos | Pérdida inicial | Pérdida final |
| --- | ---: | ---: | ---: |
| FP32 | 24 | 1,327543 | 0,002540 |
| FP16 mixto | 24 | 1,351905 | 0,003386 |
| BF16 mixto | 24 | 1,423234 | 0,009201 |

La prueba FP16 inicial produjo una diferencia de 0,0001459 frente a la referencia FP32. En este entorno ROCm, autocast dejó la pérdida en FP16. El diagnóstico conserva el forward en precisión mixta y fuerza FP32 en cross-entropy en GPU, con escalado de gradiente en FP16. Así se repitieron las tres pruebas con éxito. PyTorch advirtió que algunos kernels de atención rápida eran experimentales. La atención causal estándar pasó sin habilitarlos.

## Benchmarks CPU y GPU

Pasaron cuatro casos CPU FP32 y doce GPU repartidos en FP32, FP16 mixto y BF16 mixto, con batches 1 y 4, secuencias 32 y 128 y matmul 512 × 512. En batch 4 y secuencia 128, las medianas fueron:

| Backend | Matmul (ms) | Forward (ms) | Backward (ms) | AdamW (ms) |
| --- | ---: | ---: | ---: | ---: |
| CPU FP32 | 0,829 | 0,296 | 0,562 | 0,130 |
| GPU FP32 | 0,303 | 0,373 | 0,579 | 0,270 |
| GPU FP16 mixto | 0,127 | 0,450 | 0,558 | 0,440 |
| GPU BF16 mixto | 0,128 | 0,425 | 0,625 | 0,273 |

Pico observado del asignador PyTorch de 158,7 MiB asignados y 160 MiB reservados. El supervisor muestreó un máximo RSS de 2,25 GiB durante el benchmark GPU. Ubuntu reportó 25 GiB usados y 931 GiB libres. La temperatura no se midió. Los resultados describen lotes sintéticos pequeños, en los que la GPU aceleró el matmul y el paso FP32 completo resultó más rápido en CPU. Las salidas Markdown, JSON y CSV, verificaciones y logs se guardaron localmente en `artifacts/phase-01-amd/`.

Las pruebas unitarias, Ruff, `pip check` y la comprobación de sintaxis de los scripts pasaron. Se conserva la puerta de autorización para abrir FASE 02.

## Procedimiento administrativo

El instalador de Windows usa la elevación UAC de PowerShell 7 para preparar WSL 2 y Ubuntu 24.04. Conserva cada ejecución en un log separado dentro de `artifacts/wsl-install/`, con los comandos, sus salidas y sus códigos de salida. El script termina con código 740 si la sesión carece de elevación.

Desde PowerShell 7, en la raíz del repositorio:

```powershell
$installer = (Resolve-Path scripts/windows/install_wsl.ps1).Path
$arguments = @('-NoProfile', '-File', ('"' + $installer + '"'))
$process = Start-Process -FilePath (Get-Process -Id $PID).Path -Verb RunAs `
    -ArgumentList $arguments -WindowStyle Hidden -Wait -PassThru
$process.ExitCode
```

La opción `--no-launch` permite crear el usuario de Ubuntu en una sesión interactiva separada. Si el log indica `status=restart_required` o el script sale con código 3010, guarda el estado y solicita autorización para reiniciar. Después del arranque, verifica las versiones y la distribución. Si WSL responde y Ubuntu sigue pendiente, repite el instalador. Ante un fallo confirmado de descarga desde Store, añade `-WebDownload` a los argumentos del script para usar la descarga oficial alternativa.

AMD sigue documentando Ubuntu 24.04 para ROCDXG y la RX 9060 XT para ROCDXG 1.2.0 con ROCm 7.2.x. La compatibilidad efectiva del controlador encontrado se comprueba tras arrancar Ubuntu. [AMD · Radeon en WSL](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/install/installrad/wsl/howto_wsl.html) · [ROCDXG · matriz](https://github.com/ROCm/librocdxg#wsl-compatibility-matrix).

Continúa con [Entorno y punto de reanudación](../06_environment_strategy.md). [Microsoft · instalación](https://learn.microsoft.com/en-us/windows/wsl/install) · [Microsoft · opciones de WSL](https://learn.microsoft.com/en-us/windows/wsl/basic-commands#install).

El script `scripts/linux/install_wsl_dependencies.sh` admite las etapas `base` y `rocm` para el Ubuntu recién instalado. Usa la invocación administrativa oficial `wsl.exe -d Ubuntu-24.04 -u root --exec bash <ruta-WSL-del-script> <etapa>` desde la cuenta Windows propietaria de esa distribución. Registra ambos flujos de salida y el código por etapa en `artifacts/wsl-install/`. La etapa ROCm exige `/dev/dxg` y DXCore, verifica la suma del puente y simula la transacción APT antes de instalar.
