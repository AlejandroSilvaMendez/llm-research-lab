# Reanudación administrativa de FASE 01

## Estado al 2 de diciembre de 2026

La elevación UAC se completó. El instalador activó `VirtualMachinePlatform` e instaló WSL 3.0.5.0 con kernel 6.18.58.1-1. Windows indicó que el componente de virtualización surtirá efecto tras reiniciar y el indicador de reinicio pendiente de Component Based Servicing está presente. La lista de WSL aún no muestra Ubuntu 24.04.

El log local `artifacts/wsl-install/20261202T2227080737Z.log` registra la salida de WSL. La primera versión del script propagó el código 0 de la instalación porque no reconocía el texto de reinicio devuelto. Se ajustó el detector para clasificar ese mensaje con código 3010. La FASE 01 sigue abierta.

Con autorización del propietario, Windows reinició a las 14:30:20 PST. WSL 3.0.5.0 respondió tras arrancar. Se completó la instalación separada de Ubuntu 24.04, registrada como WSL 2. Desde Linux se comprobó el kernel `6.18.58.1-microsoft-standard-WSL2` y la presencia de `/dev/dxg`. El controlador Windows observado fue `32.0.31044.16`. La comprobación posterior quedó en `artifacts/wsl-install/post-reboot-verification.log`.

La etapa APT base devolvió 0 e instaló o actualizó Python 3.12.3, Git 2.43.0, pip, venv y herramientas de compilación. El usuario completó el asistente interactivo y Windows registró el usuario Linux estándar con UID 1000. Con ello se desbloqueó la etapa APT de ROCm.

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
