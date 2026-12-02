# Entorno y punto de reanudación

## Arrancar WSL 2

Usa el [instalador con elevación y registro](reports/phase-01-resume.md). El comando oficial que ejecuta es:

```powershell
wsl.exe --install -d Ubuntu-24.04 --no-launch
```

Si Windows solicita reiniciar, guarda el trabajo y solicita autorización. Después, abre Ubuntu 24.04 y crea el usuario Linux cuando se solicite. Si tras el reinicio la distribución sigue pendiente y WSL responde, repite el instalador con registro. Desde la raíz del repositorio, ejecuta las comprobaciones:

```powershell
wsl.exe --version
wsl.exe --list --verbose
pwsh -NoProfile -File scripts/windows/check_wsl.ps1
wsl.exe -d Ubuntu-24.04 --exec bash -lc "id && uname -r"
```

Usa PowerShell 7 (`pwsh`), comprobado en el equipo. La política de Windows PowerShell 5.1 impidió ejecutar el archivo durante la auditoría. Comprueba la versión 2 en la lista, la salida de `id` y `uname -r`, el montaje de Windows y el acceso a `/dev/dxg`. `curl` puede quedar pendiente hasta instalar la base. [Microsoft Introducción](https://learn.microsoft.com/en-us/windows/wsl/install) · [Canonical](https://ubuntu.com/wsl/docs/stable/howto/install-ubuntu-wsl2/).

## Preparar Ubuntu y mover el trabajo intensivo a ext4

En Ubuntu, con privilegios del usuario mediante sudo, revisa la transacción APT:

```bash
sudo apt update
sudo apt install git python3.12 python3.12-venv python3-pip curl wget build-essential pkg-config ca-certificates
mkdir -p "$HOME/src"
git clone --no-local -- "$WINDOWS_LAB_CHECKOUT" "$HOME/src/llm-research-lab"
cd "$HOME/src/llm-research-lab"
mkdir -p artifacts datasets checkpoints logs tmp .cache experiments/runs
bash scripts/linux/check_environment.sh
bash scripts/linux/setup_environment.sh
explorer.exe .
```

Usa un destino nuevo. Si el clon ya existe, entra en él y revisa su estado antes de actualizarlo. El clon local conserva código, configuración e historial. Desde Windows usa `\\wsl.localhost\Ubuntu-24.04\home\<usuario>\src\llm-research-lab`. Abre ese checkout para trabajar directamente en ext4. El remoto `origin` del clon apunta al repositorio Windows local.

Código en `src/`, `scripts/` y `tests/`. Documentación y resultados revisados en `docs/`. Datos, checkpoints, logs, resultados crudos, entornos, cachés y temporales permanecen como archivos locales excluidos de Git. La plantilla de experimentos se versiona y las corridas voluminosas se guardan en `experiments/runs/`. Vigila espacio real del host y del VHDX con la política de recursos. [Guía de ubicaciones de Microsoft](https://learn.microsoft.com/en-us/windows/wsl/setup/environment#file-storage).

## Instalar el espacio de usuario AMD

Revisa la [matriz](research/amd-wsl-compatibility.md) y comprueba el puente del host antes de instalar. Los comandos se ejecutan en la nueva distribución Ubuntu 24.04. Si hay una instalación ROCm previa, inventaría primero sus repositorios y paquetes. Este procedimiento instala librerías en Ubuntu y conserva el controlador de Windows.

```bash
cd "$HOME/src/llm-research-lab"
(
  set -euo pipefail
  test -c /dev/dxg
  test -r /usr/lib/wsl/lib/libdxcore.so
  stage="$(mktemp -d "$PWD/tmp/amd.XXXXXXXX")"
  curl -fL -o "$stage/amdgpu-install_7.2.1.70201-1_all.deb" \
    https://repo.radeon.com/amdgpu-install/7.2.1/ubuntu/noble/amdgpu-install_7.2.1.70201-1_all.deb
  curl -fL -o "$stage/rocdxg-roct_1.2.0_amd64.deb" \
    https://github.com/ROCm/librocdxg/releases/download/v1.2.0/rocdxg-roct_1.2.0_amd64.deb
  printf '%s  %s\n' \
    3ed9526719290cd8f590150dad8ea0f234fa779bea6a4c9a8449d7ae6b8cfb6e \
    "$stage/rocdxg-roct_1.2.0_amd64.deb" | sha256sum -c -
  sudo apt install "$stage/amdgpu-install_7.2.1.70201-1_all.deb"
  sudo apt update
  apt-cache policy rocm-hip-runtime rocminfo
  apt-get -s install rocm-hip-runtime rocminfo
  sudo apt install rocm-hip-runtime rocminfo
  sudo apt install "$stage/rocdxg-roct_1.2.0_amd64.deb"
  sudo ldconfig
)
```

Durante la revisión de APT confirma que ROCm procede del repositorio 7.2.1 y que el plan conserva el kernel y los controladores existentes. Usa solo la sección de alta del repositorio y paquetes de runtime de la guía AMD. Conserva las descargas en `tmp/` hasta registrarlas y limpiar el espacio con autorización. [AMD · alta del repositorio](https://rocm.docs.amd.com/projects/install-on-linux/en/docs-7.2.1/install/quick-start.html) · [AMD · paquetes de runtime](https://rocm.docs.amd.com/projects/install-on-linux/en/docs-7.2.1/install/install-methods/package-manager/package-manager-ubuntu.html#rocm-runtime-packages) · [Guía Radeon WSL](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/install/installrad/wsl/howto_wsl.html).

La variable de detección es la opción oficial de AMD para este runtime. Si `rocminfo` falla, registra el error y verifica primero el driver del host y el puente. Solicita autorización antes de cualquier cambio al driver Windows. Tras revisar el presupuesto del equipo, ejecuta en este orden:

```bash
(
  set -euo pipefail
  export HSA_ENABLE_DXG_DETECTION=1
  run="$(mktemp -d "$PWD/artifacts/wsl.XXXXXXXX")"
  bash scripts/linux/verify_rocm.sh --runtime-only | tee "$run/rocminfo.log"
  bash scripts/linux/setup_environment.sh --with-rocm-wheel
  bash scripts/linux/verify_rocm.sh | tee "$run/pytorch.log"
  .venv/bin/python scripts/diagnostics/system_report.py --output "$run/system.json"
  .venv/bin/python scripts/diagnostics/gpu_smoke_test.py | tee "$run/smoke.jsonl"
  .venv/bin/python scripts/diagnostics/benchmark.py --output "$run/benchmark"
  .venv/bin/python scripts/diagnostics/benchmark.py --device cpu --output "$run/benchmark-cpu"
  .venv/bin/python -m ruff check
  .venv/bin/python -m pytest
  .venv/bin/python -m pip freeze --all > "$run/packages-pip.txt"
  dpkg-query -W 'rocm*' 'hip*' rocminfo rocdxg-roct > "$run/packages-apt.txt"
)
```

Detente si un paso falla y registra el error al formular la hipótesis. Tras validar, lleva las versiones exactas de Python y APT y las dependencias resueltas a `configs/environment/` con su procedencia. Evita activar GPU y CPU en paralelo. [Presupuesto](11_resource_budget.md).

## Dependencias

| Prioridad | Componentes |
| --- | --- |
| Obligatoria actual | Git, Python 3.12, pip, venv, curl, wget, build-essential, pkg-config, utilidades Ubuntu, PyTorch, NumPy, psutil, filelock, pytest y Ruff. ROCm/HIP, ROCDXG y Triton de AMD para el backend WSL. |
| Opcional | CMake si hay compilación, validación de tipos si crece una API, PyYAML si se necesita formato YAML, TensorBoard si aparecen series de entrenamiento. |
| Futura | Datasets, PyArrow, Polars, zstandard y tqdm para procesamiento, Tokenizers en la fase de tokenización y SafeTensors al definir persistencia de modelos. |

El entorno CPU validado está fijado en [windows-cpu.lock.txt](../configs/environment/windows-cpu.lock.txt). `base-wsl.in` usa pins candidatos y `pytorch-rocm.in` referencias AMD. El lock completo WSL queda pendiente de una instalación y ejecución exitosas. La prueba Windows reutilizó el Python 3.12.16 incluido en Codex. Para reproducirla con ese intérprete o un Python x64 equivalente:

```powershell
& $python312 -m venv .venv-windows
$py = '.\.venv-windows\Scripts\python.exe'
& $py -m pip install --require-virtualenv -r configs/environment/windows-cpu.lock.txt
& $py scripts/diagnostics/verify_pytorch.py --device cpu
& $py scripts/diagnostics/gpu_smoke_test.py --device cpu
& $py scripts/diagnostics/benchmark.py --device cpu
```
