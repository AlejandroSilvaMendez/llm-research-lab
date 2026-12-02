# Inventario Windows

Inspección del 2 de diciembre de 2026, hora de Los Ángeles. Fuentes locales: CIM, registro de Windows, DxDiag, WSL CLI, PATH y runtime de Codex.

| Elemento | Resultado |
| --- | --- |
| Windows | 11 Pro x64, 26H2, 26300.10075 |
| CPU | AMD Ryzen 7 7800X3D, 8 núcleos, 16 hilos |
| RAM | 2 × 16 GiB a 4800 según CIM. 31,16 GiB visibles y 20,81 GiB libres en la primera lectura |
| GPU dedicada | AMD Radeon RX 9060 XT, PCI VEN_1002 DEV_7590, WDDM 3.2 |
| VRAM física | 16 253 MB dedicados reportados por DxDiag, compatibles con la variante nominal de 16 GB |
| Driver dedicado | 32.0.31044.16; la edición comercial exacta de Adrenalin queda por verificar |
| GPU integrada | AMD Radeon(TM) Graphics, 485 MB dedicados por DxDiag, driver 32.0.21042.62 |
| Disco principal | Samsung SSD 990 PRO 1TB, 1 000 202 273 280 bytes físicos |
| Volumen C: | NTFS, 999 040 217 088 bytes totales; 927 291 232 256 bytes libres en la primera lectura |
| Virtualización | Firmware habilitado e hipervisor presente. CIM devuelve SLAT y VM monitor como false bajo el hipervisor. El arranque real de WSL 2 es la verificación pendiente |
| WSL | `wsl.exe` presente; `--version`, `--status`, `--list --verbose` y `--list --online` señalan que WSL no está instalado. Sin versión operativa ni distribuciones detectadas |
| Privilegios | Token de sesión sin elevación. `.wslconfig` ausente en el perfil examinado |
| Python global | Alias de Microsoft Store sin intérprete y sin lanzador `py`. Runtime de Codex reutilizado: Python 3.12.16 |
| Git y utilidades | Git for Windows 2.56.1.windows.1, Bash de Git, curl.exe, Winget y PowerShell |
| Compilación | CMake, Ninja, MSVC, gcc y pkg-config sin resultados en PATH; sin instalación MSVC localizada mediante el directorio habitual de vswhere |
| ROCm, HIP, PyTorch | hipcc y rocminfo sin resultados en PATH. amd-smi de Windows presente, devuelve `Invalid platform` o informa falta de WMIC. PyTorch ausente al inicio y luego instalado en el entorno local CPU |

La RAM libre y el espacio varían con el uso. DxDiag informa VRAM dedicada del adaptador de Windows. La VRAM visible y libre desde HIP queda pendiente hasta que Ubuntu arranque.
