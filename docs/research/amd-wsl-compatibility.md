# Matriz AMD, WSL 2 y PyTorch

Consulta del 2 de diciembre de 2026. Se elige una combinación de producción con un camino de instalación publicado para RX 9060 XT. La compatibilidad del controlador instalado y los resultados de cómputo locales siguen pendientes.

| Capa | Selección | Evidencia |
| --- | --- | --- |
| Host | Windows 11 x64, virtualización habilitada | [Microsoft WSL](https://learn.microsoft.com/en-us/windows/wsl/install) · [Inventario](../05_hardware_inventory.md) |
| WSL | WSL 2 estable, versión exacta y kernel por registrar al instalar | [Microsoft](https://learn.microsoft.com/en-us/windows/wsl/install) · [ROCDXG](https://github.com/ROCm/librocdxg#prerequisites) |
| Distribución | Ubuntu 24.04 LTS x86-64 | [Canonical](https://ubuntu.com/wsl/docs/stable/howto/install-ubuntu-wsl2/) · [AMD WSL Radeon](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/install/installrad/wsl/howto_wsl.html) |
| GPU | Radeon RX 9060 XT, RDNA 4. Seleccionar por nombre en equipo con iGPU | [AMD matriz ROCDXG](https://github.com/ROCm/librocdxg#wsl-compatibility-matrix) |
| Adrenalin | 26.2.2 es la referencia de producción de la ruta ROCDXG de AMD. Probar el controlador instalado 32.0.31044.16 y registrar su procedencia y resultado antes de proponer cambios | [Notas Adrenalin 26.2.2](https://www.amd.com/en/resources/support-articles/release-notes/RN-RAD-WIN-26-2-2.html) · [Guía Radeon WSL](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/install/installrad/wsl/howto_wsl.html) |
| ROCm/HIP | ROCm 7.2.1, librerías de espacio de usuario | [Matriz WSL 7.2.1](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/compatibility/compatibilityrad/wsl/wsl_compatibility.html) |
| Puente | ROCDXG 1.2.0, DXCore y `/dev/dxg`. Para esa rama AMD pide `HSA_ENABLE_DXG_DETECTION=1` | [Matriz y Quickstart](https://github.com/ROCm/librocdxg) · [Release 1.2.0](https://github.com/ROCm/librocdxg/releases/tag/v1.2.0) |
| Python y PyTorch | CPython 3.12 y wheel AMD de PyTorch 2.9.1 para ROCm 7.2.1, con Triton del mismo conjunto | [Python en Ubuntu](https://ubuntu.com/developers/docs/reference/availability/python/) · [Wheels Radeon](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/install/installrad/native_linux/install-pytorch.html#option-a-pytorch-via-pip-installation) |
| Precisión | FP32, FP16 y mixta FP32/FP16 aparecen en la matriz WSL. BF16 se habilita después de demostrar operaciones y entrenamiento correctos | [Matriz WSL 7.2.1](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/compatibility/compatibilityrad/wsl/wsl_compatibility.html#pytorch-rocm-support-matrix) |

## Inferencia y entrenamiento

AMD describe el puente para cómputo, inferencia y entrenamiento. La detección de la GPU y el forward dan evidencia de ejecución. La aceptación requiere además backward, gradientes finitos, actualización AdamW y pérdida decreciente en este equipo. El soporte de ROCm 7.2.1 nativo para Windows documenta inferencia y excluye entrenamiento de ML, por lo que esa instalación no sustituye la prueba objetivo. En WSL, la interfaz `torch.cuda` se usa para HIP y se comprueba la versión de HIP y el adaptador seleccionado. [Guía WSL Radeon](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/install/installrad/wsl/howto_wsl.html) · [Limitaciones Radeon](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/limitations/limitationsrad.html) · [Semántica HIP](https://docs.pytorch.org/docs/main/notes/hip.html).

## Alternativas y límites

AMD mantiene una fila separada de WSL 7.2.1 con Adrenalin 26.1.1 y Radeon Software for Linux 25.10.1. Corresponde al empaquetado anterior; se sigue la guía específica de ROCDXG 26.2.2 y su matriz de puente. También se revisó la documentación unificada posterior y AMD documenta instalación WSL allí. Se mantuvo la ruta histórica de producción por su intersección explícita GPU, puente y wheel. Ubuntu 22.04 es alternativa publicada con otro wheel de Python. Linux nativo es una referencia documental y sale de las restricciones del sistema principal. [Matriz histórica WSL](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/compatibility/compatibilityrad/wsl/wsl_compatibility.html) · [Instalación unificada 7.14](https://rocm.docs.amd.com/en/docs-7.14.0/install/rocm.html) · [Matriz ROCm unificada](https://rocm.docs.amd.com/en/latest/compatibility/compatibility-matrix.html).

La escritura de `/dev/dxg`, enumeración correcta de los dos adaptadores y los contadores de memoria se validarán al arrancar Ubuntu. Las limitaciones de telemetría y perfiles dependen de la versión WSL del puente; registrar fuentes y dejar los campos sin valor si faltan. [ROCDXG · limitaciones](https://github.com/ROCm/librocdxg#known-issues-and-limitations).
