# Presupuesto de recursos

Límites iniciales de operación para este PC de uso compartido. Se revisan con mediciones.

| Recurso | Límite inicial |
| --- | --- |
| RAM del proceso bajo prueba | 4 GiB RSS. Requerir al menos 8 GiB libres antes de empezar |
| GPU | Hasta 4 GiB reservados por PyTorch y al menos 6 GiB libres al inicio |
| Disco | 35 GiB de presupuesto operativo para Ubuntu, ROCm y el entorno Python durante FASE 01. Máximo 2 GiB para resultados y logs |
| Espacio libre | 100 GiB mínimos en el volumen que contiene WSL y 20 GiB libres dentro de Linux |
| Duración | 45 s por invocación supervisada y 4 hilos por defecto para las cargas CPU sintéticas |
| Simultaneidad | Una carga de diagnóstico a la vez dentro del mismo checkout. Cierra juegos y comprueba otros procesos GPU antes de correr |

El supervisor mide RSS del proceso hijo, cancela por tiempo o memoria y recupera el bloqueo al terminar. Los contadores del asignador PyTorch cubren memoria GPU asignada y reservada por esa corrida. El tamaño sintético está limitado y se comprueba el máximo reservado entre casos. La cuota de disco se revisa con `du` y `df` en Linux y espacio libre de C: y tamaño del VHDX en Windows. Conserva resultados antes de limpiar archivos con autorización.

Se revisó el límite preliminar de 20 GiB tras medir 11 GiB usados en Ubuntu con el wheel de AMD y antes de completar sus bibliotecas. APT informó 16,2 GB adicionales de instalación y 4,0 GB de descarga para las bibliotecas enlazadas por PyTorch. Se amplió el presupuesto operativo de instalación para cubrir ese pico. El presupuesto de resultados y el espacio libre mínimo siguen vigentes.

Monitorea temperatura si el controlador ofrece una lectura compatible mediante AMD SMI o el panel AMD en Windows. Anota la fuente y el valor, y cancela con Ctrl+C si el equipo muestra inestabilidad o temperaturas anormales respecto de su línea base. La temperatura queda sin lectura automatizada en Windows para esta auditoría. El proceso se aísla para liberar recursos al finalizar, incluso ante fallo de una operación.

`.wslconfig` permite fijar memoria, procesadores y swap a escala global de WSL 2. Medir primero. Aplicar cambios requiere evaluar el efecto sobre todas las distribuciones y reiniciar el entorno WSL tras cerrar sus trabajos. [Microsoft WSL](https://learn.microsoft.com/en-us/windows/wsl/wsl-config) · [Espacio del VHD](https://learn.microsoft.com/en-us/windows/wsl/disk-space).
