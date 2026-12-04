# DATASET-0003 · primer tramo

Autorizado para inventario TRAIN de 1.000 M de tokens únicos, primer hito de 500 M y equilibrio EN/ES. Límites acumulados de 80 GB contabilizados, 200 GB de trabajo y al menos 300 GB libres en el volumen físico de Windows. El worker identifica ese volumen a partir del VHD registrado de Ubuntu y comprueba también ext4. Pausa de forma segura si el espacio físico, virtual o el diario dejan de permitir la operación.

## Manifiesto y elegibilidad

El [plan versionado](../../configs/data/gen02-intake.json) fija 50 shards de 20231101 EN/ES, revisión `b04c8d1ceb2f5cd4588862100d08de323dccfbaa`, tamaño y SHA-256 contrastados con el árbol del editor. La ficha del editor identifica CC BY-SA 3.0 y GFDL. El ingestador conserva atribución por artículo y enlaza al archivo fijado. Se autorizó la excepción del bloqueo heredado de Wikipedia exclusivamente para esos archivos; el filtro de benchmarks sigue activo. El tramo son 14,35 GB de cuerpos fijados antes de caché y cargos del diario. [Fuente primaria](https://huggingface.co/datasets/wikimedia/wikipedia)

Se reutilizaron 115.708 documentos TRAIN de GEN-01 con huellas y orden verificados, manteniendo avisos por documento. El filtro admite licencias Creative Commons explícitas y las rutas oficiales BOE/OGL ya revisadas para textos normativos. Excluye las etiquetas compuestas de dominio público sin revisión separada y los textos procedurales. Los documentos protegidos anteriores solo aportan metadatos y huellas de exclusión. Wikipedia nueva entra únicamente al inventario TRAIN, porque el archivo carece de enlaces completos de equivalencia entre idiomas. El catálogo agrupa, deduplica y pone en cuarentena conflictos.

## Piloto y arranque

| Idioma | Descarga nueva | Ritmo de transferencia | Documentos admitidos de 1.024 | Tokens TRAIN nuevos |
| --- | ---: | ---: | ---: | ---: |
| Inglés | 195,28 MB | 14,9 MB/s | 785 | 673.618 |
| Español | 215,69 MB | 43,7 MB/s | 842 | 663.745 |

La limpieza, deduplicación y tokenización desde caché verificada añadieron unos 37.400 tokens/s EN y 35.400 ES en estos lotes. El banco inglés anterior y el español anterior quedaron rechazados bajo el bloqueo heredado; también se conserva ese cargo. El corte al terminar el piloto registró **25.179.863 EN**, **49.750.168 ES**, unos **3,05 GB** locales y **78,445 GB** de saldo. Los contadores usan el BPE de referencia de 16.384 IDs. Se verificó la continuación del mismo catálogo, diario y cursores en un trabajador independiente.

El inventario total no equivale a un corpus seleccionado. Con el techo enciclopédico del 60 %, el límite equilibrado del corte piloto era solo **20.931.534 tokens**. Este tramo incorpora Wikimedia y por sí solo no puede cerrar 500 M equilibrados. Para el hito harán falta fuentes revisadas de texto no enciclopédico en ambos idiomas y cobertura de evaluación independiente. El trabajador termina al alcanzar su puerta de inventario, al agotar el presupuesto o al agotar este manifiesto; no certifica un corpus final.

## Operación

Desde PowerShell:

```powershell
wsl.exe -- bash -lc 'cd ~/src/llm-research-lab-oss && scripts/linux/data-gen02.sh status'
wsl.exe -- bash -lc 'cd ~/src/llm-research-lab-oss && scripts/linux/data-gen02.sh stop'
wsl.exe -- bash -lc 'cd ~/src/llm-research-lab-oss && scripts/linux/data-gen02.sh resume'
```

Un tramo posterior debe referenciar el SHA-256 previo, conservar íntegra la lista anterior y añadir fuentes revisadas. Para activarlo, pasar su ruta y SHA-256 autorizado a `resume`. La ampliación guarda una copia del diario, mantiene sus cargos y agrega capacidad sin reiniciar el catálogo.

## Incidente ciego de GEN-01

El paso 69.097 continúa congelado. El acceso fallido quedó sin métricas y conserva su recibo. Se corrigió la importación omitida en una copia del evaluador y se ejecutó la misma ruta de puntuación en CPU BF16 con ambos modelos fijados y dos textos sintéticos, ES y EN. Se comprobó ida y vuelta del tokenizador, resultados finitos y recibo original intacto. El evaluador corregido no se ejecutó sobre el ciego.
