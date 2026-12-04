# CLI del Data Engine

Ejecuta los comandos desde el checkout canónico de Ubuntu. El intérprete de datos se aísla del venv ROCm.

```bash
python3 -m venv artifacts/.venv-data
artifacts/.venv-data/bin/python -m pip install -r configs/data/requirements.txt
export PYTHONPATH=src
python=artifacts/.venv-data/bin/python
"$python" -m llm_lab.data --help
"$python" -m llm_lab.data sources
"$python" -m llm_lab.data inspect-source wikimedia-wikipedia
"$python" -m llm_lab.data build --dry-run
"$python" -m llm_lab.data build --pilot
"$python" -m llm_lab.data build
"$python" -m llm_lab.data validate datasets/data-engine/DATASET-0001 --near
"$python" -m llm_lab.data stats datasets/data-engine/DATASET-0001
"$python" -m llm_lab.data sample datasets/data-engine/DATASET-0001 --split train
```

La opción global `--root` se escribe antes del subcomando. `--config` permite fijar una configuración externa. El plan piloto usa el primer fragmento ya seleccionado en cada idioma y hasta 4 MB limpios por idioma. Los archivos de entrada cacheados se reutilizan bajo la misma raíz. `resume` requiere la configuración, modo piloto si aplica y el mismo commit limpio. El motor mantiene una única ejecución por raíz. Salidas 0 para éxito, 1 para un fallo, 2 para sintaxis de CLI y 130 para interrupción interactiva. Conserva el staging en caso de interrupción. Una publicación existente se protege contra sobrescritura.

El adaptador solo consume páginas de artículo allowlisted y Parquet estático de la revisión indicada. HTTPS y SHA-256 verifican transporte y contenido. Las descargas se acotan por bytes de cuerpo, incluyendo los reintentos observados. No se mide tráfico de protocolo, cabeceras o buffering del sistema. Almacén, espacio libre, tamaño/documento y lotes se verifican durante el trabajo. La memoria se observa por RSS y se revisa en puntos del proceso, sin garantía de impedir un pico entre comprobaciones. Se trabaja por lotes de 128 documentos. Los logs registran contadores y códigos sin conservar los textos rechazados. Los cuatro fragmentos originales se mantienen temporalmente en caché local para reproducir el muestreo.

Normalización NFC, saltos LF, eliminación de controles Cc excepto tabulación y salto, recorte de finales y borde de líneas. Se conservan párrafos, acentos, números, símbolos y sangría. Entre otros filtros se usan 400–131.072 bytes, una fracción mínima de letras de 0,48, hasta 12 marcas de enlaces, HTML residual y patrones de repetición, publicidad y navegación. Idioma requiere al menos ocho ocurrencias de palabras funcionales y 85% de las coincidencias para el idioma dominante, con concordancia con la edición de origen. La puntuación es una heurística, no una probabilidad calibrada. Credenciales y PII se filtran por patrones conservadores. Es posible conservar información sensible no cubierta y rechazar ejemplos legítimos.

El [manifiesto](../configs/data/manifest.template.json) fija versiones, insumos, configuración, semilla, fases de ejecución, hashes y métricas. SHA-256 binario detecta cambios en bytes incluidos timestamps. El hash lógico cubre los IDs, hashes de texto y particiones en el orden determinista. Los splits se asignan por bytes dentro de cada idioma. El corpus se compone de fragmentos de hasta 1.500 filas, con compresión Zstandard en Parquet.

## Contrato para FASE 03

Usa `llm_lab.data.storage.documents(path, "train", language=None, columns=[...])` para iterar documentos secuencialmente. El segundo argumento se debe fijar a `train` en todos los consumidores que aprendan parámetros. La proyección admite `text`, `language`, `document_id`, `source_id`, `source_url`, `source_revision` y otros campos del esquema. `sample` permite estratificación por idioma con semilla y omite texto por defecto. `validation` se reserva para desarrollo de evaluaciones y `test` para evaluación final. Se conserva el ID completo del documento. Los bytes y caracteres solo informan tamaño de datos. El conteo real de tokens y la elección de vocabulario corresponden a una fase autorizada posterior.

## Data Engine v0.2 para DATASET-0002

En Ubuntu WSL, ejecutar desde el checkout canónico. La primera invocación debe contar con la autorización de la fase de datos.

    scripts/linux/data-v02.sh start --detach
    scripts/linux/data-v02.sh status
    scripts/linux/data-v02.sh stop
    scripts/linux/data-v02.sh resume --detach
    scripts/linux/data-v02.sh report
    scripts/linux/data-v02.sh verify

La versión de datos usa la política y el plan de G1.2, la caché verificada del piloto y un único escritor. El arranque desacoplado conserva el diario y los logs en Ubuntu, y no instala servicios ni tareas periódicas. Un apagado de WSL requiere reanudar. Ante una parada entre trabajos se confirma el avance anterior y se conserva un snapshot validable. El código impide modificar cuotas o benchmarks al reanudar. La opción de refresco de código se reserva a reparaciones auditadas con la misma política y el mismo plan, y conserva ambas huellas de compilación.

Los artefactos del corpus y las licencias por documento quedan en el directorio de trabajo excluido de Git. La salida pública agrega solo métricas y hashes. Los snapshots parciales carecen de aptitud para G1.3. La validación del ciego usa hashes y tamaños.

[ADR 0009](adr/0009-incremental-data-engine.md) · [Informe G1.2](reports/g1.2-data-engine.md)

## Operación adaptativa G1.2r

Utiliza el checkout Ubuntu y el entorno de datos existente. Los comandos operativos son:

    scripts/linux/data-recovery.sh start --detach
    scripts/linux/data-recovery.sh status
    scripts/linux/data-recovery.sh stop
    scripts/linux/data-recovery.sh resume --detach
    scripts/linux/data-recovery.sh report
    scripts/linux/data-recovery.sh verify

La migración conserva el catálogo y el snapshot de G1.2. El diario de adquisición es compartido y su prefijo se verifica por SHA-256. El bloqueo impide que G1.2 y G1.2r escriban simultáneamente. El manifiesto de migración enlaza la política anterior, el plan anterior y el nuevo registro permitido. Los catálogos, cursores, diarios y texto son locales, excluidos de Git.

La adquisición reanuda los cursores por fuente. Usa cuotas y déficit de TRAIN, licencia, procedencia, costes, cobertura y diversidad para decidir el siguiente hito. La opción de diagnóstico de reparación de código conserva el historial y no cambia la política ni el registro firmado por hash. En el parcial, conservar las decisiones y las particiones previas. Consultar solo metadatos y hashes del ciego tras sellar. No relanzar la adquisición para ignorar una puerta científica fallida.

[ADR 0010](adr/0010-adaptive-data-recovery.md) · [Informe G1.2r](reports/g1.2r-data-recovery.md)


## Consolidación flexible de DATASET-0002

Desde PowerShell, consultar el estado y los bytes de la descarga activa con:

```powershell
wsl.exe -- bash -lc 'cd ~/src/llm-research-lab && scripts/linux/data-flex.sh status'
```

En WSL, el mismo lanzador acepta `stop`, `resume --detach`, `report` y `verify`. El estado en vivo se consulta con `status`. `report` muestra el último informe al cierre o pausa. El informe final clasifica la salida como objetivo alcanzado, propuesta experimental para revisión o parcial. El proceso corre en CPU bajo el bloqueo compartido. La sesión desacoplada no prueba supervivencia ante cierre de WSL o reinicio del equipo.

La política congela tres dominios sustanciales por idioma, cada uno con al menos 1 M de tokens conservadores y 20 grupos TRAIN. Mantiene un máximo enciclopédico del 60 % por idioma y una diferencia entre idiomas de hasta un punto porcentual del total. Los objetivos por dominio y concentraciones quedan como indicadores. Validación y ciego exigen, cada uno y por idioma, 20 grupos, 256 KiB y dos dominios con al menos tres grupos y 16 KiB. Los dominios de evaluación insuficiente se identifican usando solo metadatos. El ciego nuevo conserva la regla de hash de grupos con sal versionada.

La adquisición prioriza shards de texto completo de la misma revisión de Wikimedia, excluye los cuatro shards históricos y respeta las exclusiones por origen. Los shards se reservan antes de descargar, se verifican por tamaño y SHA-256 y se confirman por lotes con cursor. Se registran atribución y licencia. Los nuevos textos Parquet se admiten solo en TRAIN porque el archivo carece de metadatos completos de equivalencias entre idiomas. Prosa, ciencia y educación reutilizan las rutas autorizadas y los controles del motor. El diario acumulado mantiene su límite de 45 GB y las reservas previas. [Política congelada](../configs/data/gen01-g12-flex.json) · [Fuente Wikimedia](https://huggingface.co/datasets/wikimedia/wikipedia) · [Servidores de descarga](https://huggingface.co/docs/hub/datasets-downloading)
