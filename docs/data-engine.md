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