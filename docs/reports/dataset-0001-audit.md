# Auditoría de DATASET-0001

Corpus local creado el 2 de diciembre de 2026. La fuente única es el derivado de Wikipedia en español e inglés, snapshot 20231101, revisión `b04c8d1ceb2f5cd4588862100d08de323dccfbaa`. El registro atribuye el texto a colaboradores de Wikipedia mediante URL e historial de cada artículo. Los cuatro SHA-256 de entrada y la licencia declarada CC BY-SA 3.0 están en el registro de fuentes. La [evaluación de fuentes](../research/data-sources.md) explica condiciones y excepciones de reutilización.

## Composición e integridad

Se procesaron 53.579 registros y 122.952.419 bytes de texto bruto. Se conservaron 34.718 documentos, 109.999.554 bytes limpios y 50.710.104 bytes de Parquet en 25 fragmentos. La longitud media fue de 3.168,37 bytes y la mediana de 1.683 bytes por documento. Inglés suma 17.399 documentos y 54.999.606 bytes. Español suma 17.319 documentos y 54.999.948 bytes. Los dominios son `en.wikipedia.org` y `es.wikipedia.org` respectivamente. Toda la distribución declarada usa CC BY-SA 3.0.

| Partición | Inglés, documentos / bytes | Español, documentos / bytes | % de bytes limpios |
| --- | ---: | ---: | ---: |
| train | 15.736 / 49.500.957 | 15.644 / 49.501.332 | 90,002% |
| validation | 780 / 2.747.971 | 826 / 2.723.525 | 4,974% |
| test | 883 / 2.750.678 | 849 / 2.775.091 | 5,023% |

Los fragmentos EN-00009, EN-00031, ES-00004 y ES-00010 aportaron aproximadamente 27,5 MB limpios cada uno. El validador releyó los 25 fragmentos, verificó esquemas, hashes e IDs, y comprobó cero intersecciones de identidad o contenido normalizado entre particiones. Reindexó 34.718 documentos publicados y obtuvo cero coincidencias aproximadas con el criterio de v0.1. El hash lógico `b8c163ca96652ba32c833d2c91f607f156c0b52237e8eff07de673e9c7537798` se reprodujo desde un checkout limpio y la caché verificada. La repetición no transfirió nuevos datos de corpus.

## Descartes

| Motivo | Documentos |
| --- | ---: |
| Demasiado corto | 12.650 |
| Idioma ambiguo o bilingüe | 4.217 |
| Duplicado aproximado | 1.719 |
| Posibles datos personales sensibles | 71 |
| Límite de cuota del fragmento | 67 |
| Líneas repetidas | 49 |
| Residuo HTML | 38 |
| Exceso de enlaces | 32 |
| Discrepancia de idioma | 7 |
| Proporción de símbolos | 7 |
| Demasiado largo | 3 |
| Texto corrupto | 1 |
| Duplicado exacto | 0 |
| Posible secreto | 0 |
| **Total** | **18.861** |

La tasa de descarte fue 35,20%. Los dos motivos lingüísticos sumaron 4.224 registros, 7,88% de los adquiridos. No aparecieron duplicados exactos ni secretos que coincidieran con los patrones en esta muestra real. Las pruebas locales verifican ambos casos con fixtures. El índice aproxima coincidencias de frases, por lo que hay falsos positivos y negativos posibles. La deduplicación específica para paráfrasis, texto multilingüe u otras fuentes queda fuera de este criterio.

## Inspección estratificada

Se seleccionaron dos artículos por idioma y por partición con semilla 20261202, doce en total. Se revisaron los comienzos y la estructura de líneas, sin incluir extractos en este informe. Aparecieron historia institucional y militar, biología, infraestructura, psicología, pintura, deporte, geografía, religión y cine. Los encabezados conservaron párrafos, acentos y nombres propios. Una entrada en español conservó su introducción con un término inglés y otra incluyó el nombre propio en galés. Las longitudes y la proporción de notas varían entre artículos. La muestra comprueba estructura y variedad observada, con cobertura limitada frente a los 34.718 documentos.

El corpus refleja un estilo enciclopédico y cobertura temática y geográfica desigual. Seleccionar fragmentos separados y grupos de filas sembrados reduce la dependencia del orden de exportación, con representatividad limitada por el snapshot, las ediciones y las cuotas. Los filtros pueden omitir PII y excluir texto válido, especialmente explicaciones breves o material bilingüe. La caché de originales se mantiene local y el motor no archiva las filas rechazadas como conjunto separado.

La evidencia vive en `artifacts/data-engine/EXP-DATA-003/`. El manifiesto, las estadísticas y la tarjeta generada se encuentran junto al corpus. [Protocolo CLI](../data-engine.md)