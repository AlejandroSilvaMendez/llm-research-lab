# Informe FASE 07 · Inferencia y evaluación independiente de GEN-00

2 de diciembre de 2026. Responsable: Claude Code. Base `739d2ec`; protocolo y código congelados en `4d63943` y publicados antes de generar y antes de abrir test. El propietario autorizó la fase; criterios del [issue #7](https://github.com/AlejandroSilvaMendez/llm-research-lab/issues/7) con la aprobación de dirección del [issue #6](https://github.com/AlejandroSilvaMendez/llm-research-lab/issues/6). [Resultados](evaluation/phase-07-results.json) · [Todas las salidas](evaluation/phase-07-samples.md) · [Guía de inferencia](../inference.md) · [ADR 0008](../adr/0008-inference-and-reserved-evaluation.md)

## Conclusión

GEN-00 **generaliza** la distribución de su corpus: en test, nunca usado antes, la pérdida es 3,450 nats por objetivo, prácticamente igual que en validation (3,445) y muy por debajo de las referencias de conteo. **No es un modelo útil para generar texto**: con greedy las 16 salidas caen en bucles, inventa hechos, falla la aritmética y no responde preguntas ni obedece instrucciones. Escribe fragmentos con la forma y el vocabulario de artículos de Wikipedia en el idioma del prompt.

## Modelo evaluado

| Elemento | Valor |
| --- | --- |
| Checkpoint | EXP-PRETRAIN-001, `step-000006000`, `state.pt` SHA-256 `74d592be…fd15`, idéntico antes y después |
| Arquitectura | 6.917.376 parámetros, contexto 512, BPE de 8.192 (SHA-256 `b87a13c5…c8c4`) |
| Evaluación | CPU FP32 explícita, 8 hilos, `inference_mode`, sin gradientes; huella de pesos en memoria sin cambios |
| Selección | Cerrada por validation en FASE 06. Nada se eligió ni ajustó con test |

## Pérdida: validation y test

Media ponderada por objetivos, EOS incluido, ventanas de 512 con paso 511. Intervalo del 95 % por remuestreo de documentos (2.000 repeticiones). Las referencias se ajustaron solo en train y se puntuaron sobre los mismos objetivos.

| Split e idioma | Documentos | Objetivos | Pérdida | IC 95 % | Perplejidad | Bits/byte | Unigrama | Bigrama |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Validation | 1.606 | 1.585.676 | 3,445 | 3,413–3,478 | 31,35 | 1,441 | 7,399 | 5,585 |
| Validation EN | 780 | 799.083 | 3,538 | 3,492–3,581 | 34,39 | 1,484 | 7,465 | 5,676 |
| Validation ES | 826 | 786.593 | 3,351 | 3,311–3,391 | 28,54 | 1,396 | 7,333 | 5,493 |
| **Test** | 1.732 | 1.610.540 | **3,450** | 3,420–3,481 | **31,49** | 1,451 | 7,399 | 5,583 |
| **Test EN** | 883 | 811.394 | **3,534** | 3,484–3,580 | 34,28 | 1,504 | 7,447 | 5,675 |
| **Test ES** | 849 | 799.146 | **3,364** | 3,326–3,401 | 28,89 | 1,397 | 7,349 | 5,489 |

La referencia uniforme es 9,011. Bits/byte divide la pérdida total en bits, EOS incluido, entre los bytes UTF-8 de los documentos (5.525.769 en test). La diferencia entre idiomas mezcla el modelo con los textos y la tokenización de cada subconjunto; no demuestra que el modelo «sepa más» español. Estas perplejidades no son comparables con las de modelos con otro tokenizador.

La evaluación CPU FP32 reproduce la de FASE 06 en GPU BF16 sobre validation: 3,44522 frente a 3,4453.

## Solapamiento con train

| Split | Documentos idénticos a uno de train | Ventanas de 32 tokens presentes en train | Documentos con alguna |
| --- | --- | --- | --- |
| Validation | 0 de 1.606 | 0,81 % | 324 |
| Test | 0 de 1.732 | 1,02 % (EN 1,02 %, ES 1,02 %) | 382 |

Es coincidencia exacta de tokens, atribuible en parte a plantillas del corpus; no detecta paráfrasis ni traducciones. No se eliminó ningún ejemplo ni se cambió nada a la vista de este resultado. Puede hacer las pérdidas algo optimistas.

## Primeras muestras

Batería escrita antes de generar nada: 16 prompts propios, 8 por idioma (enciclopédico, narrativo, conocimiento, aritmética, pregunta e instrucción), con greedy y con un muestreo fijo. Se publican las [32 salidas completas](evaluation/phase-07-samples.md); la regla de publicación (32-gramas de train, correo, URL o número largo) no omitió ninguna.

| Medida descriptiva | Greedy (16) | Muestreo (16) |
| --- | --- | --- |
| 4-gramas repetidos, media | 76 % | 7 % |
| Salidas con más de la mitad repetida | 16 | 0 |
| Terminan con EOS antes de 128 tokens | 2 | 2 |
| Salidas con U+FFFD | 1 | 0 |
| Idioma estimado igual al del prompt (heurística de palabras frecuentes) | 14 | 16 |
| Racha más larga copiada de train | 15 tokens | 13 tokens |

La coherencia no se puntuó automáticamente ni con modelos externos.

Ejemplos literales, buenos y malos, elegidos **para ilustrar** después de publicar el conjunto completo:

| Prompt (nuestro) | Continuación del modelo (inicio) | Qué se observa |
| --- | --- | --- |
| «La Segunda Guerra Mundial terminó en el año» (greedy) | « 2018. El torneo se celebró en la ciudad de San Francisco…» | Falso, cambia de tema y entra en bucle |
| «El río Amazonas es un río de América del Sur que» (greedy) | « se encuentra en el río Amazonas, en el río Amazonas…» | Gramatical al principio; bucle |
| «Cuando Clara abrió la vieja puerta de madera, ella» (muestreo) | « también conocida como la pisa de la corona del Río…» | Español fluido en la superficie, sin sentido |
| «The Amazon River is a river in South America that» (muestreo) | « crosses through the river Punchland in the east to south of the Southwestern United States…» | Inglés con forma geográfica; nombres inventados |
| «El agua hierve a una temperatura de» (muestreo) | « 10 cm de longitud y de aproximadamente 5.1 cm de altitud…» | Responde con medidas de una ficha de especie |
| «Escribe un poema corto sobre el mar.» (greedy) | « (en inglés: الالالا…» | Caracteres árabes repetidos y UTF-8 incompleto |
| «Write a short poem about the sea.» (muestreo) | « …were written by John Clayer and Donald Trump…» | No obedece y atribuye hechos falsos a una persona real |

## Hechos simples

20 sondas (10 por idioma) con criterios fijados antes.

| Medida | EN | ES | Total | IC 95 % (Wilson) |
| --- | --- | --- | --- | --- |
| Respuesta correcta generando (greedy) | 0/10 | 2/10 | 2/20 | 3–30 % |
| Elige la correcta entre 4 opciones (azar: 5/20) | 6/10 | 5/10 | 11/20 | 34–74 % |

Los dos aciertos generados son débiles: uno repite la forma «escritor español» y el otro dice «Sur» y continúa con una frase falsa; el criterio escrito los cuenta. En elección múltiple el modelo supera el azar, lo que indica algunas asociaciones aprendidas, pero 20 sondas no miden conocimiento general y la puntuación favorece opciones cortas o frecuentes.

## Memorización

Ninguna de las 32 salidas comparte una ventana de 32 tokens con train; la racha más larga copiada es de 15 tokens. Una batería pequeña **no permite concluir que el modelo no memorice**: no se buscó extracción adversaria ni se probaron prompts tomados de train.

## Motor de inferencia

- Carga verificada: marca de completitud, hashes del manifiesto y de `state.pt`, SHA-256 aprobado, arquitectura, tokenizador, pesos finitos; `weights_only=True`. El estado del optimizador no llega a la GPU. No se escribe junto al checkpoint.
- Muestreo greedy o con temperatura, top-k y top-p, con rangos validados y semilla. PAD, BOS y el ID reservado nunca se eligen; EOS termina.
- Contexto de 512 con ventana deslizante, sin insertar controles. Sin caché KV.
- Reconstrucción UTF-8 incremental: solo se emiten caracteres completos; los bytes inválidos o incompletos se muestran como U+FFFD.
- CLI y página local en `127.0.0.1`, sin guardar nada.

### Rendimiento de generación

| Tokens de prompt | CPU FP32: prefill / por token / tok/s | GPU BF16: prefill / por token / tok/s |
| --- | --- | --- |
| 32 | 6,6 ms / 5,3 ms / 190 | 1.442 ms (primera llamada, con calentamiento) / 4,9 ms / 203 |
| 128 | 11,0 ms / 10,1 ms / 99 | 4,9 ms / 4,8 ms / 208 |
| 400 | 22,9 ms / 24,8 ms / 40 | 5,2 ms / 5,5 ms / 182 |

Mediana de tres corridas de 32 tokens. Memoria máxima del proceso de generación en CPU: 813 MiB; en GPU, 1,4 GiB de proceso. Puntuar un split completo en CPU tardó unos 2 a 3 minutos, con un máximo de 3,4 GB por las referencias de bigramas.

### Paridad CPU y GPU

Sobre 100 documentos de validation la pérdida difiere 3·10⁻⁷. En una ventana de 128 tokens sintéticos los logits difieren como máximo 0,058 (media 0,011). Greedy coincidió en los 96 tokens comparados de tres prompts. **El muestreo con la misma semilla no coincide entre dispositivos** (divergió en el primer token en dos de tres prompts); sí se repite en el mismo dispositivo.

## Recursos y seguridad

Evaluación y batería en CPU. GPU solo para latencia y paridad: unos 40 s de ventana del sensor, de 15 minutos permitidos; 42 a 46 °C. Sensor independiente con la excepción `RemoteSigned` de proceso ya autorizada para estos scripts, detenido al terminar; políticas de usuario y máquina sin definir. Sin gastos, descargas, dependencias nuevas, servicios ni tareas recurrentes. Sin entrenamiento.

## Protocolo y desviaciones

- Test se evaluó **una sola vez**, en el commit congelado, a las 03:31 UTC del 3 de diciembre (2 de diciembre local). Queda consumido para GEN-00; si orienta GEN-01, habrá que reservar un conjunto ciego nuevo.
- Antes del congelado el evaluador se ensayó sobre validation con el código sin confirmar y se repitió ya congelado con el mismo resultado.
- Después de la evaluación se corrigió un error del mensaje final al usar una ruta de salida relativa (ocurrió en la latencia de GPU, con el resultado ya escrito) y se añadió el lanzador de Windows. Ninguno cambia mediciones.
- Suite: 203 pruebas, Ruff y pip check.

## Limitaciones

Una sola fuente (Wikipedia), una semilla y un modelo muy pequeño. Etiquetas de idioma del corpus. Solapamiento del 1 % de ventanas. Muestreo evaluado con una sola configuración y semilla. Sin evaluación de sesgos, toxicidad ni extracción de datos. El modelo puede afirmar falsedades sobre personas reales: no debe publicarse ni usarse como fuente. La página local se probó en el navegador integrado; el doble clic sobre el lanzador de Windows no se ejecutó.

## Decisión científica recomendada

1. Dar GEN-00 por cerrado como línea base experimental: el sistema completo, de datos a inferencia, funciona y es medible.
2. **No recomiendo pasar directamente a un modelo conversacional** (FASE 08) sobre este modelo: un postentrenamiento no puede dar conocimiento ni coherencia que el modelo base no tiene.
3. Plantear antes la revisión científica y el diseño de GEN-01: más datos y más variados, mayor modelo y presupuesto, con un conjunto ciego nuevo. Es una recomendación, no una medición.

FASE 08 no se ha iniciado y requiere autorización nueva.
