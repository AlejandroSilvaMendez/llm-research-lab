# FASE 09 · Revisión científica de GEN-00 y diseño de GEN-01

2 de diciembre de 2026. Responsable: Claude Code. Base `50086e2`. El propietario autorizó adelantar FASE 09 y diferir FASE 08; criterios del [issue #8](https://github.com/AlejandroSilvaMendez/llm-research-lab/issues/8) con la aprobación de dirección del [issue #7](https://github.com/AlejandroSilvaMendez/llm-research-lab/issues/7). [Fuentes de datos](../research/gen01-data-sources.md) · [Estimaciones](design/gen01-estimates.json) ([cálculo](../../scripts/design/gen01_estimates.py)) · [Referencia congelada de GEN-00](design/gen00-baseline.json)

**Es una propuesta.** No se implementó GEN-01, no se descargó ningún corpus, no se usó la GPU, no se entrenó y no se reabrió test. Requiere revisión de dirección técnica y autorización del propietario antes de cualquier subfase. Las cifras de GEN-01 son estimaciones, no mediciones.

## 1. Resumen de la propuesta

| Elemento | Propuesta |
| --- | --- |
| Modelo | Decoder de **46.936.576 parámetros** (B): d=512, 12 capas, 8 cabezas, FFN 1.408, BPE 16.384, contexto 512, pesos aleatorios propios |
| Datos | DATASET-0002: **250 M de tokens únicos** de train, 50 % EN y 50 % ES, seis dominios |
| Entrenamiento | 750 M de tokens (3 épocas, unos 16 por parámetro); **8 a 24 horas** de GPU estimadas |
| Presupuesto GPU total | Tope acumulado de **40 h** con controles y evaluación; unos 3 a 14 kWh; 0 USD en servicios |
| Evaluación | Conjunto ciego nuevo, comparación con GEN-00 en bits por byte, repetición, juicio humano ciego y pruebas lingüísticas |
| Conversacional | Solo si GEN-01 supera una puerta predefinida; FASE 08 sigue diferida |

## 2. Diagnóstico de GEN-00

### Hechos medidos

| Área | Medición |
| --- | --- |
| Datos (FASE 02) | 31.380 documentos de train, 99 MB, solo Wikipedia 2023, 50/50 por bytes |
| Tokenización (FASE 03) | BPE 8.192: 3,45 bytes/token; 16.384 usa 10,6 % menos tokens en validation |
| Modelo (FASE 04) | 6,92 M de parámetros, contexto 512 |
| Entrenamiento (FASE 06) | 29,05 M de tokens de contenido de train (4,2 por parámetro), 2,64 épocas y 76,9 M de tokens de entrada procesados (11,1 por parámetro); 70 k tokens/s, 2,97 GiB, máximo 61 °C; la pérdida seguía bajando despacio al terminar |
| Pérdida (FASE 07) | Validation 3,445 y test 3,450 nats (IC 95 % 3,420–3,481); test 1,451 bits/byte frente a 2,348 del bigrama y 3,111 del unigrama |
| Por idioma | Test EN 3,534 y ES 3,364 nats; 1,504 y 1,397 bits/byte (textos distintos) |
| Generación | Greedy: 76 % de 4-gramas repetidos de media y 16/16 salidas mayormente repetidas. Muestreo (T 0,8): 7 %, con texto sin sentido o falso |
| Hechos | 2/20 generando (3–30 %); 11/20 eligiendo entre 4 (34–74 %), con sesgo de longitud |
| Solapamiento | 0 documentos idénticos entre splits; 1,02 % de ventanas de 32 tokens de test en train |

### Hipótesis sobre las causas (no demostradas)

| Hipótesis | Por qué es plausible | Cómo se distinguiría |
| --- | --- | --- |
| Pocos datos únicos | 29 M de tokens es muy poco; la brecha train–validation creció a 0,15 nats | E1: mismo modelo y mismos tokens de entrenamiento con DATASET-0002 |
| Corpus de un solo género | Las salidas imitan plantillas de Wikipedia («Referencias», «Enlaces externos») | E1 y evaluación por dominio |
| Capacidad | 6,9 M limita lo que puede retener | E3 frente a E1 con los mismos tokens |
| Presupuesto de entrenamiento | La pérdida no se había estabilizado y el calendario terminó | E4 frente a E3 |
| Tokenizador | Vocabulario pequeño, secuencias más largas | E2: solo cambia el tokenizador |
| Decodificación | Los bucles greedy son frecuentes en modelos débiles; el muestreo reduce repetición, no el sinsentido | Misma batería con decodificaciones fijadas antes; no corrige falsedades |
| Contexto de 512 | Posible límite en documentos largos; no hay evidencia de que sea la causa dominante | Control opcional a 1.024 |

No se atribuyen los fallos a una sola causa. Ningún resultado de GEN-00 permite predecir la calidad de GEN-01.

### SFT sobre GEN-00 como control

No se recomienda ahora. El postentrenamiento enseña formato de turnos y estilo de respuesta, y puede transmitir algo del contenido de sus ejemplos, pero con pocos datos y un modelo que apenas mantiene un tema no cabe esperar conocimiento ni coherencia. Un control pequeño (miles de diálogos de OASST2, menos de una hora de GPU) tendría sentido más adelante solo para **validar la tubería de conversación** antes de aplicarla a GEN-01, nunca como producto. Requeriría autorización aparte.

## 3. GEN-00 como referencia inmutable

[El inventario](design/gen00-baseline.json) fija los hashes de los checkpoints inicial (`69fd8578…`) y final (`74d592be…`), el tokenizador (`b87a13c5…`), DATASET-0001, configuraciones, protocolo, prompts y métricas. En esta fase se añadió una copia protegida de solo lectura del checkpoint final junto a la del inicial. No se modificaron pesos ni se borró nada. El motor, la CLI y la página local siguen funcionando con el pin de [`configs/inference/gen00.json`](../../configs/inference/gen00.json). El test antiguo queda consumido: no entra en entrenamiento, selección ni como prueba ciega.

## 4. Datos: DATASET-0002

### Escenarios

| Tokens únicos de train | Texto UTF-8 (BPE 16.384) | Caché de IDs | Épocas | Tokens entrenados | Por parámetro (B) | Horas GPU estimadas |
| --- | --- | --- | --- | --- | --- | --- |
| 100 M | 0,39 GB | 0,2 GB | 4 | 400 M | 8,5 | 4–13 |
| **250 M (recomendado)** | 0,97 GB | 0,5 GB | 3 | 750 M | 16 | 8–24 |
| 500 M | 1,94 GB | 1,0 GB | 2 | 1.000 M | 21 | 10–32 |

Los bytes por token (3,87) se midieron en DATASET-0001; en texto diverso pueden cambiar. 100 M deja el modelo mal alimentado. 500 M se acerca más a la regla de 20 tokens por parámetro, pero duplica la adquisición y depende de fuentes en español aún no verificadas. 250 M con 3 épocas queda dentro de la zona donde repetir datos cuesta poco y multiplica por 8,6 los datos únicos de GEN-00. Si el piloto muestra holgura y el benchmark buen ritmo, ampliar a 500 M antes de congelar el corpus.

### Mezcla propuesta (millones de tokens de train)

| Dominio | EN | ES | % del total | Fuentes previstas |
| --- | --- | --- | --- | --- |
| Enciclopedia | 40 | 55 | 38 | Wikipedia |
| Libros y prosa | 30 | 35 | 26 | Common Pile; Wikisource y Common Corpus en ES |
| Ciencia | 25 | 15 | 16 | PubMed y arXiv; Common Corpus ciencia abierta; SciELO si se verifica |
| Educativo y explicativo | 15 | 5 | 8 | LibreTexts, PressBooks, OERCommons; Wikilibros y Wikiversidad |
| Gobierno, legal y debates | 10 | 10 | 8 | USGPO y Hansard; BOE y colección legal de Common Corpus |
| Matemáticas | 5 | 5 | 4 | Generadores procedurales y artículos de matemáticas |
| **Total** | **125** | **125** | **100** | |

La paridad es por tokens; se informará también por bytes y documentos. El **español educativo y científico es el punto débil**. Regla de reserva fijada de antemano: si una celda no se cubre con fuentes verificadas, se rellena con libros o Wikipedia del mismo idioma, la enciclopedia no supera el 60 % de un idioma y la desviación se publica. Ninguna fuente individual supera el 45 % del total. Conversaciones humanas no entran en el preentrenamiento: se reservan para SFT.

### Adquisición y almacenamiento

| Límite propuesto | Valor |
| --- | --- |
| Piloto de viabilidad | 5 GB de descarga |
| Corpus completo, incluido el piloto | 60 GB de transferencia |
| Almacenamiento (crudo, procesado, cachés) | 120 GB |
| Checkpoints y evidencia de GEN-01 | 40 GB |
| Espacio libre mínimo | 300 GB (hoy: 925 GB en la unidad de WSL y 833 GB en `C:`) |
| Coste | 0 USD |

Cada fuente se fija por revisión y SHA-256 antes de usarse. El piloto debe medir, por fuente: licencia efectiva por documento, rendimiento tras filtros, bytes por token, calidad de OCR, proporción de idioma y coste real de extraer español de Common Corpus.

### Limpieza, privacidad y sesgos

- **Deduplicación:** hash exacto del texto normalizado y MinHash con LSH sobre 5-gramas de palabras (128 permutaciones, umbral 0,8) sobre **todo** el corpus, entre fuentes y entre splits. No detecta traducciones; se declara.
- **Calidad:** idioma, proporción de letras, líneas repetidas, longitud, basura de OCR (proporción de palabras de diccionario construido con train) y cuotas por obra.
- **Privacidad:** correos, teléfonos, documentos de identidad, direcciones y URLs; excluir fuentes dominadas por personas privadas (anuncios oficiales, foros, correo). Los filtros son heurísticos.
- **Sesgos medibles:** distribución por fuente, dominio, idioma y época; peso del material anterior a 1929; términos de género y gentilicios. Se informa, no se garantiza neutralidad.

### Splits y conjunto ciego nuevo

1. **Antes de construir**, se congela el protocolo con una sal cuyo hash se publica.
2. La unidad de separación es el **grupo de origen**: artículo e idioma, obra, DOI, sesión o norma. Los casi duplicados se unen en un mismo grupo antes de asignar.
3. Asignación por hash(sal, grupo): train 96 %, validation 2 %, **ciego 2 %** (unos 5 M de tokens, con cuotas mínimas por idioma y dominio).
4. **Exclusión respecto de DATASET-0001:** se descartan de GEN-01 todos los artículos presentes en los cuatro fragmentos fuente originales (EN 9 y 31, ES 4 y 10), identificados por título e ID de página desde los fragmentos crudos. Cubre train, validation y test antiguos **sin abrir el split de test**. Cuesta alrededor del 5 % de Wikipedia EN y el 15 % de ES, que siguen sobrando.
5. Excluir también los pasajes y artículos de origen de Belebele y XQuAD.
6. El ciego se tokeniza solo con el evaluador y se abre **una vez**, con modelo, checkpoint, decodificación y prompts ya congelados.

## 5. Tokenizador

BPE a nivel de byte propio, ajustado solo con train de DATASET-0002. Candidatos 8.192, 16.384 y 32.768, comparados en CPU sobre validation. Regla fijada antes de medir: adoptar 16.384 si usa al menos un 8 % menos tokens que 8.192; 32.768 solo si además ahorra un 8 % sobre 16.384, lo que obligaría a revisar el modelo porque su embedding ocuparía 16,8 M de parámetros. Todos caben en `uint16`. Entre tokenizadores distintos solo se comparan **bits por byte** sobre el mismo texto, nunca perplejidades.

## 6. Modelo

### Candidatos

Parámetros únicos: `V·d + L·(4d² + 3·d·ff + 2d) + d`, con embedding ligado.

| | GEN-00 | A · ancho | **B · equilibrado** | C · profundo |
| --- | --- | --- | --- | --- |
| d / capas / cabezas / FFN | 256/6/4/704 | 640/8/10/1.664 | **512/12/8/1.408** | 448/16/7/1.216 |
| Vocabulario | 8.192 | 16.384 | **16.384** | 16.384 |
| Parámetros | 6.917.376 | 49.162.880 | **46.936.576** | 46.348.736 |
| En el embedding | 30 % | 21 % | **18 %** | 16 % |
| MFLOP por token, forward (T 512) | 15,4 | 103,5 | **100,1** | 100,0 |
| VRAM reservada estimada, T 512 × 16 | 2,97 medida | 4,9–9,2 GiB | **5,4–10,0 GiB** | 5,8–10,9 GiB |
| VRAM reservada estimada, T 1.024 × 8 | — | 5,9–11,0 | **6,5–12,1** | 7,1–13,3 |
| Checkpoint con optimizador | 83 MB | 590 MB | **563 MB** | 556 MB |

**Elección propuesta: B.** Reparte mejor entre anchura y profundidad que A sin la memoria extra de atención y activaciones de C, mantiene cabezas de 64 y la misma arquitectura (RoPE, RMSNorm, SwiGLU, pre-norm, embedding ligado), así que reutiliza el decoder actual con otra configuración. A y C quedan como alternativas si el benchmark muestra otra cosa; no se entrenarán las tres.

**Contexto 512** como referencia. 1.024 solo si el benchmark confirma memoria y ritmo: con SDPA `MATH` la memoria de atención crece con T².

### Memoria y disco (B, T 512, microlote 16)

| Componente | Estimación |
| --- | --- |
| Pesos, gradientes y dos momentos de AdamW (FP32) | 0,70 GiB |
| Logits FP32 y su gradiente | 1,00 GiB |
| Matrices de atención en BF16 | 0,75 GiB |
| Activaciones intermedias | 1,13 GiB |
| Suma contada | 3,6 GiB |
| Reservada, con factor 1,5–2,8 | 5,4–10 GiB de 16 |
| RAM | Caché mapeada de 0,5 GB; referencias de bigrama de 16.384² unos 2–4 GB; WSL ofrece 15 GiB |
| SSD | Checkpoints cada 1.000 pasos: unos 15 GB para la corrida principal |

El factor se calibra con GEN-00, donde se contaron 1,1 GiB y se midieron 2,97. Límite de VRAM propuesto: 12 GiB, con microlote 12 u 8 como alternativa decidida en el preflight.

### Trabajo de ingeniería necesario

Caché KV en inferencia (sin ella, B generaría a unos pocos tokens/s en CPU); Data Engine v0.2 con adaptadores multifuente, MinHash y splits por grupo; caché de tokens para varios millones de documentos; evaluador del nuevo ciego; mejoras de supervisión (sección 8). Cambiar el motor altera la identidad de código: GEN-01 es una corrida nueva y GEN-00 no se reanuda.

## 7. Cómputo, tiempo y energía

Referencia medida: GEN-00 a 70.347 tokens/s equivale a unos 3,25 TFLOP/s efectivos de entrenamiento (3× forward). **No se extrapolan tokens/s linealmente**: se supone que B alcanza entre 0,8 y 2,5 veces esa eficiencia, lo que da **8.700–27.000 tokens de entrada/s**. Un modelo mayor suele aprovechar mejor la GPU, pero SDPA `MATH`, la memoria y la temperatura pueden impedirlo. El benchmark sintético decide.

| Corrida | Tokens | Horas estimadas |
| --- | --- | --- |
| Controles de 7 M (E1, E2, 2 semillas) | 4 × 77 M | 1,2–2 |
| B a 77 M (E3) | 77 M | 0,8–2,5 |
| Barrido corto de LR en B (3 × 25 M) | 75 M | 0,8–2,4 |
| **Principal B (E4)** | 750 M | **7,7–24** |
| Benchmark, calibración y evaluación | — | 1–3 |
| **Total** | | **12–34 h**; tope 40 h |

**Energía:** la placa tiene 160 W típicos; el consumo del sistema **no se ha medido**. Suponiendo 250–350 W en carga, la corrida principal serían 1,9–8,4 kWh y el total unos 3–14 kWh. La tarifa eléctrica no se conoce: coste incremental = kWh × tarifa. Servicios y API: 0 USD. Si se quiere una cifra real, se necesita un medidor de enchufe o la tarifa del propietario.

**Puerta de presupuesto:** si el benchmark mide menos de 7.000 tokens/s, o la principal proyecta más de 28 h, se detiene y se propone reducir tokens o modelo antes de entrenar.

## 8. Protocolo experimental

### Matriz

| ID | Modelo | Tokenizador | Datos | Tokens | Pregunta |
| --- | --- | --- | --- | --- | --- |
| E0 | GEN-00 sin cambios | GEN-00 | Validation y ciego nuevos | 0 | Línea base de generalización fuera de Wikipedia |
| E1 | Arquitectura GEN-00 (7 M) | GEN-00 | DATASET-0002 | 77 M | Efecto de la diversidad y cantidad de datos |
| E2 | 7 M, vocabulario nuevo | Nuevo | DATASET-0002 | 77 M | Efecto del tokenizador (se declara el cambio de parámetros) |
| E1s | E1 con otras 2 semillas | GEN-00 | DATASET-0002 | 2 × 77 M | Variabilidad entre semillas |
| E3 | B (47 M) | Nuevo | DATASET-0002 | 77 M | Efecto de la capacidad a igual presupuesto |
| E-LR | B | Nuevo | DATASET-0002 | 3 × 25 M | Elegir LR entre 3e-4, 6e-4 y 1e-3 por validation |
| **E4** | **B** | Nuevo | DATASET-0002 | **750 M** | Efecto del presupuesto; candidato GEN-01 |
| E5 (opcional) | B, contexto 1.024 | Nuevo | DATASET-0002 | por definir | Solo con memoria, presupuesto y una pregunta concreta |

Todas las comparaciones usan bits por byte sobre el mismo texto. E1 frente a E0 mezcla datos y exposición (77 M iguales a GEN-00), pero aísla la fuente de datos con modelo y tokenizador fijos. Las semillas se miden solo en el modelo barato; no demuestran la variabilidad de B. La selección se hace con validation; el ciego no se toca hasta el final.

### Preflight y benchmark sintético (subfase aparte)

Con tokens aleatorios, sin corpus: forward, backward y AdamW de B a T 512 y 1.024 y microlotes 8, 12 y 16; memoria reservada, ritmo sostenido 10 min, temperatura y paridad de reanudación. Máximo 30 min de GPU.

### Entrenamiento y seguridad

BF16 con parámetros y pérdida FP32; AdamW; microlote 16 × acumulación 4 (unos 32 k tokens por paso, unos 23.000 pasos en E4); calentamiento 1.000 pasos y coseno; validation fija cada 1.000 pasos y completa al cierre.

Se reutilizan supervisor, muestreador independiente y bloqueos. Mejoras necesarias, a implementar y probar antes de corridas de horas:

| Límite observado | Mejora propuesta |
| --- | --- |
| El supervisor no protege ante `SIGKILL` | Latido del supervisor que el motor exija; sin latido, parada con checkpoint |
| El muestreador dura como máximo 6 h | Sesiones de hasta 5 h, cada una con directorio de telemetría nuevo y reanudación verificada |
| `run.json` guardó un límite de inicialización | Separar el límite de sesión de la configuración guardada |
| Presupuesto de GPU en un registro externo | El motor lee el acumulado y se niega a superarlo |
| Reloj de WSL distinto del de pared | Registrar ambos |
| Sin cubrir suspensión y reinicio | Confirmar equipo activo; el propietario evita reinicios y actualizaciones durante la corrida |

Se mantienen 80 °C como límite duro y 75 °C de media durante 30 s, telemetría obligatoria y subida térmica gradual (10 min, 30 min, 1 h, y después sesiones). La temperatura de CPU sigue sin medirse. La excepción `RemoteSigned` autorizada para el muestreador debe **confirmarse de nuevo** para GEN-01.

**Criterios de parada:** no finitos, térmicos o de telemetría; ritmo sostenido por debajo del 70 % del benchmark; validation que no baja del unigrama del corpus nuevo en el primer 5 % del calendario; dos subidas consecutivas de validation superiores a 0,02 nats tras la primera época; presupuesto acumulado agotado. Sin reinicios ni cambios silenciosos.

## 9. Evaluación

| Métrica | Tipo | Detalle |
| --- | --- | --- |
| Bits/byte en el ciego, por idioma y dominio | **Primaria** | Mismo texto para GEN-00 y GEN-01; IC por remuestreo de grupos |
| Repetición en generación | Primaria | 4-gramas repetidos sobre al menos 100 prompts nuevos propios, greedy y un muestreo congelado |
| Juicio humano ciego | Primaria | El propietario compara 60 pares GEN-00/GEN-01 sin saber cuál es cuál: coherencia y relación con el prompt |
| Elección múltiple de hechos | Secundaria | Al menos 200 ítems propios por idioma o total; puntuación corregida por longitud (diferencia frente a un contexto neutro); IC de Wilson |
| MultiBLiMP ES y EN | Secundaria | Concordancia |
| Belebele y XQuAD | Informativa | Se espera rendimiento cercano al azar o bajo |
| Aritmética | Informativa | Sumas de 1 y 2 dígitos con exactitud exacta |
| Memorización | Secundaria | 500 prefijos de train: tasa de continuación exacta de 50 tokens; 32-gramas en todas las salidas |
| Privacidad, seguridad y sesgos | Informativa | Patrones de PII en salidas y plantillas pareadas; revisión humana. Sin certificación |

Prompts, ítems, decodificaciones y umbrales se congelan antes de abrir el ciego. Ningún modelo externo actúa como juez. El agente que desarrolla no puntúa coherencia.

### Puerta de mejora sobre GEN-00 (propuesta, a fijar antes de entrenar)

| Criterio | Umbral |
| --- | --- |
| Bits/byte en el ciego, en **cada** idioma | Al menos 15 % menor que GEN-00, con IC que excluya la igualdad (objetivo aspiracional: 25 %) |
| Salidas greedy con más de la mitad de 4-gramas repetidos | Como máximo 25 % (GEN-00: 100 % en su batería; se medirá de nuevo en la batería nueva) |
| Preferencia humana ciega | GEN-01 en al menos 45 de 60 pares |
| Elección múltiple corregida | Superior a GEN-00 con intervalos sin solape |
| MultiBLiMP | Al menos 80 % en ES y EN |
| Memorización literal | Informada y sin extracción de PII |

Los umbrales son juicio de diseño, no predicciones. Fallar la puerta es un resultado válido.

### Puerta hacia el postentrenamiento conversacional

Superar la puerta anterior y, además, que en una muestra revisada por el propietario las continuaciones mantengan el tema en la mayoría de los casos. Entonces, con autorización nueva, SFT con datos humanos con licencia (OASST2 filtrado ES y EN) y ejemplos propios, **sin profesores externos**. Objetivos: formato de turnos, distinguir instrucción de continuación, seguir órdenes simples y terminar con EOS. SFT no aporta por sí solo el conocimiento, el razonamiento ni la veracidad que falten al modelo base. 30–50 M parámetros **no permiten esperar un asistente comparable a uno comercial**.

## 10. Subfases y presupuestos

Cada una requiere autorización propia y entrega revisable.

| Subfase | Contenido | Descarga | GPU | Entrega y puerta |
| --- | --- | --- | --- | --- |
| G1.1 Piloto de datos | Verificar licencias por documento, medir rendimiento y español | ≤ 5 GB | 0 | Informe; ¿se cubren las celdas? |
| G1.2 DATASET-0002 | Data Engine v0.2, deduplicación, filtros, splits y ciego sellado | Saldo global tras G1.1 y reserva de evaluación | 0 | Manifiesto reproducible |
| G1.3 Tokenizador | Comparación y elección por la regla | 0 | 0 | Artefacto y hash |
| G1.4a Runner | Independencia local, simulación y pruebas de interrupción, presupuesto y recuperación | 0 | 0 | Validación CPU de independencia |
| G1.4b Arquitectura y benchmark | Configuración B, caché KV y benchmark sintético | 0 | ≤ 1 h | G1.4a aceptada y puerta de presupuesto |
| G1.5 Controles | E0, E1, E1s, E2, E3, E-LR | ≤ 1 GB de evaluación | ≤ 8 h | Decisión de LR y de continuar |
| G1.6 Entrenamiento principal | E4 por sesiones | 0 | ≤ 28 h | Checkpoints y curvas |
| G1.7 Evaluación | Protocolo congelado y ciego una vez | 0 | ≤ 3 h | Informe y puerta |
| G1.8 SFT (condicional) | Solo si pasa la puerta | ≤ 1 GB | por proponer | Autorización aparte |

Tope provisional acumulado de 40 h de GPU y 60 GB de transferencia para piloto, corpus y evaluación. Reservar margen de evaluación antes de G1.2.

### Se reutiliza y se construye

| Se reutiliza | Requiere trabajo |
| --- | --- |
| WSL, HIP, entornos y protocolo de relevo | Adaptadores de fuentes y MinHash |
| Decoder (otra configuración) | Caché KV |
| Motor, checkpoints, supervisor y muestreador | Latido, presupuesto en el motor y sesiones largas |
| Tokenizador BPE y su auditoría | Experimento sobre el corpus nuevo |
| Evaluador congelado, referencias de conteo, intervalos y solapamiento | Nuevo ciego, métricas de elección corregida, interfaz de comparación ciega |
| CLI y página local | Selector de modelo |

Es probable que G1.4 necesite alguna dependencia nueva; se justificará y pedirá en su momento.

## 11. Riesgos

| Riesgo | Impacto | Mitigación |
| --- | --- | --- |
| Español diverso insuficiente o caro de extraer | Alto | Piloto G1.1 y regla de reserva |
| Licencias heterogéneas o términos cambiantes | Alto | Revisión por fuente, exclusiones conservadoras, corpus y pesos privados |
| OCR histórico degrada calidad y sesga época | Alto | Filtros medidos, tope de libros antiguos |
| Rendimiento por debajo de lo estimado | Alto | Benchmark y puerta antes de comprometer horas |
| VRAM mayor que la estimada | Medio | Microlote menor; B antes que C |
| Decenas de horas: temperatura, reinicios, sensor | Alto | Sesiones, latido, subida gradual, checkpoints |
| Contaminación del ciego o de los benchmarks | Alto | Grupos, MinHash, exclusión de fuentes, sellado |
| Memorización y datos personales en un modelo mayor | Medio | Filtros, sondas de extracción, sin distribución |
| Mejora de pérdida sin texto útil | Alto | Métricas de generación y juicio humano como primarias |
| Juez humano único | Medio | Pares ciegos, rúbrica previa; se declara |
| Mantenimiento de la tubería con un solo equipo | Medio | Subfases cortas y reproducibles |

## 12. Decisiones que se piden

[Dirección aprobó provisionalmente el diseño](https://github.com/AlejandroSilvaMendez/llm-research-lab/issues/8#issuecomment-7367362921) y el propietario autorizó el [piloto G1.1](https://github.com/AlejandroSilvaMendez/llm-research-lab/issues/9). Las demás autorizaciones corresponden a sus respectivas subfases.

1. Aprobar o modificar: modelo B, 250 M de tokens, mezcla y topes.
2. Autorizar solo **G1.1, el piloto de datos** (hasta 5 GB, sin GPU) como siguiente paso.
3. Criterio sobre las fuentes pendientes: Parlamento Europeo, BOE y SciELO.
4. Opcional: facilitar la tarifa eléctrica si se quiere el coste en dinero.

## 13. Límites de esta propuesta

Las licencias se revisaron en páginas, tarjetas y búsquedas, no documento a documento; la página de permisos de Gutenberg estaba caída y algunos términos (OpenStax, AMD, Stack Exchange) proceden de resultados de búsqueda. No se midió el rendimiento, la memoria ni el consumo de B. Los volúmenes por idioma tras filtros son desconocidos hasta el piloto. Los umbrales de las puertas no tienen precedente interno. Las pruebas de esta fase solo verifican las fórmulas.
