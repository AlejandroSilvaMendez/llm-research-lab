# ADR 0008 · Inferencia local y evaluación del conjunto reservado

- Fecha: 2 de diciembre de 2026
- Estado: aceptada en FASE 07, pendiente de revisión de dirección técnica
- Contexto: [issue #7](https://github.com/AlejandroSilvaMendez/llm-research-lab/issues/7) e [informe de FASE 07](../reports/phase-07.md).

## Decisiones

| Tema | Decisión | Alternativas y motivo |
| --- | --- | --- |
| Pesos | Se cargan del checkpoint de entrenamiento verificado contra un pin; no se crea otra copia | Exportar pesos duplicaría el artefacto que hay que custodiar |
| Intérprete | Python del entorno de datos con las bibliotecas del entorno HIP en `PYTHONPATH` | Instalar `tokenizers` en el entorno GPU cambiaría un entorno fijado |
| Caché KV | No se implementa | A 512 tokens la generación es utilizable (40 tok/s en CPU en el peor caso medido) |
| Evaluación | CPU FP32 | Viable en minutos, sin sensor ni excepciones, y reproduce validation de FASE 06 |
| Acceso a test | Módulo propio, con autorización explícita, caché separada y huella de pesos antes y después. `FragmentSet`, la caché de tokens y el experimento de tokenizador siguen rechazando test | Relajar las guardas de entrenamiento dejaría test al alcance de un ajuste |
| Congelado | Protocolo, prompts y código confirmados y publicados antes de generar y de abrir test; el evaluador exige árbol limpio | Fijar criterios después permitiría elegirlos según el resultado |
| Interfaz | Servidor de la biblioteca estándar en `127.0.0.1`, solo CPU, sin registro | Un servicio o un framework añadirían dependencias y superficie sin necesidad |

## Condición de revisión

GEN-01, otro tokenizador, longitudes de contexto que hagan necesaria la caché KV, o cualquier exposición fuera del equipo.
