# ADR 0003 · Tokenizador byte-level BPE de 8.192 para GEN-00

Aceptado como resultado técnico de FASE 03 el 2 de diciembre de 2026, con auditoría de dirección pendiente. [Issue #2](https://github.com/AlejandroSilvaMendez/llm-research-lab/issues/2)

Se elige BPE a nivel de bytes con **8.192 IDs totales**. Se entrenaron 4.096, 8.192 y 16.384 desde un modelo vacío, con el mismo orden completo de `train` y parámetros comunes. Tokenizers permite alfabeto explícito, reversibilidad y serialización estable. Se conserva texto Unicode sin normalización destructiva, y los controles PAD/BOS/EOS/reservado tienen IDs estables con inserción explícita.

En `validation`, 8.192 reduce un **11,98 %** los tokens frente a 4.096, con mejoras en los dos idiomas. Pasar de 8.192 a 16.384 reduce un **10,63 %** adicional, pero duplica la tabla compartida y las dimensiones de salida. Para d=192 la tabla costaría 0,786 M, 1,573 M o 3,146 M de parámetros respectivamente. El punto intermedio ahorra secuencia frente a 4.096 y conserva más presupuesto para el resto de GEN-00. A d=256, 16.384 emplearía 4,194 M de parámetros antes de contar el resto del modelo.

La comparación usa el presupuesto orientativo de 5–10 M y no fija una arquitectura. La medida de bytes por token es propia de este corpus y bpe de 8.192 da 3,466 en español y 3,442 en inglés. No se impone paridad. El artefacto y la evidencia quedan en local, con hashes versionados en el [resumen agregado](../reports/tokenizer/phase-03-results.json). Una repetición del candidato de 8.192 produjo el mismo vocabulario, merges y JSON byte por byte. [Mediciones y límites](../reports/phase-03.md)
