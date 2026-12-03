# ADR 0009 · Adquisición incremental y separación de DATASET-0002

Estado · Aplicada en G1.2. El corpus permanece provisional hasta superar las puertas del issue #11.

## Contexto

DATASET-0002 tiene un objetivo inicial de 150 M de tokens de contenido TRAIN. La producción debe continuar localmente, contabilizar transferencias por adelantado y conservar trazabilidad ante una interrupción. GEN-00 permanece congelado.

## Decisión

- Versionar un plan y una política congelados antes de asignar grupos. El libro de producción enlaza por SHA-256 la cuenta de 623.527.932 B del piloto. Registra reservas y fallos del nuevo tramo contra cada techo activo. La validación de la caché usa el SHA-256 del libro que la registró.
- Usar un único escritor en Ubuntu. SQLite WAL persiste los trabajos confirmados, los grupos, las decisiones y la deduplicación. La reanudación repite de forma idempotente un trabajo no confirmado. Verificar permisos y conservar procedencia privada por documento.
- Agrupar y deduplicar con hash exacto, MinHash de 128 permutaciones en 32 bandas, Jaccard verificado y enlaces de procedencia. Tratar DOI, obra/edición, curso, norma y Wikidata como señales de agrupación. Mientras falte un índice autorizado y verificable de orígenes de XQuAD y Belebele, poner en cuarentena Wikipedia y réplicas conocidas.
- Determinar 96/2/2 por hash de grupo y congelar su primera asignación. Una unión posterior con asignaciones incompatibles pone en cuarentena los grupos implicados. Medir con el BPE congelado solo TRAIN. Mantener validación y ciego fuera de esa ruta. La publicación local del ciego permite comprobar límites y hashes.
- Publicar snapshots content-addressed con manifiesto y procedencia fuera de Git. Usar `partial-*` si una puerta falla. Si una puerta pasa, el siguiente tramo se ejecuta sin interacción. Cada fallo conserva material y justificación para revisión.

## Consecuencias

La asignación de grupos da proporciones aproximadas por composición y puede desviarse para una muestra parcial. Exigir cantidades TRAIN estimadas con el extremo bajo 0,894 e informar la banda hasta 1,000. Las proporciones de país, revista, época y autoría dependen de la información trazable. La deduplicación léxica y las claves de procedencia son controles complementarios y dejan el riesgo de traducciones no enlazadas. El sellado local aplica permisos y verifica hashes. El dueño del host conserva acceso administrativo a su propio almacenamiento.

[Especificaciones](https://github.com/AlejandroSilvaMendez/llm-research-lab/issues/11) · [Entrega](../reports/g1.2-data-engine.md)
