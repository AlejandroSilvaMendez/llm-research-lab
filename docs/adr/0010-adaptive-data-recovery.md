# ADR 0010 · Recuperación adaptativa de DATASET-0002

Estado · Aplicada por la autorización de G1.2r del issue #12.

## Decisión

- Mantener 150 M de tokens de contenido TRAIN, 75 M por idioma, la banda 0,894–1,000 y los hitos 10/50/100 % con topes acumulados de 5/20/45 GB. G1.2r continúa el diario de G1.2 y conserva las dos reservas globales.
- Hacer una migración explícita, con versión, autorización, SHA del plan y de la política anteriores, copia SQLite y enlace al snapshot lógico f0694f0e. El catálogo de recuperación contiene todos los registros válidos previos. Se conservan las asignaciones de grupo existentes. Confluir en un grupo con asignaciones incompatibles obliga a ponerlo en cuarentena.
- Levantar la cuarentena de Wikipedia para un adaptador que verifica licencia, revisión, procedencia, alias y atribución. Consultar primero metadatos de origen y consultar cuerpos únicamente para candidatos que superen esa exclusión. Aplazar XQuAD, Belebele y otros benchmarks sin origen independiente demostrable. Conservar el índice GEN-00 y el ciego nuevo propio.
- Sustituir las listas finitas de documentos por colas paginadas de catálogos permitidos. Ordenar por déficit de celda, con preferencia por español y turnos entre rutas de la misma celda. El trabajo confirma cursor, orígenes, admitidos y coste en un checkpoint. Un error recuperable conserva el saldo y el progreso, con reintentos acotados. El cierre definitivo de todas las rutas de una celda insuficiente hace inviable el hito, incluso si quedan rutas que producirían excedentes en otras celdas.
- Seleccionar un subconjunto TRAIN reproducible por idioma y dominio. El recorte de la lengua excedente actúa sobre el conjunto seleccionado. Los excedentes permanecen TRAIN en el inventario. Se aplican las puertas de cuota, diversidad, concentración y cobertura de validación y ciego sobre el resultado. El ajuste de la selección usa TRAIN.
- Congelar antes de la adquisición la sal de grupos nuevos. Guardar el ciego en almacenamiento local protegido por permisos, con validación posterior de tamaños y hashes. Se mantienen los límites de una partición por hash de grupo, de las traducciones no vinculadas y de los permisos locales frente al administrador del host.

## Alcance

La operación local consiste en `start`, `status`, `stop`, `resume`, `report` y `verify`. Se desacopla la sesión Linux sin instalar servicios ni crear tareas recurrentes. El cierre del host y el apagado de WSL quedan fuera de la prueba de independencia. La decisión preserva GEN-00 y excluye G1.3, G1.4a, ajustes de tokenizador y entrenamiento.

[Revisión técnica](https://github.com/AlejandroSilvaMendez/llm-research-lab/issues/11#issuecomment-7380841582) · [Autorización y alcance](https://github.com/AlejandroSilvaMendez/llm-research-lab/issues/12) · [Informe de recuperación](../reports/g1.2r-data-recovery.md)
