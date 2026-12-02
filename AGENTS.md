# Instrucciones permanentes para agentes

Lee README, PROJECT_CHARTER, ROADMAP y la documentación de la ruta que vas a modificar. Respeta la fase activa y espera autorización explícita antes de empezar una posterior. Actualmente el alcance llega a FASE 02. Ubuntu en ext4 es el checkout canónico. Actualiza la copia local de Windows solo mediante fast-forward desde Ubuntu.

- Escribe código, identificadores y configuración en inglés y documentación de proyecto principalmente en español.
- Justifica dependencias nuevas y fija las versiones demostradas. Usa entornos aislados.
- Emplea pesos propios aleatorios para el modelo. Solicita autorización antes de usar pesos externos; el fine-tuning de un modelo de terceros no sustituye el preentrenamiento propio.
- Registra fallos, estados pendientes y límites de prueba. Identifica el backend en las evidencias y reporta cualquier ejecución CPU explícitamente.
- Etiqueta estimaciones, soporte publicado y mediciones por separado. Ejecuta las pruebas pertinentes antes de cerrar trabajo.
- Registra decisiones significativas como ADR. Actualiza documentación y CHANGELOG.
- Conserva compatibilidad con formatos y llamadas anteriores cuando sea razonable.
- Solicita autorización antes de operaciones destructivas o cambios sensibles. Respeta las restricciones del acta. No incluyas credenciales, datasets privados ni checkpoints masivos en commits.
