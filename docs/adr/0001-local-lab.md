# ADR 0001 · Laboratorio local

Estado aceptado para el diseño. Validación operativa GPU pendiente. Fecha 2026-12-02.

Ubicar la base Git en un subdirectorio nuevo del espacio Windows y copiar únicamente su historial a ext4 cuando Ubuntu esté operativo. WSL 2 conserva Windows como principal y evita penalizar accesos intensivos en NTFS. Mantener el Python de Windows en un venv aislado permite verificar el arnés ahora con backend CPU explícito.

La ejecución sobre NTFS desde WSL es viable para revisión, pero se reservan ext4 y almacenamiento local para el entrenamiento. Windows nativo y Linux nativo se evaluaron como alternativas. El primero tiene limitaciones que dependen del stack AMD y el segundo requiere cambios de sistema fuera del encargo. Se adopta la combinación de producción Radeon 7.2.1 y ROCDXG documentada para la primera prueba, sujeta a confirmar el driver actual. Revisar tras obtener `/dev/dxg`, detectar HIP y ejecutar entrenamiento, o si AMD documenta un bloqueo reproducible en esa combinación.

La reanudación usa UAC para aislar la instalación administrativa en un proceso con un log y código de salida propios. Se eligió `--no-launch` para reservar la primera sesión de Ubuntu para la entrada interactiva de credenciales. La [guía de reanudación](../reports/phase-01-resume.md) registra el punto de continuación entre la instalación del host y las pruebas de cómputo.
