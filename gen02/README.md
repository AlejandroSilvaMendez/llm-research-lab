# GEN-02: componentes operativos

Copia saneada, sin datos, pesos, cachés ni materiales reservados, de los programas que preparan y supervisan GEN-02
(`control/` conserva la disposición del directorio de control: `p3b`, `p4b`, `p6`, `p6b`, `p6c`, `tools`, `work`
y `telemetry/scripts`). Se excluye de la comprobación de estilo del repositorio.

- Los identificadores personales se sustituyeron por genéricos (`p6b/acquire_net.py`, *User-Agent*).
- El lanzador exige la autorización del propietario, el recibo de corpus de `configs/train/corpus-authorizations.json`,
  telemetría térmica y código publicado en `main`; no arranca sin ellos.
- Las huellas selladas de la pasada sobre DATASET-0001, los libros de GPU y las cachés no se publican.
- La comprobación de solapamiento usó ventanas de 13 palabras normalizadas, no el criterio de 13 tokens de WP3.
