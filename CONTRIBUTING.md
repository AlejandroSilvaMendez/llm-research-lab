# Contribuir

Revisa la fase activa en README y limita los cambios a su alcance. Documenta las decisiones relevantes como ADR y conserva la trazabilidad de cada medición en la plantilla experimental. Mantén los datos y resultados voluminosos en las ubicaciones excluidas de Git.

Desde la raíz y con el entorno activo, ejecuta `python -m ruff check` y `python -m pytest`. Para cambios de diagnóstico, ejecuta los puntos de entrada del backend que corresponda y registra los omitidos. Comprueba sintaxis PowerShell y Bash en cambios de scripts. Sigue el procedimiento y los límites de recursos del laboratorio. Actualiza el historial cuando cambie el comportamiento.
Para ejecutar la suite completa junto con los tests de Data Engine, prepara el intérprete de datos indicado en la guía. Puedes reutilizar pytest del venv anterior para ejecutar las pruebas offline:

```bash
PYTHONPATH=src:.venv/lib/python3.12/site-packages artifacts/.venv-data/bin/python -m pytest
.venv/bin/ruff check
artifacts/.venv-data/bin/python -m pip check
```

Las pruebas de adquisición real se ejecutan por separado mediante el piloto. [CLI de datos](docs/data-engine.md)
