# Estado de llm-research-lab

Actualizado el 2 de diciembre de 2026. Último cierre técnico de datos en `f1861dd` y código de construcción en `4ff470a`, referencias de la historia saneada. El estado describe evidencia reproducida localmente y decisiones de dirección pendientes.

## Visión y objetivos

Construir un modelo de lenguaje general con pesos inicializados desde cero, datos trazables y evaluación reproducible. GEN-00 es el primer objetivo, con tamaño provisional de 5–10 millones de parámetros. El trabajo activo es establecer la colaboración privada, sincronizar código y documentación y entregar la evidencia de FASE 02 a dirección técnica.

| Fase | Estado |
| --- | --- |
| 00 · Fundación | Aprobada por dirección técnica |
| 01 · Laboratorio computacional | Aprobada por dirección técnica |
| 02 · Data Engine | Ejecución, aceptación técnica y reconstrucción verificadas. Auditoría de dirección técnica pendiente |
| 03 · Tokenizador propio | Pendiente de autorización explícita |
| 04–09 | Pendientes según [hoja de ruta](ROADMAP.md) |

No hay fases técnicas parciales abiertas al corte. La auditoría de FASE 02 es la puerta formal antes de FASE 03. La aprobación técnica local del pipeline no sustituye esa auditoría.

## Laboratorio y arquitectura

Windows 11 Pro con Ubuntu 24.04.5 sobre WSL 2. El checkout de desarrollo y entrenamiento vive en ext4 de Ubuntu. Hardware validado: Ryzen 7 7800X3D, 32 GiB de RAM, SSD de 1 TB y Radeon RX 9060 XT de 16 GB nominales. [Inventario](docs/05_hardware_inventory.md) · [Sincronización](docs/communication/SYNC.md)

Python 3.12.3, PyTorch AMD 2.9.1, ROCm 7.2.1 y ROCDXG 1.2.0 en el entorno GPU. El Data Engine v0.1 usa HTTPS, SQLite, SHA-256 y PyArrow 26.0.1 en un entorno separado. Incluye adquisición de fuentes fijadas, filtros de privacidad y calidad, deduplicación y almacenamiento Parquet. La lectura de documentos admite proyección y selección de idioma. [Entorno](docs/06_environment_strategy.md) · [Arquitectura](docs/03_system_architecture.md) · [ADR de datos](docs/adr/0002-data-engine.md)

## Evidencia verificada

- En FASE 01, 24 pasos de AdamW en la Radeon redujeron la pérdida FP32 de 1,327543 a 0,002540. Pasaron FP16 y BF16 mixtas, 4 casos de benchmark CPU y 12 de GPU. [Informe AMD](docs/reports/phase-01-resume.md)
- En FASE 02, DATASET-0001 alcanzó 109.999.554 bytes UTF-8 y 34.718 documentos. El balance de bytes fue prácticamente 50/50 entre inglés y español. La reconstrucción coincidió en hash lógico y particiones. Pasaron 15 pruebas, Ruff y pip check. [Informe](docs/reports/phase-02.md) · [Auditoría](docs/reports/dataset-0001-audit.md) · [Resumen del manifiesto](docs/reports/data/dataset-0001.manifest.json)
- Se conservan los detalles y métricas resumidas en el [índice experimental](experiments/INDEX.md). Las fuentes completas, logs y resultados pesados se conservan en el laboratorio.

## Puertas y riesgos

Dirección técnica debe revisar licencias, sesgos enciclopédicos, heurística de idioma y privacidad, falsos positivos de deduplicación y separación de evaluación. Tras autorizar FASE 03 se decidirán algoritmo, vocabulario y métricas de cobertura y round-trip. Solo se usará `train` para ajustar el tokenizador. Antes de GEN-00 prolongado quedan por caracterizar la temperatura y el rendimiento del Transformer futuro. [Gobernanza](docs/07_data_governance.md) · [Riesgos](docs/10_risk_register.md) · [Entrega vigente](docs/communication/HANDOFF.md)