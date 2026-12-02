# Estado de llm-research-lab

Actualizado el 2 de diciembre de 2026. Último cierre técnico de datos en `f1861dd` y código de construcción en `4ff470a`, referencias de la historia saneada. Dirección técnica aprobó FASE 02 para investigación local GEN-00, con limitaciones. [Decisión en el issue #1](https://github.com/AlejandroSilvaMendez/llm-research-lab/issues/1#issuecomment-7361687467)

## Visión y objetivos

Construir un modelo de lenguaje general con pesos inicializados desde cero, datos trazables y evaluación reproducible. GEN-00 es el primer objetivo, con tamaño provisional de 5–10 millones de parámetros. El trabajo activo es mantener la colaboración privada y registrar el cierre de la auditoría de FASE 02. FASE 03 espera autorización del propietario.

| Fase | Estado |
| --- | --- |
| 00 · Fundación | Aprobada por dirección técnica |
| 01 · Laboratorio computacional | Aprobada por dirección técnica |
| 02 · Data Engine | Aprobada por dirección técnica para investigación local GEN-00, con limitaciones |
| 03 · Tokenizador propio | Pendiente de autorización explícita |
| 04–09 | Pendientes según [hoja de ruta](ROADMAP.md) |

La auditoría contrastó remotamente documentación, código y métricas publicadas. Las pruebas y la reconstrucción se ejecutaron en el laboratorio local. Dirección técnica no las reejecutó de forma independiente.

## Laboratorio y arquitectura

Windows 11 Pro con Ubuntu 24.04.5 sobre WSL 2. El checkout de desarrollo y entrenamiento vive en ext4 de Ubuntu. Hardware validado: Ryzen 7 7800X3D, 32 GiB de RAM, SSD de 1 TB y Radeon RX 9060 XT de 16 GB nominales. [Inventario](docs/05_hardware_inventory.md) · [Sincronización](docs/communication/SYNC.md)

Python 3.12.3, PyTorch AMD 2.9.1, ROCm 7.2.1 y ROCDXG 1.2.0 en el entorno GPU. El Data Engine v0.1 usa HTTPS, SQLite, SHA-256 y PyArrow 26.0.1 en un entorno separado. Incluye adquisición de fuentes fijadas, filtros de privacidad y calidad, deduplicación y almacenamiento Parquet. La lectura de documentos admite proyección y selección de idioma. [Entorno](docs/06_environment_strategy.md) · [Arquitectura](docs/03_system_architecture.md) · [ADR de datos](docs/adr/0002-data-engine.md)

Codex y Claude Code comparten las instrucciones canónicas, el checkout WSL y los entornos validados. El trabajo alternado usa un responsable y un bloqueo de escritura por checkout. [Protocolo de relevo](docs/communication/AGENT_HANDOFF.md)

## Evidencia verificada

- En FASE 01, 24 pasos de AdamW en la Radeon redujeron la pérdida FP32 de 1,327543 a 0,002540. Pasaron FP16 y BF16 mixtas, 4 casos de benchmark CPU y 12 de GPU. [Informe AMD](docs/reports/phase-01-resume.md)
- En FASE 02, DATASET-0001 alcanzó 109.999.554 bytes UTF-8 y 34.718 documentos. El balance de bytes fue prácticamente 50/50 entre inglés y español. La reconstrucción coincidió en hash lógico y particiones. Pasaron 15 pruebas, Ruff y pip check. [Informe](docs/reports/phase-02.md) · [Auditoría](docs/reports/dataset-0001-audit.md) · [Resumen del manifiesto](docs/reports/data/dataset-0001.manifest.json)
- Se conservan los detalles y métricas resumidas en el [índice experimental](experiments/INDEX.md). Las fuentes completas, logs y resultados pesados se conservan en el laboratorio.

## Condiciones para la siguiente fase

- Cuando el propietario autorice FASE 03, comparar BPE a nivel de bytes con vocabularios de 4.096, 8.192 y 16.384. Ajustar solo con `train`, comparar en `validation` y mantener `test` cerrado hasta la evaluación final. Medir compresión por idioma, round-trip y coste paramétrico. Conservar el hash del corpus, las semillas, las versiones y los artefactos locales. El alcance del tokenizador excluye entrenamiento neuronal.
- El corpus permanece privado. Wikipedia 2023 es la única fuente. Los filtros lingüísticos y de privacidad son heurísticos y el sketch monolingüe de 24 hashes puede omitir paráfrasis y equivalencias multilingües. La licencia CC BY-SA 3.0 es la declarada por el derivado y la atribución se conserva por artículo. Revisar los derechos aplicables al corpus y a los pesos antes de cualquier distribución o comercialización.
- La telemetría térmica y el benchmark representativo del Transformer siguen pendientes antes de GEN-00 prolongado. [Gobernanza](docs/07_data_governance.md) · [Riesgos](docs/10_risk_register.md) · [Entrega vigente](docs/communication/HANDOFF.md)
