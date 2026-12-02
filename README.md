# llm-research-lab

Laboratorio local para construir un LLM de propósito general con pesos inicializados aleatoriamente. Esta etapa establece el proceso de investigación y prueba la infraestructura con tensores sintéticos.

| Fase | Estado |
| --- | --- |
| 00 · Project Foundation | Aprobada |
| 01 · Computational Laboratory | Aprobada. Entrenamiento verificado en la Radeon RX 9060 XT con WSL 2. |

- [Acta del proyecto](PROJECT_CHARTER.md), [requisitos funcionales](docs/01_functional_requirements.md) y [hoja de ruta](ROADMAP.md).
- [Reanudación de WSL, Ubuntu y ROCm](docs/06_environment_strategy.md) y [matriz de compatibilidad](docs/research/amd-wsl-compatibility.md).
- [Inventario Windows](docs/05_hardware_inventory.md), [auditoría inicial](docs/reports/phase-00-01.md) y [aceptación de FASE 01](docs/reports/phase-01-resume.md).
- [Protocolo experimental](docs/04_research_methodology.md), [plantilla](experiments/TEMPLATE.md) y [decisiones](docs/adr/README.md).

Los diagnósticos Python usan GPU AMD por defecto. Indica `--device cpu` para una ejecución independiente en CPU. Los resultados brutos se guardan en `artifacts/`; los informes revisados viven en `docs/reports/`.
