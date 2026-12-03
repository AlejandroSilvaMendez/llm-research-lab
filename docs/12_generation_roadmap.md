# Hoja de ruta de generaciones

| Generación | Tamaño provisional | Enfoque y puerta |
| --- | --- | --- |
| GEN-00 · Proof of Concept | 5–10 M | Corpus reducido, tokenizador propio, pesos aleatorios, generación local básica y pipeline completo reproducible |
| GEN-01 · Experimental Model | 30–50 M | Diversidad de datos, variantes arquitectónicas, primeras comparativas y comprensión lingüística incipiente |
| GEN-02 · First General Language Model | 110 M | Datos web seleccionados, prioridad español e inglés, postentrenamiento conversacional y pruebas de conocimiento, razonamiento y sesgos |
| GEN-03 · Advanced Model | 250 M | Datos de mayor calidad y cantidad, optimización de arquitectura, herramientas y memoria documental |
| Posteriores | Por determinar | Aprendizaje continuo, sintéticos verificables, profesores licenciados, currículo adaptativo, automatización experimental y entrenamiento distribuido |

El [diseño cuantitativo de GEN-01](reports/phase-09-gen01-design.md) tiene [aprobación provisional](https://github.com/AlejandroSilvaMendez/llm-research-lab/issues/8#issuecomment-7367362921). El [piloto G1.1](reports/g1.1-data-pilot.md) y [su extensión G1.1b](reports/g1.1b-data-viability.md) aportan evidencia de fuentes. Dirección técnica [adoptó 150 M como objetivo inicial](https://github.com/AlejandroSilvaMendez/llm-research-lab/issues/10#issuecomment-7368894378). G1.2 dejó un [parcial tras fallar el primer hito](reports/g1.2-data-engine.md). G1.2r recupera Wikipedia con exclusiones verificadas y adquisición paginada por déficit. [Informe y puertas](reports/g1.2r-data-recovery.md). Los 250 M quedan como ampliación posterior y cualquier reducción del objetivo vigente requiere aprobación. La [hoja de ruta](../ROADMAP.md#gen-01) fija la validación CPU de independencia en G1.4a antes de arquitectura y benchmark GPU en G1.4b.

Cada escalado exige validar la generación anterior, reproducir el pipeline, estimar coste de datos y cómputo, revisar licencias y demostrar que hay presupuesto medido. Los tamaños son hipótesis revisables. La destilación, los profesores, la autonomía y los datos sintéticos masivos requieren investigación y autorización posterior.
