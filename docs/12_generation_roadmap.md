# Hoja de ruta de generaciones

| Generación | Tamaño provisional | Enfoque y puerta |
| --- | --- | --- |
| GEN-00 · Proof of Concept | 5–10 M | Corpus reducido, tokenizador propio, pesos aleatorios, generación local básica y pipeline completo reproducible |
| GEN-01 · Experimental Model | 30–50 M | Diversidad de datos, variantes arquitectónicas, primeras comparativas y comprensión lingüística incipiente |
| GEN-02 · First General Language Model | 110 M | Datos web seleccionados, prioridad español e inglés, postentrenamiento conversacional y pruebas de conocimiento, razonamiento y sesgos |
| GEN-03 · Advanced Model | 250 M | Datos de mayor calidad y cantidad, optimización de arquitectura, herramientas y memoria documental |
| Posteriores | Por determinar | Aprendizaje continuo, sintéticos verificables, profesores licenciados, currículo adaptativo, automatización experimental y entrenamiento distribuido |

El [diseño cuantitativo de GEN-01](reports/phase-09-gen01-design.md) tiene [aprobación provisional](https://github.com/AlejandroSilvaMendez/llm-research-lab/issues/8#issuecomment-7367362921). El [piloto G1.1](reports/g1.1-data-pilot.md) y [su extensión G1.1b](reports/g1.1b-data-viability.md) aportan evidencia de fuentes. La alternativa de 150 M se estudia como decisión pendiente. El objetivo provisional sigue en 250 M. La [hoja de ruta](../ROADMAP.md#gen-01) fija la validación CPU de independencia en G1.4a antes de arquitectura y benchmark GPU en G1.4b.

Cada escalado exige validar la generación anterior, reproducir el pipeline, estimar coste de datos y cómputo, revisar licencias y demostrar que hay presupuesto medido. Los tamaños son hipótesis revisables. La destilación, los profesores, la autonomía y los datos sintéticos masivos requieren investigación y autorización posterior.
