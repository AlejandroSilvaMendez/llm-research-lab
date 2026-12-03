# Requisitos técnicos

Usa x86-64, Python 3.12 y entornos virtuales aislados para la primera combinación. El backend objetivo es HIP en WSL 2. PyTorch debe mostrar `torch.version.hip`, enumerar el adaptador correcto y completar entrenamiento en el dispositivo seleccionado. La CPU es un backend explícito para pruebas independientes.

Cada ejecución registra versiones, semilla, precisión y configuración. Los informes deben distinguir fallos y omisiones. Resuelve dependencias a partir de fuentes oficiales y registra las versiones probadas. El presupuesto de memoria, disco y tiempo se aplica a la carga y a su entorno. El código futuro debe mantener interfaces simples y preservar estados reproducibles.

La independencia de cualquier agente de IA durante la ejecución y supervisión de una corrida es un requisito permanente. Los criterios de validación local, el orden CPU/GPU y la autorización de infraestructura se fijan en [G1.4a y G1.4b](../ROADMAP.md#gen-01).
