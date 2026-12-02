# Investigación técnica inicial

Fuentes primarias consultadas el 2 de diciembre de 2026. Las aplicaciones a GEN-00 y GEN-01 son decisiones de diseño provisionales.

| Fuente | Concepto útil en las primeras generaciones | Qué aplazar |
| --- | --- | --- |
| [Attention Is All You Need](https://arxiv.org/abs/1706.03762) | Autoatención escalada, causalidad y residuals como conceptos de referencia | Encoder–decoder de traducción y optimización de kernels |
| [Informe GPT-2](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) · [Publicación original](https://openai.com/index/better-language-models/) | Objetivo autorregresivo, generación y evaluación sin adaptar pesos para cada tarea | Replicar escala, WebText y sus resultados |
| [Chinchilla](https://arxiv.org/abs/2203.15556) | Registrar tokens, parámetros y presupuesto, y explorar el balance entre datos y tamaño | Trasladar los coeficientes de escala a un corpus diminuto sin validación |
| [LLaMA](https://arxiv.org/abs/2302.13971) | Comparar en GEN-01 opciones como RMSNorm, RoPE y SwiGLU con ablaciones | Adoptar toda la arquitectura y su configuración de entrenamiento |
| [OLMo](https://arxiv.org/abs/2402.00838) | Versionar datos, receta, código, resultados y checkpoints como un conjunto | Replicar el corpus, la escala y la infraestructura distribuida |
| [SmolLM2](https://arxiv.org/abs/2502.02737) | Calidad y mezcla de datos, ablar proporciones y medir transferencia | Replicar la escala de tokens, el currículo y la mezcla sintética |
| [nanoGPT](https://github.com/karpathy/nanoGPT) · [nanochat](https://github.com/karpathy/nanochat) | Puntos de entrada pequeños, pruebas de bucle y recorrido integral del pipeline | Implementar la interfaz de chat, RL y optimizaciones distribuidas |
| [InstructGPT](https://arxiv.org/abs/2203.02155) | Separar preentrenamiento, seguimiento de instrucciones y evaluación de preferencias | Recompensa aprendida y RLHF hasta la etapa conversacional con datos autorizados |
| [Reproducibilidad en PyTorch](https://docs.pytorch.org/docs/stable/notes/randomness.html) | Registrar semilla, backend, versiones y tolerancias. Medir coste de opciones deterministas | Prometer equivalencia bit a bit entre equipos y versiones |
| [Continual Learning · Kirkpatrick et al.](https://www.pnas.org/doi/10.1073/pnas.1611835114) | Usar retención y regresiones en las evaluaciones futuras | EWC, replay y cualquier actualización continua hasta disponer de un modelo propio estable |
| [AMD ROCm](https://rocm.docs.amd.com/en/latest/) · [PyTorch HIP](https://docs.pytorch.org/docs/main/notes/hip.html) · [Guía Radeon WSL](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/install/installrad/wsl/howto_wsl.html) | Probar ROCm con activaciones, gradientes y optimizador, y registrar `torch.version.hip` | Kernels propios, paralelismo distribuido y optimización agresiva |

GEN-00 usará un diseño pequeño con un pipeline completo como objetivo. GEN-01 incorporará comparaciones de arquitectura y datos con un presupuesto comparable. Los diagnósticos actuales solo prueban operaciones aisladas y una red sintética de clasificación.
