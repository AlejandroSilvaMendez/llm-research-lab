# Arquitectura del sistema

En FASE 01, scripts Windows y Linux verifican el entorno y lanzan diagnósticos Python. El código común de validación y el supervisor de procesos viven en `src/llm_lab`. La configuración declarativa vive en `configs` y los resultados locales en `artifacts`. La unidad científica es una corrida identificada con una configuración y un manifiesto.

A futuro la ruta de datos enlazará Data Engine, Tokenizer Engine, Model Engine, Pretraining Engine, Post-Training Engine, Evaluation Engine e Inference Engine. Resource Manager y Model Registry asistirán corridas y publicación interna. Knowledge Engine, API e interfaz conversacional consumirán modelos versionados. Research Engine, Continual Learning Engine, Synthetic Data Engine, Teacher Engine, Curriculum Engine y Evolution Engine quedan como direcciones futuras. Las interfaces concretas se definen al abrir su fase.
