# Decisiones de arquitectura

Crea un archivo numerado para cada decisión que afecte reproducibilidad, seguridad operativa, datos o interfaces. Registra contexto, fecha, estado, alternativas, decisión, consecuencias y condición de revisión. Una decisión reemplazada se enlaza con su sucesora.

- [0001 · Código inicial, entorno de entrenamiento y respaldo CPU](0001-local-lab.md)
- [0002 · Data Engine local](0002-data-engine.md)
- [0003 · Tokenizador byte-level BPE](0003-byte-bpe.md)
- [0004 · Decoder GEN-00](0004-decoder.md)
- [0005 · Motor de preentrenamiento local](0005-training-engine.md)
- [0006 · Endurecimiento tras la auditoría FASE 05.5](0006-audit-hardening.md)
- [0007 · Preentrenamiento supervisado sin agente en el circuito](0007-supervised-pretraining.md)
- [0008 · Inferencia local y evaluación del conjunto reservado](0008-inference-and-reserved-evaluation.md)

- [ADR 0009 · Adquisición incremental y separación de DATASET-0002](0009-incremental-data-engine.md)
- [ADR 0010 · Recuperación adaptativa de DATASET-0002](0010-adaptive-data-recovery.md)
