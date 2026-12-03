# Historial de cambios

## 2026-12-02

- Pretraining Engine v0.1: caché local de tokens, fragmentos sin cruces de documento, AdamW con acumulación ponderada, checkpoints atómicos reanudables, CLI con proceso desacoplado, dry-run sin actualizar pesos, ADR 0005 y propuesta de configuración para FASE 06. El muestreador de GPU admite hasta 21.600 s. Registrada la aprobación de FASE 04.

- Model Engine v0.1: decoder causal GEN-00 de 6.917.376 parámetros, contrato de secuencias, pruebas CPU, smoke HIP, benchmark acotado, muestreo de temperatura de GPU y ADR 0004. Registrada la aprobación de FASE 03 y la pauta de autonomía operativa del propietario.

- Tokenizer Engine v0.1, evaluación bilingüe reproducible y elección de BPE de 8.192 IDs para GEN-00.

- Referencia canónica para Claude Code y protocolo de relevo con Codex sobre el checkout WSL compartido.

- Registrada la aprobación de dirección técnica de FASE 02 para investigación local GEN-00 y las condiciones para una futura FASE 03.

- Estado central, handoffs por fase, índice experimental y protocolo de colaboración sobre GitHub privado.
- Resúmenes publicables de DATASET-0001 y saneamiento de una ruta de usuario en la copia del historial.

- Data Engine v0.1, adquisición Wikipedia acotada, corpus bilingüe DATASET-0001 y validación reproducible.
- Ubuntu ext4 como checkout canónico y Windows como espejo de código y documentación.

- Preparación de la reanudación administrativa de WSL 2 y Ubuntu 24.04 con UAC, logs locales y registro del punto de reinicio.
- Verificación de Ubuntu 24.04 en WSL 2 y preparación de las dependencias APT para el laboratorio AMD.
- Validación del entrenamiento AMD en FP32, FP16 mixto y BF16 mixto, benchmarks CPU/GPU y registro de las versiones exactas.

- Constitución de llm-research-lab, protocolo experimental y registros de arquitectura.
- Auditoría Windows y selección documentada de una combinación WSL, AMD y PyTorch.
- Diagnósticos reutilizables y benchmark sintético con resultados JSON, CSV y Markdown.
- Registro de validación preliminar en Windows y de los requisitos pendientes de FASE 01.
