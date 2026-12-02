# Entrega vigente a dirección técnica

**2 de diciembre de 2026 · Recepción de la auditoría de FASE 02.**

## Objetivo autorizado y trabajo

Establecer GitHub privado como referencia central y entregar el Data Engine v0.1, sus pruebas, configuración, manifiesto publicable y métricas agregadas. Se añadieron el estado central, este handoff, entregas históricas, el índice de experimentos, el protocolo de sincronización y los resúmenes de DATASET-0001. Se actualizaron reglas de agentes, README y CHANGELOG.

La publicación usa una copia saneada de los seis commits existentes. Con autorización del propietario, se sustituyó una ruta local con nombre de usuario por una variable genérica. Se conservaron contenido restante, autoría, orden y mensajes. Los hashes originales se preservaron en una referencia local. El último cierre técnico de datos de la historia saneada es `f1861dd`. El commit de colaboración se identifica por el commit que contiene esta entrega.

## Pruebas y resultados

Data Engine produjo 109.999.554 bytes limpios en 34.718 documentos. La validación verificó integridad, unicidad y particiones. Una reconstrucción confirmó el hash lógico. Pasaron 15 pruebas, Ruff y pip check. La comprobación HIP posterior enumeró la RX 9060 XT. El prototipo mezcla español e inglés por bytes y no usa modelos profesores. [Informe técnico](../reports/phase-02.md) · [Auditoría](../reports/dataset-0001-audit.md)

## Resultado de la auditoría y condiciones

Dirección técnica aprobó FASE 02 para investigación local GEN-00 con limitaciones. Contrastó remotamente el código y la evidencia publicada. Las ejecuciones y la reconstrucción siguen siendo mediciones locales del laboratorio. [Decisión](https://github.com/AlejandroSilvaMendez/llm-research-lab/issues/1#issuecomment-7361687467) · [Acuse de recibo](https://github.com/AlejandroSilvaMendez/llm-research-lab/issues/1#issuecomment-7361722567)

- Conservar la licencia declarada del snapshot y la atribución por artículo. Revisar las excepciones antes de distribuir.
- Registrar la cobertura enciclopédica y los límites de identificación lingüística, privacidad por patrones y similitud monolingüe.
- Confirmar que el tokenizador consume solo `train` y que se preservan validation y test.
- Confirmar la privacidad y el hash remoto conforme al [protocolo de sincronización](SYNC.md). Los datos fuente, credenciales, binarios y logs permanecen fuera de Git.

FASE 03 espera autorización explícita del propietario. Una vez autorizada, comparar BPE a nivel de bytes con 4.096, 8.192 y 16.384 vocablos, ajustados solo en `train` y comparados en `validation`. Reservar `test` para evaluación final. Medir compresión por idioma, round-trip y coste paramétrico. Guardar hash del corpus, semillas, versiones y artefactos localmente. La comparación excluye entrenamiento neuronal. El corpus sigue privado y sus derechos se revisarán antes de distribuir o comercializar corpus o pesos. La telemetría térmica y el benchmark del Transformer quedan como puertas para entrenamiento prolongado.

## Relevo entre agentes

2 de diciembre de 2026. Codex preparó el protocolo a partir de 27331229fc7574e9bcc16874d0302a5b7dcfecd2. El cambio añade el import de AGENTS.md para Claude Code y el relevo bidireccional con bloqueo local. La autorización se limita a la colaboración y la documentación. FASE 03 sigue pendiente. No hay una tarea incompleta ni una corrida transferida por este cambio. [Procedimiento y campos de entrega](AGENT_HANDOFF.md)

## Historial por fase

- [FASE 00 · Fundación](PHASE-00.md)
- [FASE 01 · Laboratorio AMD](PHASE-01.md)
- [FASE 02 · Data Engine](PHASE-02.md)
