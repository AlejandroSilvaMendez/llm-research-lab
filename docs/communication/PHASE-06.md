# Entrega FASE 06 · Primer preentrenamiento real de GEN-00

2 de diciembre de 2026. Claude Code, base `00eba6a`, corrida con el código `78b0491`. Objetivo autorizado por el propietario según el [issue #6](https://github.com/AlejandroSilvaMendez/llm-research-lab/issues/6).

EXP-PRETRAIN-001 completó 6.000 pasos en cuatro sesiones supervisadas. Validation completa bajó de 9,042 a 3,445 nats por objetivo; el mejor checkpoint es el del paso 6.000. Ninguna puerta de parada se activó. GPU máxima 61 °C y 24,4 minutos de carga. El muestreador independiente usó la excepción `RemoteSigned` de proceso autorizada por el propietario y quedó detenido. Test sin abrir, sin muestras, sin pesos externos ni gastos. Evidencia local en `artifacts/train/EXP-PRETRAIN-001/` y en la carpeta de telemetría bajo `Documents`.

FASE 07 no se ha iniciado. [Informe](../reports/phase-06.md) · [ADR 0007](../adr/0007-supervised-pretraining.md) · [Resultados](../reports/training/phase-06-results.json)
