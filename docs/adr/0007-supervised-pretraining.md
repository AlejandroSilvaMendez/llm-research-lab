# ADR 0007 · Preentrenamiento supervisado sin agente en el circuito

- Fecha: 2 de diciembre de 2026
- Estado: aceptada en FASE 06, pendiente de revisión de dirección técnica
- Contexto: [issue #6](https://github.com/AlejandroSilvaMendez/llm-research-lab/issues/6), [informe de FASE 06](../reports/phase-06.md), [ADR 0005](0005-training-engine.md) y [ADR 0006](0006-audit-hardening.md).

## Decisiones

| Tema | Decisión | Alternativas y motivo |
| --- | --- | --- |
| Independencia | Un supervisor desacoplado en WSL encadena `resume` por tramos y pide parada con checkpoint ante las puertas de la fase | Vigilar desde el agente ataría la corrida a sus límites de uso. Meter las puertas en el motor cambiaría los archivos de trayectoria auditados |
| Alcance del supervisor | Solo observa eventos y telemetría y escribe la petición de parada. No cambia pesos, LR, semilla ni configuración, y no reanuda tras una puerta incumplida | Reacciones automáticas sobre hiperparámetros ocultarían anomalías |
| Presupuesto de GPU | Registro acumulado en disco con reserva para la evaluación final | Los límites por sesión del motor se reinician en cada reanudación |
| Selección | Todos los checkpoints retenidos se evalúan sobre validation completa; el mejor es el de menor pérdida | La evaluación fija de 50 lotes sirve para la curva, no para elegir |
| Retención | `keep_last` 40 y copia de solo lectura del checkpoint inicial | 25 no cubría los checkpoints de cierre de tramo |
| Muestreador | Excepción `RemoteSigned` de ámbito de proceso, autorizada por el propietario; sustituye al `Bypass` de ADR 0006 | La política efectiva es `Restricted` y el script no está firmado. Firmarlo exigiría añadir confianza en el equipo |

## Consecuencias

La corrida puede terminar con la sesión del agente cerrada, mientras WSL, Windows y el muestreador sigan activos. Si el supervisor desaparece sin aviso, permanecen las guardas del motor (80 °C, telemetría, no finitos) y `max_seconds`, pero no las puertas adicionales.

## Condición de revisión

Antes de una corrida más larga, de otra máquina o de cambiar el mecanismo de telemetría.
