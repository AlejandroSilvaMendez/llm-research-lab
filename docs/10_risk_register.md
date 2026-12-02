# Registro de riesgos

| Riesgo | Impacto inicial | Mitigación y comprobación |
| --- | --- | --- |
| WSL ausente, instalación con reinicio | Alto, bloquea GPU | Instalación oficial elevada y verificación posterior |
| Driver o compilación Windows fuera de combinación verificada | Alto | Registrar edición, probar puente y consultar matriz antes de solicitar cambios |
| iGPU enumerada primero | Alto | Selección por nombre de la RX 9060 XT y confirmación HIP |
| Detección GPU sin soporte para backprop o baja precisión | Alto | Pruebas numéricas, pérdida, gradientes y AdamW por precisión |
| VRAM en uso, presión térmica o RAM compartida | Alto | Preflight, carga breve, exclusión mutua y supervisión |
| VHDX crece sobre almacenamiento real | Medio | Mínimo libre de host, cuota operativa y seguimiento de VHDX |
| Dependencias cambian y se pierde reproducibilidad | Medio | Congelar entorno validado y registrar paquetes y procedencia |
| Licencias, PII y contaminación de futuros datos | Alto | Manifiestos, particiones reservadas y revisión |
| Extrapolar benchmark a un LLM futuro | Medio | Publicar dimensiones, backend y límites de inferencia |
| Temperatura y rendimiento con Transformer real | Alto antes de GEN-00 prolongado | Verificar telemetría térmica en Windows/WSL y medir el Transformer experimental con límites de RAM, VRAM, duración y concurrencia |
