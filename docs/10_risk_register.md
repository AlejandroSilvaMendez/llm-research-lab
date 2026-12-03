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
| Sensor caído o lectura inválida tomada como segura | Alto | Lecturas no finitas, inferiores a 5 °C o ilegibles cuentan como telemetría ausente y detienen con checkpoint (FASE 05.5) |
| Muestreador terminado al cerrar la sesión del agente | Alto | Lanzador independiente por corrida fuera del Job Object de la app; su pérdida detiene la corrida |
| Estado no finito convertido en checkpoint | Alto | Comprobación de finitud antes de guardar y al restaurar |
| Reanudación con código de trayectoria distinto | Medio | Identidad de código en la huella y aceptación explícita registrada |
| Apagado de WSL, suspensión o reinicio durante la corrida | Medio | Cliente `wsl.exe` acotado, checkpoints cada 250 pasos y reanudación; no cubierto por pruebas |
