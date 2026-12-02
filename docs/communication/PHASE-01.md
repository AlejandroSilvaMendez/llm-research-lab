# Entrega FASE 01 · Laboratorio AMD

Fecha 2 de diciembre de 2026. Commit publicado `e566cf8`. Objetivo autorizado: instalar y comprobar WSL 2, Ubuntu, ROCm y entrenamiento GPU.

Se añadieron instaladores, comprobaciones, locks APT y Python y benchmark comparable. Tras habilitar WSL con UAC y reinicio autorizado, se resolvieron bibliotecas HIP ausentes y se forzó entropía cruzada FP32 en el diagnóstico mixto. La RX 9060 XT completó 24 pasos FP32, FP16 mixta y BF16 mixta, con gradientes finitos y recuperación de checkpoint. Pasaron 4 casos CPU, 12 GPU y las pruebas automatizadas. Dirección técnica aprobó la fase. La auditoría posterior debe retener las puertas de telemetría térmica y Transformer real antes de entrenamiento prolongado. [Informe AMD](../reports/phase-01-resume.md)