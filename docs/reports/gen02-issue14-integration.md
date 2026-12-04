# GEN-02 · ejecución del plan consolidado

El [issue #14](https://github.com/AlejandroSilvaMendez/llm-research-lab/issues/14), la [resolución técnica](https://github.com/AlejandroSilvaMendez/llm-research-lab/issues/14#issuecomment-7422763455) y la [autorización del propietario](https://github.com/AlejandroSilvaMendez/llm-research-lab/issues/14#issuecomment-7422776177) gobiernan el trabajo. Sigue vigente el NO-GO para el preentrenamiento prolongado. La adquisición continúa por separado y conserva su catálogo activo.

## Resultados verificados

| Bloque | Evidencia |
| --- | --- |
| WP1 | Merges locales desde `00a3496` con `9d069e5`, `e4ae609` y `192b1a2`. Calendarios coseno, WSD y constante. Autorización por corpus con recibos históricos conservados y puerta de checkout limpio publicado. Los scripts de GEN-01 se conservan como fuentes históricas y el control térmico común reside en el motor. Los entornos operativos siguen separados. |
| WP2 | Los lectores y catálogo se ejecutan desde el paquete `data/v2` mediante las entradas de compatibilidad anteriores. En una copia SQLite coherente de 4,32 GB, el motor anterior y el integrado coincidieron en las 2.000 decisiones, huellas y contadores de rechazo de esas filas públicas cacheadas. Ambos admitieron 621 en la copia. La medición combinada final fue 42 % de cobertura, inferior al 80 % requerido. Pasaron 246 pruebas de proyecto y 39 de scripts, Ruff y pip check en ambos entornos. Falta completar las pruebas y el cambio del trabajador en la ventana exclusiva. |
| WP4 | Con 167.310.765 tokens únicos EN y 60.770.808 ES, los techos con mezcla exacta eran 486.166.464 (50:50), 540.184.960 (55:45) y 607.708.080 (60:40). Son exposiciones máximas teóricas antes de separar evaluación, con el tokenizador de referencia. El español limita las tres. |
| WP5 | Plan experimental con orden HMAC, hasta cuatro exposiciones enteras o fraccionarias por documento e índice memmap. Una prueba reproduce el SHA y 1.000 posiciones de reanudación. Faltan integrar la congelación real, la agrupación por lotes y la verificación del techo enciclopédico por ventanas. |
| WP7/8 · G-1 | En gfx1200, BF16 forward y backward en MATH a 128, 256, 512 y 1.024. Flash y Efficient solo funcionaron con la habilitación experimental de AOTriton; AdamW foreach/fused y un gráfico pequeño compilado funcionaron. El primer intento carecía de `HSA_ENABLE_DXG_DETECTION=1`; la ruta ROCm existente corrigió el entorno sin reiniciar WSL. |
| WP7/8 · G-2 | Con la arquitectura de referencia, lote 4, longitud 512 y BF16, Flash causal dio 2,59× y Efficient causal 2,53× el forward/backward de la máscara explícita con MATH. La diferencia de pérdida fue −0,0002394 y el coseno del gradiente 0,999954 en ambas. El pico incremental fue 2,26/2,21 GB frente a 3,12 GB. MATH causal solo dio 1,03×, así que la ruta predeterminada conserva su comportamiento. Falta medir el paso completo, las demás optimizaciones y la estabilidad prolongada. |
| WP1 · reanudación | La prueba fixture CPU FP32 reproduce pesos, optimizador, contadores y muestreador. Una prueba separada GPU BF16 (14 pasos, corte en el 6) reprodujo bit a bit el estado del motor con la ruta de referencia. No demuestra reanudación exacta con Flash o Efficient. |
| WP10 | El puntero de telemetría cambió de forma atómica tras disponer de 30 s seguros en el relevo. El primer ensayo encontró un error de compatibilidad en PowerShell 5.1 y el consumidor perdió el puntero de forma segura. El segundo ensayo completó rotaciones y cerró los muestreadores. Hay pruebas de decisión para las causas recuperables y terminales; sigue pendiente el ensayo de fallos end-to-end de 24 h y la política de arranque de producción. |
| WP11/12 | Se comprobó bpb con denominador de bytes UTF-8 en fixtures. GEN-01 mantiene el recibo del acceso fallido y una enmienda local en borrador. El fallo abrió el conjunto sin producir métricas. La revisión automática del log no clasificó todas las líneas como traza. Sigue pendiente ejecutar el ensayo integrado y completar las sondas bilingües. |

### G-3 · regresión con VALIDATION completa

| Checkpoint | Pérdida en nats | Diferencia respecto a referencia |
| --- | ---: | ---: |
| GEN-00 6.000 | 3,445303598 | 0 |
| GEN-01 69.097 | 3,431904218 | +0,000011176 |
| GEN-01 69.643 | 3,431887842 | +0,000004481 |

Los tres hashes coinciden con los registros congelados. La regresión solo abre archivos de VALIDATION y verifica su integridad antes de puntuar con BF16 en la Radeon. El diario de G-1/G-2/G-3 registra **150,813 s** de ventana GPU, incluidos el primer intento, las pruebas de equivalencia y la repetición de la medición de VRAM.

## Ventana y dependencias pendientes

- WP3. Se fijaron metadatos directos de QID `page_props` para ES y EN con 547,25 MB de cuerpo total, aproximadamente 1,095 GB contabilizados. No se descargaron los cuerpos. La asignación por grupos, la comparación con benchmarks y los sellos requieren la ventana exclusiva. Los documentos sin enlace verificable quedarán fuera de evaluación. [ES](https://dumps.wikimedia.org/eswiki/20261101/dumpstatus.json) · [EN](https://dumps.wikimedia.org/enwiki/20261101/dumpstatus.json)
- Los paquetes masivos en español siguen condicionados a evidencia por documento. El manifiesto del tramo 3 conserva el aprobado del tramo 2 y añade ELTeC validado en revisión offline. Falta activarlo con el motor integrado tras cumplir las puertas de datos.
- WP6 y WP9. El tokenizador, las mezclas, el LR y las pruebas con datos reales dependen de TRAIN/VALIDATION congelados. Sigue pendiente G-4 a G-9. Los límites de 80 GB de transferencia, 200 GB de trabajo y 300 GB de espacio físico libre siguen vigentes.
- La tarea local de inicio manual `LLMResearchLab-DATASET0003-natural-closure` está ejecutándose y espera el cierre natural del manifiesto del tramo 2. Solo prepara una copia verificada de SQLite, el diario y los cursores. No realiza un reinicio, una migración, la activación del tramo 3 ni el acceso a evaluaciones reservadas.

El checkout de integración permanece local. La puerta de CI ahora exige el 80 % de cobertura y aún falla. El corte operativo de cierre de esta entrega confirmó un solo trabajador, con cursor 139.092, 77,98 GB de transferencia restantes y 816,17 GB físicos libres. La fase de cambio de WSL queda para la ventana segura.
