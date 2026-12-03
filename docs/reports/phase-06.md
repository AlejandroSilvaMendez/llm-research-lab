# Informe FASE 06 · Primer preentrenamiento real de GEN-00

2 de diciembre de 2026. Responsable: Claude Code. Base `00eba6a`; código de preparación y de la corrida `78b0491`, con el árbol limpio. El propietario autorizó la fase; criterios del [issue #6](https://github.com/AlejandroSilvaMendez/llm-research-lab/issues/6) con la aprobación de dirección técnica del [issue #5](https://github.com/AlejandroSilvaMendez/llm-research-lab/issues/5). [Métricas agregadas](training/phase-06-results.json) · [ADR 0007](../adr/0007-supervised-pretraining.md) · [Guía](../training.md)

**Resultado:** la corrida EXP-PRETRAIN-001 completó los 6.000 pasos. La pérdida en validation completa bajó de **9,042 a 3,445 nats por objetivo** (perplejidad 8.450 → 31,35), por debajo de las referencias de conteo (unigrama 7,399 y bigrama 5,585). El mejor checkpoint es el último. Ningún criterio de parada se activó. Esto mide aprendizaje de la distribución de DATASET-0001; no mide capacidad conversacional, exactitud ni calidad comercial. Test no se abrió y no se generaron muestras.

## Corrida

| Elemento | Valor |
| --- | --- |
| Modelo | GEN-00, 6.917.376 parámetros, pesos propios aleatorios, semilla 20261202 |
| Datos | Caché de train de DATASET-0001 con BPE 8.192; validation solo para medir |
| Optimización | BF16 con parámetros y pérdida en FP32; AdamW 6e-4, decay 0,1; calentamiento 200, coseno hasta 6e-5; microlote 16 × 2; contexto 512 |
| Volumen | 6.000 pasos, 12.000 microlotes, 76.901.015 tokens de entrada y 76.709.033 objetivos; 2,64 épocas (2.275 pasos por época) |
| Padding | 5,5 % medio en los pasos registrados |
| Tiempo | 1.107 s de pasos (reloj monótono); 1.131 s de pared sumando las cuatro sesiones con evaluaciones y checkpoints |
| Ritmo | Mediana por paso 70.347 tokens de entrada/s y 70.183 objetivos/s; percentil 5 de entrada 63.956. Por pared y sesión, con evaluaciones: 66.500 a 68.600 |
| Memoria | Máximo reservado 2,97 GiB de VRAM |
| Temperatura GPU | 40 °C en reposo, mediana 60 °C, máximo 61 °C; ventilador máximo 1.867 rpm. CPU sin medir |
| Presupuesto GPU | 1.462 s (24,4 min) de 60 min, con inicialización, líneas base, entrenamiento y evaluación final |
| Coste | 0 USD; sin servicios, descargas, dependencias ni pesos externos |

## Preflight

Coincidieron el hash lógico de DATASET-0001 (25 shards; test solo como bytes opacos), el SHA-256 del tokenizador, la procedencia de la caché y el orden de train. 0 documentos idénticos entre train y validation. HIP en la RX 9060 XT, 927 GB libres y ningún otro proceso del proyecto; el sensor marcaba 40 °C y 0 % de potencia antes de empezar. Suite completa: 173 pruebas, Ruff y pip check en ambos entornos. La suspensión con corriente alterna estaba desactivada en el plan de energía vigente (valor 0), así que no se cambió ninguna configuración.

## Muestreador térmico

La política de ejecución efectiva del equipo es `Restricted`. El propietario autorizó de forma específica una excepción **`RemoteSigned` de ámbito de proceso** para el lanzador y el muestreador; se cambió el lanzador, que usaba `Bypass`. Las políticas de máquina y usuario siguen sin definir. El muestreador corrió como proceso independiente (padre `WmiPrvSE.exe`), con directorio nuevo bajo `Documents`, copia del script con SHA-256 `da73f7a4…cabc`, 1.566 muestras sin huecos mayores de 1,02 s y ninguna lectura 0. Se detuvo con su archivo `stop` al terminar; el proceso y el cliente `wsl.exe` quedaron cerrados. Las evidencias anteriores se conservan.

## Línea base

Modelo recién inicializado, sin actualizaciones, con la guarda térmica activa:

| Referencia | Validation completa (1.585.676 objetivos) | Subconjunto fijo de 50 lotes (328.852) |
| --- | --- | --- |
| Uniforme | 9,011 | 9,011 |
| Modelo sin entrenar | 9,042 | 9,044 |
| Unigrama suma-uno ajustado en train | 7,399 | 7,394 |
| Bigrama suma-uno ajustado en train | 5,585 | 5,592 |
| **Modelo en el paso 6.000** | **3,445** | **3,463** |

Las referencias se calcularon sobre los mismos objetivos que cada evaluación.

## Calibración y tramos

| Tramo | Límite | Pasos | Pérdida de train al cierre (paso registrado) | Validation fija | GPU máx. | Revisión |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 120 s | 0 → 600 | 4,81 | 5,043 en el paso 500 | 59 °C | Revisado antes de continuar |
| 2 | 300 s | 600 → 2.108 | 3,88 | 3,923 en el paso 2.000 | 60 °C | Revisado antes de continuar |
| 3 | 600 s | 2.108 → 5.105 | 3,30 | 3,499 en el paso 5.000 | 61 °C | Puertas automáticas; revisado en curso |
| 4 | Resto | 5.105 → 6.000 | 3,17 | 3,463 en el paso 6.000 | 61 °C | Puertas automáticas |

Cada tramo reanudó desde el checkpoint del anterior, sin reiniciar pesos, calendario ni cursor. Los tramos 3 y 4 se encolaron juntos en el supervisor para que la corrida no dependiera de la sesión del agente; es una desviación parcial de revisar cada tramo antes del siguiente.

| Puerta | Umbral | Medido |
| --- | --- | --- |
| Validation fija en el paso 500 | Mejor que el unigrama comparable, 7,394 | 5,043 |
| Validation fija en el paso 2.000 (diagnóstica) | Bigrama comparable, 5,592 | 3,923 |
| Ritmo sostenido | ≥ 30.000 tokens de entrada/s | Mediana 70.347 |
| Temperatura media en 30 s | < 75 °C; límite duro 80 °C | Máximo puntual 61 °C |
| Subida de pérdida entre ventanas de 100 pasos | ≤ 0,5 nats | No se activó |
| Dos subidas de validation > 0,02 tras la primera época | Ninguna | Validation fija bajó en todas las evaluaciones |

## Curvas

| Paso | Train (media de ≈100 pasos) | Validation fija (50 lotes) | Validation completa | Perplejidad completa |
| --- | --- | --- | --- | --- |
| 500 | 5,333 | 5,043 | 5,028 | 152,6 |
| 1.000 | 4,423 | 4,450 | 4,435 | 84,3 |
| 2.000 | 3,890 | 3,923 | 3,906 | 49,7 |
| 3.000 | 3,607 | 3,706 | 3,687 | 39,9 |
| 4.000 | 3,455 | 3,576 | 3,558 | 35,1 |
| 5.000 | 3,364 | 3,499 | 3,481 | 32,5 |
| 5.500 | 3,248 | 3,477 | 3,459 | 31,8 |
| 6.000 | 3,301 | 3,463 | 3,445 | 31,35 |

La media de train usa los pasos registrados cada 10 y mezcla lotes de longitudes distintas, por eso oscila. La brecha train–validation crece de casi cero en la primera época a unos 0,15 nats al final. Validation sigue bajando, cada vez más despacio (0,035 nats en los últimos 1.000 pasos), mientras la tasa de aprendizaje llega a su mínimo. No hay señal de sobreajuste según los criterios fijados.

## Checkpoints

Se conservan los 28 checkpoints (inicial, 24 periódicos y 3 de cierre de tramo en los pasos 600, 2.108 y 5.105), unos 2,2 GB locales, sin ninguno rechazado. Todos se evaluaron sobre validation completa con el mismo protocolo; la pérdida baja de forma monótona entre ellos. La tabla completa con hashes está en las [métricas](training/phase-06-results.json).

| Checkpoint | Paso | Validation completa | SHA-256 de `state.pt` |
| --- | --- | --- | --- |
| Inicial, copia protegida de solo lectura | 0 | 9,042 | `69fd85785f515e45f4fba8d2173eea225072bbd035504ee032eaea487be2aa2b` |
| **Mejor y último** | 6.000 | 3,445 | `74d592bef66e096396dda12979781d592758adf3e9c9ff2f291787cb4c4cfd15` |

Motivo de cierre: `max_steps`. Experimento local en `artifacts/train/EXP-PRETRAIN-001/`.

## Cambios de esta fase

- `scripts/train/pretrain_supervisor.py`: encadena tramos y aplica las puertas más estrictas que el motor, sin un agente en el circuito.
- `scripts/train/evaluate_checkpoints.py`: referencias de conteo sobre los mismos objetivos y selección de checkpoint por validation.
- `scripts/linux/train.sh script …`: ejecuta esas herramientas con el entorno ROCm.
- `gen00-pretrain.json`: `keep_last` 25 → 40. No forma parte de la trayectoria.
- `start_gpu_sampler.ps1`: `Bypass` → `RemoteSigned`.
- 9 pruebas nuevas. Los cinco archivos de trayectoria no cambiaron.

## Limitaciones

- Una sola fuente (Wikipedia 2023) y un solo corpus; 0,81 % de las ventanas de 32 tokens de validation aparecen en train, así que validation puede ser algo optimista.
- Sin métricas por idioma, sin muestras de texto y sin evaluación en test. Una perplejidad de 31 en un modelo de 7 M de parámetros no implica que genere texto útil.
- Una sola semilla y configuración: no hay estimación de variabilidad ni ajuste de la tasa de aprendizaje. No se afirma determinismo general de HIP.
- El reloj monótono de WSL no avanzó igual que el de pared (20,16 s frente a 18,29 s en una sonda). La hora de pared coincidió con la del sensor de Windows en 0,11 s en esa sonda. Los ritmos por paso usan el reloj monótono; la telemetría y el presupuesto de GPU usan la hora de pared.
- La corrida inicial de 0 pasos guardó en `run.json` un límite de tiempo de 1e-9 s; los tramos pasaron su propio límite. Una reanudación sin `--max-seconds` se detendría de inmediato.
- Durante una invocación nueva, el supervisor muestra el veredicto del tramo anterior hasta terminar. Es solo informativo.
- Sin cubrir: `wsl --shutdown`, suspensión manual, reinicio y temperatura de CPU. Si el supervisor muriera sin aviso, quedarían las guardas del motor y el límite de tiempo.
- La visibilidad privada del repositorio no se pudo leer en la web antes del push de preparación porque el navegador había perdido la sesión; la página responde 404 sin sesión, lo que confirma que no es pública.

## Recomendación

Cerrar GEN-00 experimental con el checkpoint del paso 6.000 y, con autorización nueva, pasar a **FASE 07**: evaluación única sobre test, métricas por idioma si se reconstruye esa etiqueta, generación con un decodificador incremental de UTF-8 y análisis de repeticiones y memorización. No recomiendo alargar este entrenamiento antes de esa evaluación: el calendario terminó y la mejora marginal ya es pequeña. FASE 07 no se ha iniciado.
