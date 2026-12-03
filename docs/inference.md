# Inference Engine v0.1 · guía de uso

GEN-00 es un **modelo base**: continúa texto. No conversa, no sigue instrucciones y a menudo escribe falsedades. [Resultados medidos](reports/phase-07.md)

## Probarlo en el equipo

En Windows, doble clic en [`scripts/windows/probar_gen00.cmd`](../scripts/windows/probar_gen00.cmd). Abre una ventana con el servidor y, a los pocos segundos, `http://localhost:8765` en el navegador. Cerrar la ventana lo detiene. Usa solo la CPU: no necesita sensor de temperatura ni permisos.

La página muestra tu texto en gris y la continuación del modelo en color. No guarda prompts ni salidas. Escucha solo en `127.0.0.1`, rechaza peticiones con otro `Host` y exige una cabecera propia, para que otras webs abiertas no puedan usar el modelo.

## Línea de órdenes (Ubuntu WSL, desde el checkout)

```bash
scripts/linux/infer.sh info
scripts/linux/infer.sh generate --prompt "La fotosíntesis es" --max-new-tokens 80 --seed 3
scripts/linux/infer.sh generate --prompt "The Amazon River" --greedy --json
scripts/linux/infer.sh complete
scripts/linux/infer.sh serve --port 8765
```

| Opción | Rango | Por defecto |
| --- | --- | --- |
| `--max-new-tokens` | 1 a 1.024 | 128 |
| `--seed` | entero no negativo | 20261207 |
| `--greedy` | activa o no | no |
| `--temperature` | (0, 5] | 0,8 |
| `--top-k` | 0 (sin filtro) o más | 40 |
| `--top-p` | (0, 1] | 0,95 |

Los filtros se aplican en el orden temperatura, top-k y top-p. PAD, BOS y el ID reservado nunca se eligen. EOS termina y no se muestra. Las cadenas como `<|eos|>` escritas en el prompt son texto corriente.

## Contexto

Máximo 512 tokens. La historia empieza con BOS y el prompt. Si crece más, la ventana se desliza y conserva los tokens más recientes; BOS sale de la ventana, como en los fragmentos de continuación del entrenamiento. No se insertan controles intermedios. Sin caché KV: cada token nuevo recalcula la ventana, por eso se ralentiza con prompts largos.

## Texto y UTF-8

Un token puede cortar un carácter. Se emiten solo caracteres completos; los bytes que no pueden formar uno, o los incompletos al terminar, aparecen como `�`. No todos los tokens producen UTF-8 válido.

## Reproducibilidad

Mismo dispositivo, semilla, prompt y parámetros repiten la salida (CPU FP32 con 8 hilos y algoritmos deterministas). Entre CPU y GPU BF16 los logits difieren ligeramente y el muestreo puede divergir desde el primer token.

## GPU (opcional)

```bash
scripts/linux/infer.sh generate --device gpu --telemetry <csv del muestreador> --prompt "..."
```

Exige la telemetría del [muestreador](training.md#telemetría-y-seguridad-térmica) y toma el bloqueo de cómputo. Se detiene a 80 °C, sin telemetría o tras 30 s a 75 °C o más. Nunca cambia a CPU en silencio. La política de ejecución autorizada es `RemoteSigned` de proceso, solo para esos scripts.

## Artefactos necesarios

La carga usa [`configs/inference/gen00.json`](../configs/inference/gen00.json): checkpoint local `step-000006000` y tokenizador, verificados por SHA-256. No se distribuyen en Git. El intérprete de datos aporta `tokenizers`; PyTorch y NumPy se toman del entorno HIP sin instalar nada.

## Evaluación (FASE 07)

[`llm_lab.evaluation`](../src/llm_lab/evaluation/__main__.py) sigue el [protocolo congelado](../configs/eval/phase07-protocol.json). `test` ya se ejecutó una vez y se niega a repetirse sobre la salida existente. Solo ese evaluador puede leer test.
