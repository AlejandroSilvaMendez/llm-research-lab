# ADR 0004 · Decoder GEN-00

- Fecha: 2 de diciembre de 2026
- Estado: aceptada para FASE 04, pendiente de auditoría de dirección técnica
- Contexto: [issue #3](https://github.com/AlejandroSilvaMendez/llm-research-lab/issues/3), vocabulario de [ADR 0003](0003-byte-bpe.md), presupuesto de 5–10 millones de parámetros y una Radeon RX 9060 XT sobre WSL 2.

## Decisión

Decoder-only con `d_model=256`, 6 bloques, 4 cabezas de 64, SwiGLU `d_ff=704`, contexto 512, RMSNorm pre-norm y final, RoPE, sin sesgos y salida ligada al embedding. Implementación propia con primitivas de PyTorch. Atención con `scaled_dot_product_attention` fijada al kernel `MATH`.

## Conteo

`P = V·d + L·(4d² + 3·d·d_ff + 2d) + d`

Con V=8.192, d=256, L=6 y d_ff=704: 2.097.152 + 6 × 803.328 + 256 = **6.917.376**. Coincide con la suma de parámetros del código y con la corrección publicada en el issue #3 (el valor inicial 6.915.328 era un error aritmético). La tabla compartida representa el 30,3 % del total. RoPE no añade parámetros.

## Alternativas (conteos aritméticos, sin entrenamiento comparativo)

| Variante | Parámetros | Lectura |
| --- | --- | --- |
| d=192, 6 bloques, 3 cabezas, d_ff=512 | 4.229.568 | Bajo el mínimo de GEN-00 |
| d=192, 8 bloques, d_ff=512 | 5.115.072 | Cerca del mínimo, más profundidad secuencial |
| d=192, 10 bloques, d_ff=512 | 6.000.576 | Cumple, con más capas y proyecciones más estrechas |
| **d=256, 6 bloques, d_ff=704** | **6.917.376** | Elegida |
| d=256, 8 bloques, d_ff=704 | 8.524.032 | Cumple, mayor coste por paso y menos margen |

La elección deja margen dentro del presupuesto, mantiene cabezas de 64 y la relación `d_ff ≈ 8d/3` redondeada a múltiplo de 64. No hay evidencia de calidad que ordene estas variantes y no se hizo búsqueda de arquitectura.

## Atención

En el wheel ROCm validado, los kernels SDPA `EFFICIENT_ATTENTION` y `FLASH_ATTENTION` fallan con `No available kernel`. La selección por defecto produjo el mismo resultado que `MATH` en una sonda sintética. Fijarlo hace explícita la ruta, igual en CPU y GPU, sin FlashAttention externo ni kernels propietarios. `MATH` materializa la matriz de atención, con memoria proporcional a T².

## Otras decisiones

- RoPE rota pares adyacentes y calcula en FP32 incluso bajo BF16. Las tablas son buffers no persistentes.
- Un documento por fila. El empaquetado multidocumento se difiere y se rechaza.
- La pérdida vive en el modelo para fijar un único desplazamiento y calcularse en FP32.
- Dropout 0 en GEN-00; la opción permanece en la configuración.

## Consecuencias y revisión

Revisar cuando se actualice ROCm o PyTorch (kernels SDPA), al diseñar el empaquetado o una caché de generación, y si la evaluación de GEN-00 aporta evidencia para cambiar anchura, profundidad o contexto.
