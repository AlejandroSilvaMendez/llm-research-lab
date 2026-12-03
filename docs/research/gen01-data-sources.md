# Fuentes candidatas para DATASET-0002

Consulta del 2 de diciembre de 2026, solo lectura de páginas y metadatos; **no se descargó ningún corpus**. Estados: **apta** (permiso claro para uso local de entrenamiento, pendiente de verificar documento a documento donde aplique), **condicionada** (apta si se cumple la condición indicada), **pendiente** (no verificado lo suficiente) y **excluida**. La licencia del compilador, los términos del proveedor y los derechos del texto original son comprobaciones distintas. Esto no es asesoramiento jurídico.

El [piloto G1.1](../reports/g1.1-data-pilot.md) actualiza la evidencia de las fuentes muestreadas, sus exclusiones y la cobertura frente a 250 M y 500 M. La [extensión G1.1b](../reports/g1.1b-data-viability.md) mide metadatos por rango, acceso por subconjunto y rendimiento por idioma y dominio. La [adquisición productiva G1.2](../reports/g1.2-data-engine.md) registra la cobertura verificable por fuente y la cuarentena de Wikipedia ante las exclusiones de benchmarks pendientes. La [recuperación G1.2r](../reports/g1.2r-data-recovery.md) reincorpora Wikipedia por revisión con exclusión de orígenes históricos y difiere los benchmarks externos sin origen separable. El registro siguiente conserva la revisión histórica de FASE 09.

## Registro

| Fuente | Idiomas y dominio | Volumen publicado y revisión vista | Licencia o términos | Estado y motivo |
| --- | --- | --- | --- | --- |
| [wikimedia/wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia) | EN y ES, enciclopedia | 20231101: 6,41 M filas EN (Parquet 11,6 GB) y 1,84 M ES (3,49 GB); revisión `b04c8d1c`. [Volcados vigentes](https://dumps.wikimedia.org/eswiki/latest/): ES 5,27 GB y [EN](https://dumps.wikimedia.org/enwiki/latest/) 25,9 GB en XML bz2 | CC BY-SA 3.0 y GFDL en la tarjeta; los [términos de Wikimedia](https://dumps.wikimedia.org/legal.html) vigentes describen CC BY-SA 4.0 | **Apta.** Ya integrada. Atribución por artículo |
| [wikimedia/wikisource](https://huggingface.co/datasets/wikimedia/wikisource) | EN y ES, prosa y textos históricos | 20231201: 208 k filas EN y 37,8 k ES | CC BY-SA 3.0 en la tarjeta; obras en dominio público o licencias libres | **Condicionada** a filtrar espacios de nombres, OCR y notas |
| Wikilibros, Wikiversidad y Wikiviaje (volcados de Wikimedia) | EN y ES, educativo y explicativo | Tamaño por edición pendiente de medir | CC BY-SA | **Condicionada**; excluir las páginas relacionadas con conjuntos de evaluación |
| [Common Pile v0.1](https://huggingface.co/common-pile) ([artículo](https://arxiv.org/abs/2506.05209)) | Mayoritariamente EN: libros, ciencia, educación, gobierno | Filtrado, según el artículo: PubMed 147 GB, libros anteriores a 1929 46 GB, USGPO 36 GB, Library of Congress 36 GB, Gutenberg 20 GB, arXiv 19 GB, DOAB 12 GB, Hansard 9,6 GB, LibreTexts 3,6 GB, PressBooks 0,6 GB. Mezcla `comma_v0.1` en la revisión `5afc546d` | Solo licencias que cumplen la Open Definition, por documento, según sus autores | **Apta por subconjuntos**: PubMed (CC BY), LibreTexts, PressBooks, OERCommons, DOAB, libros en dominio público, arXiv, USGPO y Hansard. Excluir código (Stack V2, GitHub), YouTube, Wikiteam y StackExchange |
| [PleIAs/common_corpus](https://huggingface.co/datasets/PleIAs/common_corpus) ([artículo](https://arxiv.org/abs/2506.01732)) | Multilingüe; ES unos 46.500 M de tokens según la tabla del artículo | 2,27 billones de tokens, 4,49 TB, revisión `307910e4`, unos 10.000 archivos | Tarjeta: material sin derechos o con licencia libre, con licencia e idioma por documento | **Condicionada y pendiente de piloto.** Es la principal vía para libros, ciencia y gobierno en español. No está claro que los archivos estén separados por idioma, así que el coste de extracción está por medir. Riesgo de OCR histórico |
| [BOE](https://www.boe.es/informacion/aviso_legal/index.php) | ES, legal y administrativo | API de datos abiertos; volumen no medido | Condiciones de reutilización propias (licencia tipo de 2024), con atribución y señalado de modificaciones | **Condicionada**: solo legislación; excluir anuncios y resoluciones con datos personales |
| [Parlamento Europeo](https://www.europarl.europa.eu/legal-notice/en/) | EN y ES, debates | Corpus Europarl y sitio oficial | Reutilización autorizada citando la fuente, con la condición de reproducir el elemento completo y excepciones | **Pendiente**: la condición de integridad necesita criterio de dirección. Alternativa: la colección legal de Common Corpus |
| [Project Gutenberg](https://gutenberg.org/policy/permission.html) | EN y algo de ES, libros | Unos 75–80 mil libros | Dominio público en EE. UU. mayoritario; marca registrada; [acceso automático restringido](https://gutenberg.org/policy/robot_access.html) | **Apta solo a través de Common Pile o Common Corpus**; sin rastrear el sitio. La página de permisos respondió 503 en esta consulta |
| SciELO | ES, ciencia | Sin medir | Licencia variable por artículo, a veces ND | **Pendiente**: solo artículos CC BY verificados uno a uno |
| [google-deepmind/mathematics_dataset](https://github.com/google-deepmind/mathematics_dataset) y generador propio | Matemáticas procedurales EN; ES con plantillas propias | Ilimitado | Apache 2.0; código propio | **Apta**, con tope de proporción. Es texto sintético por reglas, sin modelo profesor, y se etiqueta como tal |
| [OpenAssistant/oasst2](https://huggingface.co/datasets/OpenAssistant/oasst2) | Conversaciones humanas, EN, ES y otros | 129 k mensajes de train y 6,6 k de validación | Apache 2.0 | **Reservada para SFT futuro**, filtrando idioma, `synthetic=false` y revisión |
| Stack Exchange | Preguntas y respuestas | — | CC BY-SA, pero la [descarga oficial exige no entrenar LLM](https://www.devclass.com/development/2024/07/30/stack-exchange-restricts-access-to-dump-of-user-contributed-data-critics-complain-this-contradicts-license/1625192) | **Excluida** para evitar el conflicto, también la copia de Common Pile |
| OpenStax | Libros de texto | — | CC BY-NC-SA y [aviso del editor contra el entrenamiento de LLM](https://help.openstax.org/s/article/Licensing-information-of-OpenStax-textbooks) (visto mediante búsqueda) | **Excluida** |
| [FineWeb](https://huggingface.co/datasets/HuggingFaceFW/fineweb) y [FineWeb2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) | Web | Decenas de TB | ODC-By sobre la base; derechos por página sin despejar | **Excluida de GEN-01**; revisar en GEN-02 |
| Corpus generados por modelos (TinyStories, Cosmopedia y similares) | Varios | — | — | **Excluidos**: equivalen a usar profesores externos |

## Evaluación, nunca entrenamiento

| Conjunto | Uso | Licencia vista | Precaución |
| --- | --- | --- | --- |
| [MultiBLiMP](https://huggingface.co/datasets/jumelet/multiblimp) | Pares mínimos de concordancia, incluye español | CC BY 4.0 | Mide solo concordancia sujeto-verbo |
| [Belebele](https://huggingface.co/datasets/facebook/belebele) | Comprensión lectora de elección múltiple, `spa_Latn` y `eng_Latn` | CC BY-SA 4.0 | Sus pasajes derivan de sitios Wikimedia: excluirlos del corpus |
| [XQuAD](https://huggingface.co/datasets/google/xquad) | Preguntas sobre artículos, ES y EN | CC BY-SA 4.0 | Excluir del corpus los artículos de origen |

La descarga de cualquiera de ellos requiere autorización en la subfase correspondiente.

## Referencias de método y hardware

- Hoffmann y otros, [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556). La regla de «unos 20 tokens por parámetro» es un resumen posterior de ese trabajo.
- Muennighoff y otros, [Scaling Data-Constrained Language Models](https://arxiv.org/abs/2305.16264): hasta unas 4 épocas la pérdida cambia poco frente a datos únicos.
- AMD, [Radeon RX 9060 XT](https://www.amd.com/en/products/graphics/desktops/radeon/9000-series/amd-radeon-rx-9060xt.html): potencia típica de placa 160 W para la variante de 16 GB (visto mediante búsqueda).
