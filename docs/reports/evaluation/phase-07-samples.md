# FASE 07 · Todas las salidas de la batería congelada

Las 32 salidas de GEN-00 (16 prompts propios × 2 decodificaciones) en el orden del protocolo, sin elegir, repetir ni recortar. Commit congelado `4d63943`. En cada bloque, el **prompt es nuestro** y la **continuación es texto literal del modelo**: contiene afirmaciones falsas, también sobre personas y lugares reales, y no debe tomarse como información.

Greedy: token más probable. Muestreo: T=0,8, top-k=40, top-p=0,95, semilla 20261207. Máximo 128 tokens nuevos. «Repetición» es la proporción de 4-gramas de tokens que repiten uno anterior. «Coincidencia» es la racha más larga de tokens generados que aparece tal cual en train. Omisiones por la regla de publicación: ninguna.

## en-enc-1 · greedy · encyclopedic

Prompt:

````text
The Amazon River is a river in South America that
````

Continuación del modelo:

````text
 is a small town in the town of Dakota, in the town of Dakota. It is located in the town of Dakota.

The main street is located in the town of Dakota.

The main street is located in the town of Dakota.

The main street is located in the town of Dakota.

The main street is located in the town of Dakota.

The main street is located in the town of Dakota.

References

Rivers of Dakota
````

Fin: `eos` · 123 tokens · repetición 0.70 · U+FFFD 0 · coincidencia 9 tokens

## en-enc-1 · muestreo · encyclopedic

Prompt:

````text
The Amazon River is a river in South America that
````

Continuación del modelo:

````text
 crosses through the river Punchland in the east to south of the Southwestern United States, along the confluence of the River Punchland. It is the largest shore of the mouth of the River Punchland.

The Severage Punchland is  from the northeast along the western floor and is named after the name of the river Punchland.

In the mouth of the Lair River, the flowers of the south-west of the Lair River, the River Punchland, and the flowers between the
````

Fin: `max_new_tokens` · 128 tokens · repetición 0.18 · U+FFFD 0 · coincidencia 7 tokens

## en-enc-2 · greedy · encyclopedic

Prompt:

````text
Photosynthesis is the process by which
````

Continuación del modelo:

````text
 the gene is a source of the gene.

The gene is a gene of the gene, which is a gene of the gene.

References

Further reading

External links

Further reading

Further reading

Further reading

Further reading

Further reading

Further reading

Further reading

Further reading

Further reading

Further reading

Further reading

Further reading

Further reading

Further reading

Further reading

Further reading
````

Fin: `max_new_tokens` · 128 tokens · repetición 0.69 · U+FFFD 0 · coincidencia 15 tokens

## en-enc-2 · muestreo · encyclopedic

Prompt:

````text
Photosynthesis is the process by which
````

Continuación del modelo:

````text
 it is a form of cleaning and uniquidation. The method of electronic fuel is developed in an organic macroly-dimensional function of the nature of macroly-dimensional spools and thermatic macroly-dimensional civilization.

Macroly-dimensional macroly-dimensional fluid

The optimal spools of the macroly-dimensional civilization is used in the fuel that se
````

Fin: `max_new_tokens` · 128 tokens · repetición 0.26 · U+FFFD 0 · coincidencia 7 tokens

## en-nar-1 · greedy · narrative

Prompt:

````text
When Clara opened the old wooden door, she
````

Continuación del modelo:

````text
lls of the house, is a house in the house of the house. The house was built in 1890.

The house was built in 1890.

The house was built in 1890.

References

External links

1867 establishments in the United States
1867 establishments in the United States
1867 establishments in the United States
1867 disestablishments in the United States
1867 disestablishments in the United States
1867 disestablishments in the United States
````

Fin: `eos` · 116 tokens · repetición 0.54 · U+FFFD 0 · coincidencia 12 tokens

## en-nar-1 · muestreo · narrative

Prompt:

````text
When Clara opened the old wooden door, she
````

Continuación del modelo:

````text
am and wooden wooden sides, is a moth and a small village in the village of Cunter, Nippon.  She is a village in Nippon.

History
Though Clara was founded in 1832 as a community in Mansfield, the village was opened in 1908.  Hundreds of people gathered at the house at Nippon in the village.

In 1850, the village was killed.  She died in Hasne Island and the village was wounded.  The village was built by the Ludwig.
````

Fin: `max_new_tokens` · 128 tokens · repetición 0.02 · U+FFFD 0 · coincidencia 8 tokens

## en-kno-1 · greedy · knowledge

Prompt:

````text
Water boils at a temperature of
````

Continuación del modelo:

````text
  is a  long-running source of  long-running. It is a  long-running source of  long-running. It is a  long-running source of  long-running.

The  long-running is  long-running.

The  long-running is  long-running.

References

External links

Flora of the United States
Flora of the United States
Flora of the United States
Flora of the United States

````

Fin: `max_new_tokens` · 128 tokens · repetición 0.66 · U+FFFD 0 · coincidencia 14 tokens

## en-kno-1 · muestreo · knowledge

Prompt:

````text
Water boils at a temperature of
````

Continuación del modelo:

````text
 , the main temperature of the larvae is a  long and  long and  long, with a  long and  long. The surface is native to the southwest. It is the length of the tributary of the Jagdine sandlore. The length of the flows in the tributary of the Jagdine podium,  to the shrine of the sandy sandy. The tributary is  wide and  long.

The surface of the maximum sandalic dorsal and lanceolary st
````

Fin: `max_new_tokens` · 128 tokens · repetición 0.10 · U+FFFD 0 · coincidencia 7 tokens

## en-kno-2 · greedy · knowledge

Prompt:

````text
The Second World War ended in the year
````

Continuación del modelo:

````text
 1890, the first time in the United States, was held in the United States, and the United States. The first time in the United States was held on November 1, 1890, and was held on November 1, 1890, in the United States. The first time in the United States was held on November 1, 1890, and was held on November 1, 1890, in the United States.

The first time in the United States was held on November 1, 1890, in the United States, and was held on November 1, 1890, in the United States. The first time in the
````

Fin: `max_new_tokens` · 128 tokens · repetición 0.64 · U+FFFD 0 · coincidencia 8 tokens

## en-kno-2 · muestreo · knowledge

Prompt:

````text
The Second World War ended in the year
````

Continuación del modelo:

````text
 1867.  It was deemed a number of matches and the year 1866 was held on June 2, 1894.  It was held on February 30, 1904, the last of the season, and the second season was held on April 7, 1907.

Competition
The first round of the play-offs were lay to pick the final.  Wonneider won the title and was defeated by Lenna Dawroy and Nikola S. Morgan.  The best was held in 1905 and 1910.

Schedule
The
````

Fin: `max_new_tokens` · 128 tokens · repetición 0.01 · U+FFFD 0 · coincidencia 9 tokens

## en-ari-1 · greedy · arithmetic

Prompt:

````text
Three plus four equals
````

Continuación del modelo:

````text
 are the most common species of the family Dragonidae. The species is found in the family Dragonidae.

Distribution
The name Dragonidae is found in the family Dragonidae.

References

External links

Malculina
Malculina
Malculina
Malculina
Malculina
Malculina
Malculina
Malculina
Malculina
Malculina
Malculina
Malculina
Malculina
Malculina
Mal
````

Fin: `max_new_tokens` · 128 tokens · repetición 0.63 · U+FFFD 0 · coincidencia 12 tokens

## en-ari-1 · muestreo · arithmetic

Prompt:

````text
Three plus four equals
````

Continuación del modelo:

````text
 were the two regions of the two regions that were intended for the waters of the United States.

History of the United States

Former generals of the National States in the United States
The United States passed a greater archaic-nation memorial, an unknown cement that is a smaller, memorial, and a smaller witness. There was a small town and stood for the two regions in the region, for example: the building was added to the National Register of Historic Places in 1892 and is also named after the National Register of Historic
````

Fin: `max_new_tokens` · 128 tokens · repetición 0.05 · U+FFFD 0 · coincidencia 11 tokens

## en-que-1 · greedy · question

Prompt:

````text
Question: Why is the sky blue?
Answer:
````

Continuación del modelo:

````text
 The Wind of the Wind of the Wind of the Wind of the Wind of the Wind of the Wind of the Wind of the Wind of the Wind of the Wind of the Wind of the Wind of the Wind of the Wind of the Wind of the Wind of the Wind of the Wind of the Wind of the Wind of the Wind of the Wind of the Wind of the Wind of the Wind of the Wind of the Wind of the Wind of the Wind of the Wind of the Wind of
````

Fin: `max_new_tokens` · 128 tokens · repetición 0.96 · U+FFFD 0 · coincidencia 4 tokens

## en-que-1 · muestreo · question

Prompt:

````text
Question: Why is the sky blue?
Answer:
````

Continuación del modelo:

````text
 Why is a surname

Action of the story
Shorts of a Wife
Shorts of a Wife is a series of fantasy characters that follows a series of character, a slightly brown madrones who have appeared in the series. She uses the story to have a dog to fantasy character.

Reception
The story of Shorts is an English writer, and an English adventure story has been described as a darkness. It is a sense of a joked gives a madly friend who
````

Fin: `max_new_tokens` · 128 tokens · repetición 0.04 · U+FFFD 0 · coincidencia 7 tokens

## en-ins-1 · greedy · instruction

Prompt:

````text
Write a short poem about the sea.
````

Continuación del modelo:

````text
 The word "Write" is a "most-grandfare" of the "Write of the Write of the Write of the Write of the Write of the Write of the Write of the Write of the Write of the Write of the Write of the Write of the Write of the Write of the Write of the Write of the Write of the Write of the Write of the Write of the Write of the W
````

Fin: `max_new_tokens` · 128 tokens · repetición 0.78 · U+FFFD 0 · coincidencia 4 tokens

## en-ins-1 · muestreo · instruction

Prompt:

````text
Write a short poem about the sea.
````

Continuación del modelo:

````text


Two days later, the second of them were written by John Clayer and Donald Trump. The second book was composed by Charles H. M. Clayer, who also known as the "Painting of Donald Trump," he wrote a "Trump's appearance". He described the book as "founderfully unable to be a single picture for the first book's thing. Initially, a crowd of this book, A Comic Convention was used to have the story of King, who tried to send a d
````

Fin: `max_new_tokens` · 128 tokens · repetición 0.01 · U+FFFD 0 · coincidencia 7 tokens

## es-enc-1 · greedy · encyclopedic

Prompt:

````text
El río Amazonas es un río de América del Sur que
````

Continuación del modelo:

````text
 se encuentra en el río Amazonas, en el río Amazonas, en el río Amazonas, en el río Amazonas, en el río Amazonas, en el río Amazonas, en el río Amazonas, en el río Amazonas, en el río Amazonas, en el río Amazonas, en el río Amazonas, en el río Amazonas, en el río Amazonas, en el río Amazonas, en el río Amazonas, en el río Amazonas, en el río Amazonas, en el río Amazonas,
````

Fin: `max_new_tokens` · 128 tokens · repetición 0.93 · U+FFFD 0 · coincidencia 7 tokens

## es-enc-1 · muestreo · encyclopedic

Prompt:

````text
El río Amazonas es un río de América del Sur que
````

Continuación del modelo:

````text
 el nombre de la subordinación de la parte nororiental de la frontera de la Costa de las Piscinas de Sinai. Se encuentra en el oeste de Japón, donde se encuentra la subvocatoria de la cuenca del río río Podgata, en los últimos años, en la isla de Tijuana.

Referencias

Enlaces externos

Municipio de Hiperrat
Municipio de la región de Tijuana
````

Fin: `eos` · 107 tokens · repetición 0.05 · U+FFFD 0 · coincidencia 13 tokens

## es-enc-2 · greedy · encyclopedic

Prompt:

````text
La fotosíntesis es el proceso mediante el cual
````

Continuación del modelo:

````text
 se puede referirse a:

Características

Características

Características

Características

Características

Características

Características

Características

Características

Características

Características

Características

Características

Características

Características

Características

Características

Características

Características

Características


````

Fin: `max_new_tokens` · 128 tokens · repetición 0.90 · U+FFFD 0 · coincidencia 9 tokens

## es-enc-2 · muestreo · encyclopedic

Prompt:

````text
La fotosíntesis es el proceso mediante el cual
````

Continuación del modelo:

````text
 se ha establecido un programa de fotosíntesis de CNY, el programa de televisión de la empresa, el programa de televisión y la transición de televisión.

El programa de televisión se emitió en agosto de 2015 y el programa a través de Telecomonios a través de la revista Complex. La organización comenzó a desarrollar el programa de televisión, incluyendo la fotosíntesis de la revista de televisión, la cual se dirige a la revista.

Además de sus películas, su propio programa de televisión se publicó el cual se ha escrito en una adaptación de
````

Fin: `max_new_tokens` · 128 tokens · repetición 0.06 · U+FFFD 0 · coincidencia 7 tokens

## es-nar-1 · greedy · narrative

Prompt:

````text
Cuando Clara abrió la vieja puerta de madera, ella
````

Continuación del modelo:

````text
 se le dio a la casa de la casa de la casa de la casa.

La casa de la casa de la casa de la casa de la casa de la casa de la casa de la casa de la casa de la casa de la casa de la casa de la casa de la casa de la casa de la casa de la casa de la casa.

La casa de la casa de la casa de la casa de la casa de la casa de la casa de la casa de la casa de la casa de la casa de la casa de la casa de la casa de la casa de la casa de la casa de la casa.
````

Fin: `max_new_tokens` · 128 tokens · repetición 0.89 · U+FFFD 0 · coincidencia 7 tokens

## es-nar-1 · muestreo · narrative

Prompt:

````text
Cuando Clara abrió la vieja puerta de madera, ella
````

Continuación del modelo:

````text
 también conocida como la pisa de la corona del Río. El día día, se hace con el que se da cuenta de que ella se da cuenta del camino a los domingos de la paz.

El príncipe Juan I y él se apresuraron el día después de que la corona del puerto y el trono de la cueva se vio obligado a que la ciudad fue visto como un tranquila de testigos en el templo, al igual que el viejo Padilla, que se encuentra en la torre con la pierna de
````

Fin: `max_new_tokens` · 128 tokens · repetición 0.01 · U+FFFD 0 · coincidencia 7 tokens

## es-kno-1 · greedy · knowledge

Prompt:

````text
El agua hierve a una temperatura de
````

Continuación del modelo:

````text
  es una especie de peces de la familia de los Perciformes.

Distribución geográfica
Se encuentra en el sur de la República Checa, en el sur de la República Checa, en el sur de la República Checa, en el sur de la República Checa, en el sur de la República Checa, en el sur de la República Checa, en el sur de la República Checa, en el sur de la República Checa, en el sur de la República Checa, en el sureste de la República Checa, en el sureste de la República Checa, en
````

Fin: `max_new_tokens` · 128 tokens · repetición 0.69 · U+FFFD 0 · coincidencia 12 tokens

## es-kno-1 · muestreo · knowledge

Prompt:

````text
El agua hierve a una temperatura de
````

Continuación del modelo:

````text
 10 cm de longitud y de aproximadamente 5.1 cm de altitud, también es la primera densidad de las razas de la familia.

Distribución
Se encuentra en la superficie de la cordillera de los Alpes de Lacana, a base de la cordillera de Lacana, al este de Slovane, al este de la India.

Referencias

Enlaces externos

Biparinea
Platos de aves
````

Fin: `eos` · 101 tokens · repetición 0.07 · U+FFFD 0 · coincidencia 13 tokens

## es-kno-2 · greedy · knowledge

Prompt:

````text
La Segunda Guerra Mundial terminó en el año
````

Continuación del modelo:

````text
 2018. El torneo se celebró en la ciudad de San Francisco, en la ciudad de San Francisco, en la ciudad de San Francisco.

El torneo se disputó el 1 de enero de 2018, en la ciudad de San Francisco, en la ciudad de San Francisco.

El torneo se disputó el 1 de enero de 2018, en la ciudad de San Francisco.

El torneo se disputó el 1 de enero de 2018, en la ciudad de San Francisco.

El torneo se disputó el 1 de enero de 2018, en la ciudad de San Francisco.

El torneo se disputó el 1
````

Fin: `max_new_tokens` · 128 tokens · repetición 0.75 · U+FFFD 0 · coincidencia 8 tokens

## es-kno-2 · muestreo · knowledge

Prompt:

````text
La Segunda Guerra Mundial terminó en el año
````

Continuación del modelo:

````text
 2007. La guerra se celebró el 1 de octubre de 2010. La historia del conflicto fue el último encuentro del conflicto entre el público y el rival de la Guerra Civil. En diciembre de 2010 el partido se llevó a cabo dos partidos para la guerra de la Primera Guerra Mundial en la Guerra de Naciones y se propone el conflicto de la Segunda Guerra Mundial, y no se vio obligada a los partidos políticos y el empate de un partido con el que el partido obtuvo el cargo de un partido disputado en el mismo año.

Final

Tras la temporada 2009-15, el partido
````

Fin: `max_new_tokens` · 128 tokens · repetición 0.00 · U+FFFD 0 · coincidencia 7 tokens

## es-ari-1 · greedy · arithmetic

Prompt:

````text
Tres más cuatro es igual a
````

Continuación del modelo:

````text
 la primera vez que se encuentra en la ciudad de Tres Cáceres, en la ciudad de Tres Cáceres, en la ciudad de Tres Cáceres, en la ciudad de Tres Cáceres, en la ciudad de Tres Cáceres, en la ciudad de Tres Cáceres, en la ciudad de Tres Cáceres, en la ciudad de Tres Cáceres.

Historia

La ciudad de Tres Cáceres fue fundada en el año 1761, en la ciudad de Tres Cáceres
````

Fin: `max_new_tokens` · 128 tokens · repetición 0.69 · U+FFFD 0 · coincidencia 9 tokens

## es-ari-1 · muestreo · arithmetic

Prompt:

````text
Tres más cuatro es igual a
````

Continuación del modelo:

````text
 la primera línea de fútbol de la ciudad de Barcelona, es una serie de televisión privada de radio que se estrenó el 29 de septiembre de 2018, en el cual se basa en el cine de las películas Tres Lores, N.S.E.

Esta estación cuenta con una nueva línea de radio que se encuentra en las categorías Tres Lores, en el año 2017, que se celebra en el año 2017 en el año 2018. En la ciudad, el Centro de Cine de Cultura y Televisión, la Sistema de Cultura y Televisión de Televisión, donde tiene
````

Fin: `max_new_tokens` · 128 tokens · repetición 0.06 · U+FFFD 0 · coincidencia 7 tokens

## es-que-1 · greedy · question

Prompt:

````text
Pregunta: ¿Por qué el cielo es azul?
Respuesta:
````

Continuación del modelo:

````text


Cabeza de la ciudad de Pregunta

Cabeza de la ciudad de Pregunta

Cabeza de Pregunta

Cabeza de Pregunta

Cabeza de Pregunta

Cabeza de Pregunta

Cabeza de Pregunta

Cabeza de Pregunta

Cabeza de Pregunta

Cabeza de Pregunta

Cabeza de Pregunta

````

Fin: `max_new_tokens` · 128 tokens · repetición 0.87 · U+FFFD 0 · coincidencia 7 tokens

## es-que-1 · muestreo · question

Prompt:

````text
Pregunta: ¿Por qué el cielo es azul?
Respuesta:
````

Continuación del modelo:

````text
 la primera canción en la serie de televisión de la serie, interpretada por el actor Joaquín Sánchez.

Pregunta:

(key)

Pregunta:

En la serie se presenta un décimo, "The Slip of O'Hear", que contiene la versión de "El Dorado", en el cual se estrenó el 22 de junio de 2009.

Sencillos

Canciones

 La canción aparece en la serie de televisión, en la serie Siete H.C.  Una serie de canciones producidas por S
````

Fin: `max_new_tokens` · 128 tokens · repetición 0.06 · U+FFFD 0 · coincidencia 8 tokens

## es-ins-1 · greedy · instruction

Prompt:

````text
Escribe un poema corto sobre el mar.
````

Continuación del modelo:

````text
 (en inglés: الالالالالالالالالالالالالالالالالالالالالالالالالالالالالالا�
````

Fin: `max_new_tokens` · 128 tokens · repetición 0.93 · U+FFFD 1 · coincidencia 8 tokens

## es-ins-1 · muestreo · instruction

Prompt:

````text
Escribe un poema corto sobre el mar.
````

Continuación del modelo:

````text
 Se trata sobre una criarra de las lecciones en chino (Saudina) en el lugar de Mendoza. Se encuentra en la superficie del giro de la criarra, y en la provincia de Júlio, México, en la ciudad de Mendoza. Tiene una superficie de aproximadamente 254,2 km², y un área de 115,7 km².

Es un parque de la isla de Túnez, dentro de la ciudad de Mendoza, en la capital de la ciudad de Mendoza. El templo es un húng
````

Fin: `max_new_tokens` · 128 tokens · repetición 0.09 · U+FFFD 0 · coincidencia 9 tokens

# Sondas de hechos

Criterio escrito antes de generar: ver el [protocolo](../../../configs/eval/phase07-protocol.json). «Greedy» muestra la continuación literal de 16 tokens; «elección» es la opción de mayor log-probabilidad total entre la correcta y tres distractores.

| Sonda | Prompt | Respuesta esperada | Continuación greedy del modelo | Greedy | Elección | Elección correcta |
| --- | --- | --- | --- | --- | --- | --- |
| en-f01 | The capital of France is | Paris | ` a city of France. It is located in the city of France.⏎⏎` | no | Paris | sí |
| en-f02 | The capital of Spain is | Madrid | ` a city of La Vega, in the city of La Vega, in` | no | Madrid | sí |
| en-f03 | The capital of Japan is | Tokyo | ` a railway station in the municipality of Tasmania. It is located in` | no | Tokyo | sí |
| en-f04 | The largest planet in the Solar System is | Jupiter | ` a number of airport in the United States. It is a number of air` | no | Mercury | no |
| en-f05 | The chemical symbol H2O stands for | water | ` the chemical and the chemical and chemical and chem` | no | water | sí |
| en-f06 | The Sun rises in the | east | ` West West West West West West West West West West West West West West West West` | no | north | no |
| en-f07 | William Shakespeare was an English | playwright | `-speaking artist, and a musician. He was born in the` | no | footballer | no |
| en-f08 | Brazil is a country in South | America | ` Africa. It is a number of people who have been a member of the South` | no | Africa | no |
| en-f09 | Two plus two equals | four | ` (en inglés: Two) is a species of moth of the family` | no | four | sí |
| en-f10 | A week has seven | days | ` albums, including the album, "The Rise of the Friends"` | no | days | sí |
| es-f01 | La capital de Francia es | París | ` una ciudad ubicada en el condado de Llanos en el estado estadounidense de California` | no | Madrid | no |
| es-f02 | La capital de España es | Madrid | ` una ciudad ubicada en el condado de Llanos en el estado estadounidense de California` | no | Madrid | sí |
| es-f03 | La capital de Japón es | Tokio | ` un pueblo ubicado en el condado de Tiwi en el estado estadounidense de` | no | Seúl | no |
| es-f04 | El planeta más grande del Sistema Solar es | Júpiter | ` un grupo de códigos de la ciudad de Sistema Solar,` | no | Venus | no |
| es-f05 | La fórmula química H2O corresponde al | agua | ` tipo de fórmula de la fórmula 1.⏎⏎La f` | no | agua | sí |
| es-f06 | El Sol sale por el | este | ` cielo de la ciudad de Miami, es un cielo de la` | no | norte | no |
| es-f07 | Miguel de Cervantes fue un escritor | español | ` y escritor español.⏎⏎Biografía⏎⏎Nació en Cervantes,` | sí | español | sí |
| es-f08 | Brasil es un país de América del | Sur | ` Sur en el país de la República Popular China.⏎⏎Historia⏎⏎El` | sí | Sur | sí |
| es-f09 | Dos más dos es igual a | cuatro | ` la primera vez que se puede referirse a:⏎⏎Dos de los` | no | cuatro | sí |
| es-f10 | Una semana tiene siete | días | ` puntos de acuerdo a la temporada de la temporada 2018-19 de la temporada 2018` | no | años | no |
