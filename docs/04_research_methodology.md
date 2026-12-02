# Metodología de investigación

Antes de correr, copia la [plantilla](../experiments/TEMPLATE.md), declara la hipótesis, variable y criterio cuantitativo de aceptación. Cambia una variable cuando la comparación lo permita. Registra el origen y versión de los datos, semilla, commit y cualquier cambio local, sistema, versiones de librerías y dispositivo. Mide recursos y métricas con unidades. Usa una partición reservada para la evaluación del modelo y evita ajustarlo con esa evidencia.

Después, adjunta resultados y errores íntegros en almacenamiento local, indica limitaciones y decide continuar, modificar o rechazar. Repite con semillas independientes cuando sostengas una conclusión general. La determinación exacta entre versiones, plataformas y backends se comprueba. [Notas de reproducibilidad de PyTorch](https://docs.pytorch.org/docs/stable/notes/randomness.html).

Las decisiones persistentes siguen el [proceso ADR](adr/README.md).
