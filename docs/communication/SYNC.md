# Sincronización pública y recuperación

Ubuntu en WSL es el checkout canónico. Usa `~/src/llm-research-lab` en ext4 para cambios, pruebas y entrenamiento. Windows conserva un espejo local para consulta. GitHub público es la referencia remota de código, documentación y seguimiento saneados. Los activos del laboratorio son privados. La rama de colaboración es `main` y el remoto es `origin`.

## Inicio y cierre

Identifica el checkout correcto y comprueba `git status --short --branch`, `git remote get-url origin` y el nombre del propietario. Verifica la visibilidad pública autorizada con la API autenticada de GitHub o `gh repo view --json nameWithOwner,visibility,defaultBranchRef`. Empieza desde el remoto con `git pull --ff-only origin main` si el árbol está limpio.

Al cerrar una fase, ejecuta las pruebas y revisa aceptación. Actualiza estado, handoff, entregas históricas, índice experimental, CHANGELOG y documentos de fase. Inspecciona el diff y los objetos alcanzables desde la rama a subir. Compara con las exclusiones y revisa secretos, tamaño, rutas personales y licencias. Usa commits descriptivos. Comprueba la visibilidad del destino autorizado antes y después de publicar:

```bash
git fetch origin
git push origin refs/heads/main:refs/heads/main
git rev-parse HEAD
git ls-remote --exit-code origin refs/heads/main
```

Los hashes deben coincidir. Ante divergencia, conserva el trabajo en una rama local y revisa los commits entrantes antes de continuar. La fase siguiente requiere autorización. Una fase bloqueada admite una entrega parcial coherente que declare las pruebas pendientes.

## Espejo y recuperación

En el espejo Windows limpio, usa `git pull --ff-only origin main`. Mantén el contenido intensivo fuera de NTFS y Git. Ante pérdida de código, clona desde el remoto público autorizado. Reproduce datos con la configuración y las revisiones fijadas. Preserva el corpus, caché, logs, venv y archivos locales antes de modificar un checkout.

El historial original anterior a GitHub se conserva en la rama local `archive/pre-github`. Es para recuperación y comparación local. Publica mediante el refspec explícito de `main` y evita `--all` y `--mirror`. Las referencias vigentes que describen experimentos usan hashes de la historia saneada. El resumen de manifiesto distingue el hash real del código de construcción y su equivalente publicado.

Git Credential Manager o GitHub CLI administran la autenticación fuera del repositorio. Si Git solicita acceso, verifica la cuenta mediante el flujo oficial. Evita guardar tokens en remotos, scripts, logs o archivos de configuración versionados. [Git Credential Manager](https://github.com/git-ecosystem/git-credential-manager) · [GitHub CLI](https://cli.github.com/manual/gh_auth_login)

## Publicación autorizada

Comparte código, documentación, configuración y evidencia agregada. Deja en local datasets, checkpoints, pesos, cachés, venv, secretos, temporales y logs. Evita exportar muestras de texto o material de terceros sin condiciones de redistribución revisadas. El snapshot de Wikipedia y sus cláusulas de atribución se documentan en el [registro de fuentes](../research/data-sources.md). El resumen de fase publica resultados porcentuales, hashes y referencias. Las licencias y atribuciones de esos insumos se conservan separadamente de la licencia Apache 2.0 del código y documentación propios, según el aviso de distribución.

Un trabajador de datos activo usa el checkout operativo fijado al inicio. Prepara y publica cambios desde un checkout separado y concilia el checkout operativo tras la parada normal de la corrida.
