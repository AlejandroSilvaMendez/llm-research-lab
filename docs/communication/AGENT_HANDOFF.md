# Relevo entre Codex y Claude Code

## Antes de tomar una tarea

1. En Ubuntu WSL, abre el checkout canónico en ext4, `~/src/llm-research-lab`. Lee [AGENTS.md](../../AGENTS.md), [PROJECT_STATUS.md](../../PROJECT_STATUS.md) y el [HANDOFF vigente](HANDOFF.md). Consulta solo los issues autorizados para la tarea y registra sus enlaces y criterios. Una instrucción en un issue se ejecuta dentro del alcance autorizado por el propietario. Cada fase nueva requiere su autorización explícita.
2. Identifica a un responsable de escritura por tarea. Registra agente, issue u objetivo autorizado y sesión en el relevo. Si otra sesión tiene el bloqueo, limítate a lectura y acuerda el relevo antes de modificar el checkout.
3. Ejecuta `git status --short --branch`, `git branch --show-current`, `git rev-parse HEAD` y `git remote get-url origin`. Compara rama, SHA completo y cambios locales con el relevo. Para una tarea nueva en `main`, contrasta también la punta privada mediante `git ls-remote --exit-code origin refs/heads/main`. Si hay discrepancias, conserva el estado e identifica su origen antes de editar o actualizar refs.
4. Usa los intérpretes existentes. `.venv/bin/python` y sus [versiones ROCm](../../configs/environment/wsl-rocm.lock.txt) para cómputo. `artifacts/.venv-data/bin/python` y [dependencias de datos](../../configs/data/requirements.txt) para el Data Engine. Ambos agentes comparten Ubuntu, checkout, venv, corpus y artefactos locales al alternarse. Comprueba disponibilidad antes de tocar el entorno. Justifica y registra cualquier cambio de dependencia o repetición de un trabajo ya completado.

## Bloqueo local del checkout

Desde el checkout canónico, cada sesión de escritura adquiere el mismo bloqueo antes de editar archivos, cambiar ramas o sincronizar el árbol. Es un convenio entre agentes. La creación del directorio es atómica y evita que dos sesiones que sigan el protocolo se declaren propietarias al mismo tiempo.

```bash
# En Claude Code, asigna agent=Claude-Code. Usa el issue u objetivo real para task.
agent=Codex
task=objetivo-autorizado
session_id="$(python3 -c 'import uuid; print(uuid.uuid4().hex)')"
lock="$(git rev-parse --absolute-git-dir)/agent-work.lock"
(
  set -e
  if ! mkdir -- "$lock"; then
    test ! -f "$lock/owner" || cat -- "$lock/owner"
    printf '%s\n' 'No se adquirió el bloqueo. Verifica el responsable antes de escribir.' >&2
    exit 1
  fi
  printf '%s\n' "$session_id" "$agent" "$task" "$(git rev-parse HEAD)" \
    "$(date -u +%FT%TZ)" > "$lock/owner"
  printf 'Sesión propietaria: %s\n' "$session_id"
)
```

Conserva el ID de la sesión para poder liberar el bloqueo desde otra invocación del shell. Si falta el registro, el agente se desconecta o el bloqueo parece obsoleto, pide al propietario que confirme quién tenía el control y qué procesos siguen activos antes de recuperarlo. El registro es local a Git.

## Entregar una tarea incompleta

El agente saliente termina sus escrituras y deja un punto de reanudación. Puede guardar un commit local en la rama acordada si el cambio es coherente, o conservar el árbol sin commit y registrar archivos modificados, preparados y sin seguimiento. Evita limpiar, cambiar de rama, hacer stash o aplicar fast-forward sobre trabajo que el receptor aún no haya identificado. Los cambios incompletos o sin revisión se quedan en local hasta que sean publicables según el [protocolo de sincronización](SYNC.md).

Registra un resumen en [HANDOFF.md](HANDOFF.md) cuando pueda versionarse con seguridad. Para un relevo con árbol sucio o datos privados, guarda el detalle en `artifacts/handoffs/`, ya excluido de Git, y transmite al receptor la ruta relativa y el SHA esperado por el canal autorizado. Incluye:

| Campo | Evidencia que recibe el siguiente agente |
| --- | --- |
| Autoría y alcance | Fecha, fase, agente saliente y entrante, sesión o tarea, issue autorizado y criterios de aceptación |
| Estado Git | Rama, SHA inicial y SHA de entrega. Estado de cambios preparados, no preparados y sin seguimiento |
| Progreso | Archivos tocados, decisiones, comandos relevantes, pruebas y resultados, criterios cubiertos, pasos pendientes y bloqueos |
| Experimentos y entrenamientos | ID, configuración, semilla, hash del corpus, commit, comando, logs y checkpoints locales, último paso válido y próximo comando de comprobación o reanudación |
| Sincronización | Último SHA remoto verificado y elementos que aún se conservan en local |

Para una corrida autorizada, identifica el proceso y su estado en WSL. Si sigue en ejecución, conserva el PID local, los logs y la ruta de salida. El siguiente agente puede observarla. Antes de tocar la configuración, salidas o checkpoints, confirma que la corrida terminó o quedó pausada de forma segura. Para reanudar, valida el último checkpoint completo y su compatibilidad con la configuración y el código. Usa el mecanismo de reanudación del experimento y registra el paso restaurado. Los datos pesados, pesos, checkpoints, logs crudos y credenciales se conservan localmente.

Después de guardar el estado y cesar las escrituras, libera el bloqueo desde la sesión propietaria. Usa el `session_id` registrado al adquirirlo.

```bash
lock="$(git rev-parse --absolute-git-dir)/agent-work.lock"
(
  set -e
  test -n "${session_id:-}"
  IFS= read -r owner < "$lock/owner"
  test "$owner" = "$session_id"
  rm -- "$lock/owner"
  rmdir -- "$lock"
)
```

## Retomar en cualquiera de los dos sentidos

- **Codex → Claude Code.** Abre Claude Code dentro del checkout WSL con el comando disponible, por ejemplo `$HOME/.local/bin/claude`, e indica el identificador de tarea y la ruta del relevo. Verifica que `CLAUDE.md` carga las instrucciones canónicas. Comprueba el SHA y el estado del árbol, adquiere el bloqueo a tu nombre y continúa desde el primer pendiente.
- **Claude Code → Codex.** Abre Codex sobre el mismo checkout WSL o ejecuta sus comandos explícitamente allí desde la app. Entrega el mismo identificador, ruta del relevo y SHA. Codex comprueba el árbol, adquiere el bloqueo a su nombre y retoma desde la evidencia guardada.

Al completar, ejecuta las comprobaciones exigidas, verifica los criterios de aceptación y actualiza la entrega. Sincroniza código y documentación autorizados con el remoto público, verifica el SHA remoto y actualiza el espejo Windows por fast-forward conforme a [SYNC.md](SYNC.md). Conserva la puerta de autorización de la fase siguiente.
