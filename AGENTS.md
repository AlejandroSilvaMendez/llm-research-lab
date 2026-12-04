# Instrucciones permanentes para agentes

Lee README, PROJECT_CHARTER, ROADMAP y la documentación de la ruta que vas a modificar. Respeta la fase activa y espera autorización explícita antes de empezar una posterior. El propietario autorizó FASE 06, el primer preentrenamiento real de GEN-00 ([issue #6](https://github.com/AlejandroSilvaMendez/llm-research-lab/issues/6)), con FASE 05.5 aprobada en el [issue #5](https://github.com/AlejandroSilvaMendez/llm-research-lab/issues/5). El propietario autorizó después FASE 07, inferencia y evaluación ([issue #7](https://github.com/AlejandroSilvaMendez/llm-research-lab/issues/7)): test puede leerse solo desde `llm_lab.evaluation.reserved`, en modo evaluación y según el protocolo congelado en `configs/eval/phase07-protocol.json`; nunca para entrenar, ajustar o seleccionar. El propietario difirió FASE 08 y adelantó FASE 09, revisión y diseño de GEN-01 ([issue #8](https://github.com/AlejandroSilvaMendez/llm-research-lab/issues/8)): solo documentación, estimaciones y lectura de fuentes. Dirección técnica [aprobó el diseño provisional](https://github.com/AlejandroSilvaMendez/llm-research-lab/issues/8#issuecomment-7367362921). El propietario autorizó G1.1 y su extensión G1.1b, exclusivamente CPU y hasta 5 GB de transferencia acumulada entre ambas ([revisión G1.1](https://github.com/AlejandroSilvaMendez/llm-research-lab/issues/9#issuecomment-7367944150), [issue #10](https://github.com/AlejandroSilvaMendez/llm-research-lab/issues/10)). Dirección técnica [autorizó condicionalmente G1.2 a 150 M](https://github.com/AlejandroSilvaMendez/llm-research-lab/issues/10#issuecomment-7368894378) y el propietario habilitó la [adquisición por hitos](https://github.com/AlejandroSilvaMendez/llm-research-lab/issues/11). El motor se detuvo en el primer hito y conserva un parcial. Dirección técnica aceptó el motor inicial y definió la recuperación. El propietario autorizó [G1.2r](https://github.com/AlejandroSilvaMendez/llm-research-lab/issues/12) con el mismo presupuesto, cuotas y puertas. Consulta el estado de la recuperación antes de operar sobre el diario compartido. G1.3, G1.4a, G1.4b, el entrenamiento y FASE 08 requieren autorizaciones separadas. GEN-00 se conserva sin cambios como referencia. FASE 04 consta como [aprobada por dirección técnica](https://github.com/AlejandroSilvaMendez/llm-research-lab/issues/3#issuecomment-7363402557). Cualquier ajuste de pesos fuera de la corrida de FASE 06, y toda fase posterior, requiere autorización explícita. Ubuntu en ext4 es el checkout canónico. GitHub público es la referencia de código y documentación saneados. Mantén privados activos, datos reservados e historial local. Usa la copia local de Windows como espejo mediante fast-forward.

- Escribe código, identificadores y configuración en inglés y documentación de proyecto principalmente en español.
- Justifica dependencias nuevas y fija las versiones demostradas. Usa entornos aislados.
- Emplea pesos propios aleatorios para el modelo. Solicita autorización antes de usar pesos externos; el fine-tuning de un modelo de terceros no sustituye el preentrenamiento propio.
- Registra fallos, estados pendientes y límites de prueba. Identifica el backend en las evidencias y reporta cualquier ejecución CPU explícitamente.
- Etiqueta estimaciones, soporte publicado y mediciones por separado. Ejecuta las pruebas pertinentes antes de cerrar trabajo.
- Registra decisiones significativas como ADR. Actualiza documentación y CHANGELOG.
- Conserva compatibilidad con formatos y llamadas anteriores cuando sea razonable.
- Solicita autorización antes de operaciones destructivas o cambios sensibles. Respeta las restricciones del acta. No incluyas credenciales, datasets privados ni checkpoints masivos en commits.

## Alternancia entre agentes

Codex y Claude Code usan estas instrucciones canónicas. Antes de editar, sigue el [protocolo de relevo](docs/communication/AGENT_HANDOFF.md) para comprobar el estado del proyecto, el alcance autorizado y el SHA inicial, y adquirir el bloqueo del checkout. Reutiliza el entorno WSL validado. Justifica cualquier reinstalación o repetición de trabajo.

## Autonomía operativa

El propietario pidió, al autorizar FASE 04, que el agente responsable ejecute por sí mismo comandos, entornos, copias y comprobaciones, sin trasladarle pasos manuales. Cuando haga falta elevación, autenticación o permiso para una operación sensible, el agente inicia el procedimiento posible y pide solo la aprobación. Esto se mantiene en fases futuras sin ampliar su alcance ni eludir controles. Siguen vetados sin autorización: compras o servicios, pesos externos, operaciones destructivas, preentrenamiento real, la fase siguiente y automatizaciones recurrentes.

Toda corrida larga debe poder ejecutarse y supervisarse localmente mediante reglas deterministas, sin agentes de IA, consultas periódicas de un agente ni llamadas a APIs de modelos. El diseño y la validación de este requisito corresponden a [G1.4a](ROADMAP.md#gen-01). Ante una discrepancia científica sin regla aprobada, se exige parada segura y revisión humana. Activar tareas persistentes o recurrentes, instalar servicios o cambiar políticas de ejecución requiere autorización específica del propietario.

## Cierre y sincronización de cada fase

1. Ejecuta las pruebas correspondientes y revisa los criterios de aceptación.
2. Actualiza documentación, PROJECT_STATUS, HANDOFF, historial de entregas, índice de experimentos y CHANGELOG.
3. Revisa Git, los objetos alcanzables, secretos, rutas personales, licencias y archivos grandes.
4. Crea un commit descriptivo. Para una fase bloqueada, publica solo los cambios coherentes y revisados y registra lo pendiente.
5. Confirma el destino público autorizado y publica únicamente la rama de colaboración con el refspec explícito del protocolo.
6. Verifica de nuevo la visibilidad y que el commit remoto coincida con el local.
7. Entrega un informe con enlaces a GitHub y espera autorización explícita para la fase siguiente.

Usa el [protocolo de sincronización](docs/communication/SYNC.md). Las referencias de archivo original son de uso local. Evita enviar todas las ramas o espejos al remoto.
