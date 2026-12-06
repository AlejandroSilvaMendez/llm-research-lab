"""Record the owner's decision (option B), bound to the regenerated plan and selection."""
import json
from datetime import datetime
from pathlib import Path

import gen02_data as g

ROOT = Path(__file__).resolve().parent
admission = json.loads((ROOT / "admission.json").read_text())
summary = json.loads((ROOT / "sellado-b/summary.json").read_text())
assert admission["exclusions"]["ds1_validation_test_y_grupos"]["sha256"] == summary["excluded_sha256"]
record = {
    "decision": "pasada-mecanica-ds1-completada",
    "recorded_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    "owner_statement": "Autorizo expresamente la opción B de P6.3, conforme al alcance descrito en el apartado 3 "
                       "del informe. [...] Si la selección resultante cumple todos los requisitos, completa la "
                       "integración, construye la caché definitiva y verifica su integridad.",
    "binding": "The owner authorized the cache conditionally; the executor bound these hashes after the "
               "regenerated selection passed admission. It authorizes no weight update, GPU use or publication.",
    "criteria_sha256": g.digest_file(ROOT / "criterios-b.json"),
    "access_receipt_sha256": g.digest_file(ROOT / "sellado-b/ACCESS.json"),
    "summary_sha256": g.digest_file(ROOT / "sellado-b/summary.json"),
    "plan_rows_sha256": admission["plan"]["plan_rows_sha256"],
    "selection_sha256": admission["selection"]["sha256"],
}
with open(g.APPROVAL, "x", encoding="utf-8") as out:
    json.dump(record, out, ensure_ascii=False, indent=1)
print(g.digest_file(g.APPROVAL))
