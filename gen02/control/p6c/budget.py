"""GPU budget the owner would have to authorize for the 500 M goal. Arithmetic only."""
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
counters = json.loads((ROOT / "admission.json").read_text())["counters"]
entries = json.loads((ROOT / "gpu-ledger.json").read_text())
used = sum(e.get("used", e.get("reserved")) for e in entries)
ISSUE_CAP, REFERENCE, SESSION, MARGIN = 36000, 10244.93, 14400, 420
updates, positions = counters["updates"], counters["padded_positions"]
out = {"updates": updates, "padded_positions": positions, "issue_cap_s": ISSUE_CAP, "issue_used_s": round(used, 3),
       "issue_remaining_s": round(ISSUE_CAP - used, 3), "scenarios": {}}
for name, rate in (("referencia", REFERENCE), ("conservador_8000", 8000), ("conservador_6000", 6000), ("limite_4000", 4000)):
    training = positions / rate
    evaluations = (updates // 2000) * 64 * 8 * 495 / rate
    checkpoints = (updates // 1000 + 2) * 10
    sessions = math.ceil((training + evaluations + checkpoints) / (SESSION - MARGIN))
    items = {"entrenamiento": training, "evaluaciones_periodicas": evaluations, "checkpoints": checkpoints,
             "arranque_y_cierre_de_sesiones": sessions * MARGIN, "benchmark_inicial_y_ensayo_de_reanudacion": 900,
             "evaluacion_final": 1200}
    subtotal = sum(items.values())
    total = subtotal * 1.15
    out["scenarios"][name] = {"inputs_per_s": rate, "sessions": sessions, **{k: round(v) for k, v in items.items()},
                              "contingencia_15": round(total - subtotal), "total_s": round(total),
                              "total_h": round(total / 3600, 2), "additional_over_remaining_s": round(total - (ISSUE_CAP - used)),
                              "new_cumulative_issue_cap_s": round(used + total)}
(ROOT / "budget.json").write_text(json.dumps(out, indent=1) + "\n")
print(json.dumps(out, indent=1))
