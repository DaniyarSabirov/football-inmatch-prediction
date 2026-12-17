"""Evidence-based runtime estimates for the proposed Experiment 10 plans (read-only).

Source: results/unified_spatial_benchmark_experiment9_2026-12-09/tables/training_time.csv
(per fold-task wall-clock seconds, Experiment 8 rows tagged source=exp8, Experiment 9 rows source=exp9).
Per-configuration MEDIAN over the 5 outer folds is used as r(m, c). MLR/XGB baselines come from
Experiment 8 (Experiment 9 reused them); MLP/LSTM from Experiment 9.
The +T configurations do not exist; their cost is ASSUMED equal to the matching base configuration times
a factor (1.0 best, 1.2 expected, 1.5 conservative). Writes ../audit_outputs/runtime_estimates.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parents[1] / "audit_outputs"
t = pd.read_csv(ROOT / "results/unified_spatial_benchmark_experiment9_2026-12-09/tables/training_time.csv")
SRC = {"MLR": "exp8", "XGB": "exp8", "MLP": "exp9", "LSTM": "exp9"}
med = {(v, c): float(g.seconds.median()) for (v, s, c), g in t.groupby(["variant", "source", "configuration"])
       if SRC.get(v) == s}
mean_all = t.groupby(["variant", "source"]).seconds.agg(["mean", "median"]).round(2)


def r(v: str, base: str) -> float:
    return med[(v, base)]


FOLDS = 5
# plan -> list of (variant, base configuration whose cost is used, n_tasks_per_fold_multiplier label)
core = [(v, b) for v in ("MLR", "XGB", "MLP", "LSTM") for b in ("H1", "H2", "H5", "H1+S-GEO", "H2+S-GEO", "H5+S-GEO")]
plans = {
    "pilot": [("XGB", "H5"), ("XGB", "H5+S-GEO"), ("MLR", "H5"), ("XGB", "H5+S-GEO")],  # last = reproduction, fold 0 only
    "main_core": core,
    "main_xgb_group_ablation": [("XGB", "H5+S-GEO")] * 2,          # T-CLOCK only, T-GAP only
    "main_designC_probe": [("XGB", "H1"), ("XGB", "H2")],            # H1+T^(5), H2+T^(5)
    "main_neural_seeds": [("MLP", "H5"), ("MLP", "H5+S-GEO"), ("LSTM", "H5"), ("LSTM", "H5+S-GEO")] * 2,
}
folds_for = {("pilot", 3): 1}   # the reproduction task runs on fold 0 only
res = {"mean_median_by_variant_source": {f"{a}|{b}": v for (a, b), v in mean_all.to_dict("index").items()},
       "chatgpt_formula_check": {"value_s": 6 * 5 * (540.29 + 366.68 + 145.46),
                                 "hours": 6 * 5 * (540.29 + 366.68 + 145.46) / 3600},
       "base_medians_s": {f"{v}|{c}": round(med[(v, c)], 1) for v, c in core}, "plans": {}}
for name, items in plans.items():
    secs = 0.0
    for i, (v, b) in enumerate(items):
        secs += r(v, b) * folds_for.get((name, i), FOLDS)
    res["plans"][name] = {"fold_tasks": sum(folds_for.get((name, i), FOLDS) for i in range(len(items))),
                          "sequential_hours_at_base_median": round(secs / 3600, 2)}
main = sum(res["plans"][k]["sequential_hours_at_base_median"] for k in res["plans"] if k.startswith("main"))
res["main_total_sequential_hours_at_base_median"] = round(main, 2)
for label, f in (("best", 1.0), ("expected", 1.2), ("conservative", 1.5)):
    res.setdefault("scenarios_sequential_hours", {})[label] = {
        "pilot": round(res["plans"]["pilot"]["sequential_hours_at_base_median"] * f, 1),
        "main": round(main * f, 1)}
(OUT / "runtime_estimates.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
