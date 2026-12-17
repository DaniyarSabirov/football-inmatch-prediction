"""Read-only check: duplicate-linked records with equal log loss but different ECE_top (audit 2026-12-17).

Recomputes top-label ECE from the STORED unified-benchmark out-of-fold predictions under the three binning
conventions used by the evaluators in this repository and compares them with the stored values. No model is
fitted; no final-test data is read.
    10 bins, [a,b)  : src/sequence_models/evaluation_v2.py (canonical baselines, Exp 4-7)
    15 bins, [a,b)  : scripts/unified_benchmark/calibration_summary.py (floor(15 conf))
    15 bins, (a,b]  : scripts/spatial_experiment8/evaluate.py (np.digitize right=True; Exp 8-10)
Writes tables/ece_convention_check.csv.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parents[1]
PRED = ROOT / "data/interim/unified_benchmark_audit/predictions"


def ece(conf, hit, bins, mode):
    if mode == "floor":
        b = np.minimum((conf * bins).astype(int), bins - 1)
    else:
        e = np.linspace(0, 1, bins + 1)
        b = np.clip(np.digitize(conf, e[1:-1], right=(mode == "right")), 0, bins - 1)
    return float(np.abs(np.bincount(b, conf, bins) - np.bincount(b, hit, bins)).sum() / len(conf))


master = pd.read_csv(OUT / "master_results_all_models_all_variants.csv")
rows = []
for f, variant, cfg in [("MLR_H5", "MLR", "H5"), ("MARKOV_H1", "MARKOV", "H1"), ("MARKOV_H2", "MARKOV", "H2"),
                        ("MARKOV_H5", "MARKOV", "H5")]:
    d = pd.read_parquet(PRED / f"{f}.parquet")
    P = d[[f"p{k}" for k in range(15)]].to_numpy()
    y = d["y"].to_numpy()
    conf, hit = P.max(1), (P.argmax(1) == y).astype(float)
    rec = {"predictions": f"{f}.parquet", "n_rows": len(y),
           "strict_nll": float(-np.log(P[np.arange(len(y)), y]).mean()),
           "ece_10bins_left_closed": ece(conf, hit, 10, "left"),
           "ece_15bins_floor": ece(conf, hit, 15, "floor"),
           "ece_15bins_right_closed": ece(conf, hit, 15, "right")}
    st = master[(master.variant == variant) & (master.configuration == cfg) & (master.comparability_group.str.startswith("A"))
                & master.ece_top.notna() & (master.replicate == 0)]
    st = st[(st.strict_nll - rec["strict_nll"]).abs() < 1e-9]
    rec["stored_values"] = "; ".join(f"{r.record_id} {r.source_experiment}: {r.ece_top:.6f}" for r in st.itertuples())
    rows.append(rec)
out = pd.DataFrame(rows)
out.to_csv(OUT / "tables" / "ece_convention_check.csv", index=False)
print(out.to_string())
