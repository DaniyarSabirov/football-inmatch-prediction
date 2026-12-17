"""Unified comparison of Experiment 10 with Experiments 8 and 9 (reads stored tables only).

Inputs: results/.../final/model_metrics.csv (recomputed on the stored predictions with the unchanged evaluator)
and the published model_comparison.csv of experiments 8 and 9 (context for the families not re-run in Exp 10).
Writes final/unified_comparison.csv (long) and final/unified_increments.csv (Delta_S, Delta_T, Delta_T|S, Delta_S|T).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.temporal_experiment10 import data as D  # noqa: E402

FIN = D.OUT_DIR / "final"
EXP9 = ROOT / "results/unified_spatial_benchmark_experiment9_2026-12-09/model_comparison.csv"
EXP8 = ROOT / "results/spatial_features_experiment8_2026-12-08/model_comparison.csv"
METRICS = ["strict_nll", "clipped_nll", "brier", "accuracy", "macro_f1", "shot_ap", "ece_top"]


def input_of(cfg: str) -> tuple[int, str] | None:
    m = {"": "", "+T": "+T", "+S-GEO": "+S", "+S+T": "+S+T"}
    for w in (1, 2, 5):
        for suf, lab in m.items():
            if cfg == f"H{w}{suf}":
                return w, f"H{w}{lab}"
    return None


def main() -> None:
    mm = pd.read_csv(FIN / "model_metrics.csv")
    mm = mm[mm.replicate == 0]
    rows = []
    for r in mm.itertuples():
        io = input_of(r.configuration)
        if io and r.family in ("MLR", "XGB", "MLP", "LSTM", "MARKOV"):
            rows.append({"family": r.family, "window": io[0], "input": io[1], "source": r.source,
                         **{k: getattr(r, k) for k in METRICS}})
    e9 = pd.read_csv(EXP9)
    e9 = e9[e9.arm == "primary"]
    for r in e9.itertuples():
        io = input_of(r.configuration)
        if io and r.variant in ("RF-mix", "HNB-hist-T", "HNB-gauss-T", "FusionHead", "NB", "FREQ"):
            rows.append({"family": r.variant, "window": io[0], "input": io[1], "source": "Exp 9 (published)",
                         **{k: getattr(r, k, float("nan")) for k in METRICS}})
    d = pd.DataFrame(rows).drop_duplicates(["family", "input"])
    d.to_csv(FIN / "unified_comparison.csv", index=False)

    inc = []
    for (fam, w), g in d.groupby(["family", "window"]):
        L = g.set_index("input")["strict_nll"]
        h, t, s, st = f"H{w}", f"H{w}+T", f"H{w}+S", f"H{w}+S+T"
        get = lambda a, b: (L[a] - L[b]) if a in L and b in L else float("nan")  # noqa: E731
        inc.append({"family": fam, "window": w, "L_H": L.get(h), "L_H+T": L.get(t), "L_H+S": L.get(s),
                    "L_H+S+T": L.get(st), "Delta_S": get(h, s), "Delta_T": get(h, t), "Delta_T|S": get(s, st),
                    "Delta_S|T": get(t, st), "Delta_S+T": get(h, st)})
    pd.DataFrame(inc).to_csv(FIN / "unified_increments.csv", index=False)
    print(pd.DataFrame(inc).round(4).to_string())


if __name__ == "__main__":
    main()
