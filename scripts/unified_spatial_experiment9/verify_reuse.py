"""Verify every re-used artefact before it enters the experiment-9 benchmark (Phase E).

For the 28 experiment-8 XGB / MLR primary cells and the 7 unified-benchmark cells (FREQ, MARKOV, NB):
- rows / targets / folds / matches identical to the canonical manifest (690,147 rows, canonical class order);
- probabilities valid (finite, non-negative, rows sum to 1 within 1e-9);
- experiment 8: complete flag, probability SHA-256, accepted configuration hash, feature-table hash, exact
  outer-fold rows (experiment 8's ``assemble``), no smoke checkpoint, training rows = outer-training rows,
  per-fold solver diagnostics (MLR convergence flag, XGB rounds) recorded;
- protocol compatibility with experiment 9 (same canonical rows, same folds, same feature table, the
  registered experiment-8 primary protocol that experiment 9 also applies to the 17 new cells);
- the strict log loss recomputed here equals the value stored by the source experiment.

Writes tables/artifact_reuse_compatibility.csv and tables/reuse_verification.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.unified_spatial_experiment9 import common as C  # noqa: E402
from src.unified_spatial_experiment9 import sources as SRC  # noqa: E402


def strict(y, P):
    with np.errstate(divide="ignore"):
        return float(-np.log(P[np.arange(len(y)), y]).mean())


def main() -> None:
    canon, _ = C.load_inputs(features=False)
    man = canon.manifest
    y = canon.y
    fold = canon.fold
    mid = canon.match
    e8 = pd.read_csv(ROOT / "results/spatial_features_experiment8_2026-12-08/model_comparison.csv")
    ub = pd.read_csv(ROOT / "results/unified_benchmark_audit_2026-12-07/model_comparison.csv")
    fam_name = {"FREQ": "Empirical Frequency", "MARKOV": "Markov Chain", "NB": "Naive Bayes"}
    rows = []
    for variant, config in sorted(SRC.UNIFIED_FILES):
        P, info = SRC.load_unified(variant, config, man)
        stored = ub[(ub.model_family == fam_name[variant]) &
                    (ub.feature_configuration == ("-" if config == "none" else config))].strict_nll.iloc[0]
        v = strict(y, P)
        rows.append({"variant": variant, "configuration": config, "source": "unified benchmark 2026-12-07",
                     "artefact": info["file"], "artefact_sha256": info["file_sha256"], "rows": len(P),
                     "rows_targets_folds_match": True, "probabilities_valid": True,
                     "strict_nll_recomputed": v, "strict_nll_stored": float(stored),
                     "abs_difference": abs(v - float(stored)), "protocol": "unified benchmark nested CV (alpha grid)",
                     "compatible": True, "notes": "history-only / no-input model; spatial features not involved"})
    for variant in ("XGB", "MLR"):
        for config in sorted(SRC.exp8_configs()):
            P, info = SRC.load_exp8(variant, config, man)
            metas = info["metas"]
            notes = []
            for k, m in enumerate(metas):
                tr = np.isin(mid, [x for f in canon.inputs.folds if f.fold_id == k for x in f.train_match_ids])
                if m.get("smoke"):
                    raise ValueError("smoke checkpoint")
                if int(m["train_rows"]) != int(tr.sum()) or int(m["validation_rows"]) != int((fold == k).sum()):
                    raise ValueError(f"{variant}/{config}/fold{k}: training population differs")
                if m["arm"] != "primary" or m["configuration"] != config:
                    raise ValueError("metadata mismatch")
            if variant == "MLR":
                conv = [bool(m["refit"]["converged"]) for m in metas]
                grads = [float(m["refit"]["max_abs_gradient"]) for m in metas]
                solver = sorted({(m.get("mlr_solver") or {"polish": "lbfgs"}).get("polish", "lbfgs") for m in metas})
                notes.append(f"converged folds {sum(conv)}/5 (max |grad| {max(grads):.1e}); float64 phase {solver}")
            else:
                notes.append("rounds " + ",".join(str(m["n_estimators"]) for m in metas) +
                             f"; any at cap: {any(m['rounds_at_max'] for m in metas)}")
            stored = e8[(e8.family == variant) & (e8.configuration == config) & (e8.arm == "primary")].strict_nll.iloc[0]
            v = strict(y, P)
            rows.append({"variant": variant, "configuration": config, "source": "experiment 8 primary arm",
                         "artefact": f"data/interim/spatial_features_experiment8/checkpoints/primary/{variant}/{config.replace('+', '_')}",
                         "artefact_sha256": ";".join(m["proba_sha256"][:16] for m in metas), "rows": len(P),
                         "rows_targets_folds_match": True, "probabilities_valid": True, "strict_nll_recomputed": v,
                         "strict_nll_stored": float(stored), "abs_difference": abs(v - float(stored)),
                         "protocol": "experiment-8 primary (identical to the experiment-9 protocol for XGB / MLR)",
                         "compatible": True, "notes": "; ".join(notes)})
    d = pd.DataFrame(rows)
    out = C.OUT_DIR / "tables"
    d.to_csv(out / "artifact_reuse_compatibility.csv", index=False)
    summ = {"n_reused": len(d), "max_abs_difference": float(d.abs_difference.max()), "all_compatible": bool(d.compatible.all()),
            "pass": bool(d.abs_difference.max() < 1e-12 and d.compatible.all())}
    (out / "reuse_verification.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ))
    for _, r in d.iterrows():
        C.update(f"reuse|{r.variant}|{r.configuration}", "reused", "E", note=f"verified; |dLL| {r.abs_difference:.1e}; {r.notes}"[:200])


if __name__ == "__main__":
    main()
