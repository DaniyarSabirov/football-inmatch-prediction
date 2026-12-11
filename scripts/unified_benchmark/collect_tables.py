"""Collect hyperparameters.csv and experiment_matrix.csv from the selection records.

hyperparameters.csv: one row per (configuration, outer fold): selected setting, pooled inner
log loss, whether the choice lies on the edge of the searched grid, source file.
experiment_matrix.csv: one row per family x feature cell: status, provenance, protocol, outputs.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.unified_benchmark.data import ART_DIR, OUT_DIR  # noqa: E402

R = ROOT / "results"
HIST = {
    ("XGB", "H1"): (R / "xgboost_experiment5_actions15_360current_v1_2026-11-20/hyperparameter_choices.csv", "XGB-F0"),
    ("XGB", "H5"): (R / "xgboost_experiment5_actions15_360current_v1_2026-11-20/hyperparameter_choices.csv", "XGB-H5"),
    ("XGB", "H2"): (R / "xgboost_experiment5b_h2_actions15_360current_v1_2026-11-21/hyperparameter_choices.csv", "XGB-H2"),
    ("MLP", "H5"): (R / "mlp_h5_experiment6b_actions15_360current_v1_2026-11-23/hyperparameter_choices.csv", None),
    ("LSTM", "H5"): (R / "lstm_h5_experiment6c_actions15_360current_v1_2026-11-25/hyperparameter_choices.csv", None),
    ("RF", "H5"): (R / "random_forest_h5_experiment7_actions15_360current_v1_2026-11-26/hyperparameter_choices.csv", None),
}
PROTOCOL = {"FREQ": "closed form, alpha = 1", "MARKOV": "alpha grid {0.01..10} (7), min context count 20",
            "NB": "alpha grid {0.01..10} (7)", "MLR": "C grid {1e-4..1e4} (9), newton-cholesky",
            "XGB": "20 random candidates, inner early stopping (patience 50, <= 2000 rounds)",
            "MLP": "8 candidates (6B), AdamW, 10 % stopping subset, 3 refit seeds",
            "LSTM": "8 candidates (6C), AdamW, 10 % stopping subset, 3 refit seeds",
            "RF": "8 candidates (7), 200 trees, 3 refit seeds"}


def main() -> None:
    rows = []
    sel = OUT_DIR / "tables/selection"
    for code, feat in (("FREQ", "H1"), ("MARKOV", "H1"), ("MARKOV", "H2"), ("MARKOV", "H5"), ("MARKOVHIST", "H2"),
                       ("NB", "H1"), ("NB", "H2"), ("NB", "H5"), ("MLR", "H1"), ("MLR", "H2"), ("MLR", "H5")):
        f = sel / f"{code}_{feat}.csv"
        if not f.exists():
            continue
        d = pd.read_csv(f)
        name = {"FREQ": "FREQ|-", "MARKOVHIST": "MARKOV|H2 historical rule"}.get(code, f"{code}|{feat}")
        par = {"FREQ": "alpha", "MARKOV": "alpha", "MARKOVHIST": "alpha", "NB": "alpha", "MLR": "C"}[code]
        for _, r in d.iterrows():
            inner = r.get(f"inner_ll_{r['chosen']}", float("nan")) if code != "FREQ" else float("nan")
            rows.append({"config_id": name, "fold_id": int(r.fold_id), "selected": f"{par}={r['chosen'] if code != 'FREQ' else 1.0}",
                         "pooled_inner_log_loss": inner, "at_grid_edge": bool(r["at_grid_edge"]),
                         "refit_seconds": r.get("refit_seconds"), "source": str(f.relative_to(ROOT))})
    for (fam, feat), (f, fs) in HIST.items():
        d = pd.read_csv(f)
        if fs:
            d = d[d.feature_set == fs]
        for _, r in d.iterrows():
            if fam == "XGB":
                s = (f"cand {r.candidate}: depth={r.max_depth}, eta={r.learning_rate}, mcw={r.min_child_weight}, "
                     f"lambda={r.reg_lambda}, colsample={r.colsample_bytree}, rounds={r.n_estimators}")
                edge = bool(r.rounds_at_max)
            else:
                fmt = lambda v: "None" if pd.isna(v) else (str(int(v)) if isinstance(v, float) and float(v).is_integer() else str(v))  # noqa: E731
                s = f"cand {r.candidate}: " + ", ".join(f"{c}={fmt(r[c])}" for c in r.index if c in
                                                       ("hidden", "layers", "dropout", "weight_decay", "lr", "max_depth", "min_samples_leaf", "max_features"))
                edge = False
            rows.append({"config_id": f"{fam}|{feat}", "fold_id": int(r.fold_id), "selected": s, "pooled_inner_log_loss": r.inner_log_loss,
                         "at_grid_edge": edge, "refit_seconds": None, "source": str(f.relative_to(ROOT))})
    for fam in ("MLP", "LSTM", "RF"):
        for feat in ("H1", "H2"):
            for k in range(5):
                f = ART_DIR / f"training/{fam}_{feat}/fold{k}.json"
                if not f.exists():
                    continue
                r = json.loads(f.read_text())
                c = r["selected"]
                rows.append({"config_id": f"{fam}|{feat}", "fold_id": k,
                             "selected": f"cand {c['name']}: " + ", ".join(f"{a}={b}" for a, b in c.items() if a != "name"),
                             "pooled_inner_log_loss": r["inner_log_loss"], "at_grid_edge": False,
                             "refit_seconds": r.get("refit_predict_seconds"), "source": str(f.relative_to(ROOT))})
    for feat in ("H1", "H2", "H5"):
        for k in range(5):
            f = ART_DIR / f"rf_remedies/{feat}_fold{k}.json"
            if not f.exists():
                continue
            r = json.loads(f.read_text())
            grids = {}
            for s in r["inner_scores"]:
                grids.setdefault(s["variant"], []).append(s["value"])
            for v, val in r["chosen"].items():
                g = sorted(grids[v])
                rows.append({"config_id": f"RF|{feat} {v}", "fold_id": k, "selected": f"{'lambda' if v.startswith('mix') else 'a'}={val}",
                             "pooled_inner_log_loss": next(s["pooled_inner_strict_nll"] for s in r["inner_scores"]
                                                           if s["variant"] == v and s["value"] == val),
                             "at_grid_edge": len(g) > 1 and val in (g[0], g[-1]), "refit_seconds": None,
                             "source": str(f.relative_to(ROOT))})
    H = pd.DataFrame(rows)
    H.to_csv(OUT_DIR / "hyperparameters.csv", index=False)

    mc = pd.read_csv(OUT_DIR / "model_comparison.csv") if (OUT_DIR / "model_comparison.csv").exists() else None
    done = set(zip(mc.model_family, mc.feature_configuration)) if mc is not None else set()
    fam_name = {"FREQ": "Empirical Frequency", "MARKOV": "Markov Chain", "MLR": "Multinomial Logistic Regression", "XGB": "XGBoost",
                "MLP": "Multilayer Perceptron", "LSTM": "Long Short-Term Memory", "RF": "Random Forest", "NB": "Naive Bayes"}
    hist = {("XGB", "H1"): "experiment 5 (XGB-F0)", ("XGB", "H2"): "experiment 5B", ("XGB", "H5"): "experiment 5",
            ("MLP", "H5"): "experiment 6B", ("LSTM", "H5"): "experiment 6C", ("RF", "H5"): "experiment 7"}
    refit = {("FREQ", "-"): "canonical baselines (frequency)", ("MARKOV", "H1"): "canonical baselines (markov1)",
             ("MARKOV", "H2"): "canonical baselines (markov2)", ("MLR", "H1"): "canonical baselines (logistic_F0)",
             ("MLR", "H5"): "experiment 6A (MLR-H5)"}
    em = []
    for fam in ("FREQ", "MARKOV", "MLR", "XGB", "MLP", "LSTM", "RF", "NB"):
        for feat in (("-",) if fam == "FREQ" else ("H1", "H2", "H5")):
            key = (fam, feat)
            if key in hist:
                src, status = f"historical OOF predictions re-used ({hist[key]}), verified by bit-identical re-prediction", "re-used"
            elif key in refit:
                src, status = f"re-run in unified benchmark; historical {refit[key]} kept as reference", "re-run"
            else:
                src, status = "new combination, trained in unified benchmark", "new"
            em.append({"model_family": fam_name[fam], "family_code": fam, "feature_configuration": feat, "config_id": f"{fam}|{feat}",
                       "status": status, "source": src, "protocol": PROTOCOL[fam],
                       "evaluated": (fam_name[fam], feat) in done, "rows": 690147, "folds": "experiment 2, 5 match-grouped",
                       "selection": "nested leave-one-inner-fold-out, pooled strict inner log loss"})
    pd.DataFrame(em).to_csv(OUT_DIR / "experiment_matrix.csv", index=False)
    print(H.groupby("config_id").size().to_string())
    print(pd.DataFrame(em)[["config_id", "status", "evaluated"]].to_string(index=False))


if __name__ == "__main__":
    main()
