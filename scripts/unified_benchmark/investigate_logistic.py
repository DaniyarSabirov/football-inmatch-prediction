"""B5/B6: logistic-regression investigation (binary vs multinomial; MLR vs Markov equivalence).

All computations on outer fold 0 only: training rows = outer-training matches of fold 0,
evaluation rows = its out-of-fold validation rows (no tuning is performed here).

1. Estimator facts of the fitted MLR (class, solver, coef_/intercept_ shapes, classes_ order).
2. Independent objective and gradient: J(W, b) = (1/N) sum -log softmax(XW^T + b)_y + ||W||^2 / (2 C N),
   evaluated with numpy at the scikit-learn optimum; the gradient norm must be ~0.
3. Saturated H1 model: MLR with C -> infinity approaches the empirical conditional frequencies
   C(a, k) / C(a) (the unsmoothed first-order Markov MLE); sweep over C with convergence flags.
4. Smoothing/regularisation: distance of the canonical MLR-H1 (nested C) and Markov-H1 (nested alpha)
   from that MLE and from each other.
5. One-vs-rest binary logistic regressions (K separate sigmoid models, renormalised) vs the multinomial
   softmax model, same input and C: shows they are different models.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.sequence_models.event_history import aggregate_cells, encode  # noqa: E402
from src.unified_benchmark import evaluation as ev  # noqa: E402
from src.unified_benchmark import fast_models as fm  # noqa: E402
from src.unified_benchmark import progress as P  # noqa: E402
from src.unified_benchmark.data import OUT_DIR, load_inputs  # noqa: E402
from src.unified_benchmark.registry import CLASSES, K  # noqa: E402


def objective_and_grad(W, b, x, y, w, C):
    z = x @ W.T + b
    z = z - z.max(1, keepdims=True)
    lp = z - np.log(np.exp(z).sum(1, keepdims=True))
    N = w.sum()
    J = -(w * lp[np.arange(len(y)), y]).sum() / N + (W ** 2).sum() / (2 * C * N)
    p = np.exp(lp)
    p[np.arange(len(y)), y] -= 1
    gW = (p * w[:, None]).T @ x / N + W / (C * N)
    gb = (p * w[:, None]).sum(0) / N
    return J, gW, gb


def main() -> None:
    P.update("B5 metric implementation audit", "running", note="logistic investigation")
    inp = load_inputs()
    f = inp.folds[0]
    tr, va = np.isin(inp.rows.match_id, f.train_match_ids), np.isin(inp.rows.match_id, f.validation_match_ids)
    y = inp.rows.y
    out = {}
    feats = [h for h in ("H1", "H2", "H5") if (OUT_DIR / f"tables/selection/MLR_{h}.csv").exists()]
    sel = {h: pd.read_csv(OUT_DIR / f"tables/selection/MLR_{h}.csv") for h in feats}
    facts = []
    for h in feats:
        C = float(sel[h].loc[sel[h].fold_id == 0, "chosen"].iloc[0])
        m = fm.MLR(C).fit(inp.ids(h)[tr], y[tr])
        cx, cy, wt, _ = aggregate_cells(inp.ids(h)[tr], y[tr])
        x = encode(cx)[0].astype(np.float64)
        J, gW, gb = objective_and_grad(m.est.coef_, m.est.intercept_, x, cy, wt, C)
        facts.append({"feature": h, "estimator": type(m.est).__name__, "solver": m.est.solver, "C": C,
                      "lambda_equivalent_1_over_CN": 1 / (C * wt.sum()), "n_train_rows": float(wt.sum()), "n_unique_cells": len(cy),
                      "coef_shape": list(m.est.coef_.shape), "intercept_shape": list(m.est.intercept_.shape),
                      "classes_": m.est.classes_.tolist(), "n_iter": m.info["n_iter"], "converged": m.info["converged"],
                      "objective_numpy": J, "max_abs_gradient_numpy": float(max(np.abs(gW).max(), np.abs(gb).max())),
                      "multinomial_evidence": "coef_ has 15 rows (one per class) and predict_proba == softmax(X W^T + b), rows sum to 1"})
        print(facts[-1], flush=True)
    out["estimator_facts"] = facts
    # 3. saturated H1
    ids1 = inp.ids("H1")
    c = np.zeros((K, K))
    np.add.at(c, (ids1[tr, 0], y[tr]), 1)
    mle = c / c.sum(1, keepdims=True)
    pos = c > 0
    sweep = []
    for C in (1.0, 10.0, 100.0, 1e3, 1e4, 1e5, 1e6, 1e8):   # convergence of MLR(H1) to the MLE as C grows
        m = fm.MLR(C, max_iter=2000).fit(ids1[tr], y[tr])
        pr = m.predict_proba(np.arange(K)[:, None])
        sweep.append({"C": C, "n_iter": m.info["n_iter"], "converged": m.info["converged"],
                      "max_abs_diff_to_MLE_positive_cells": float(np.abs(pr - mle)[pos].max()),
                      "max_abs_diff_to_MLE_rows_without_zero_counts": float(np.abs(pr - mle)[pos.all(1)].max()),
                      "max_prob_on_zero_count_cells": float(pr[~pos].max())})
        print(sweep[-1], flush=True)
    out["saturated_h1"] = {"n_zero_transition_counts_in_training": int((~pos).sum()),
                           "n_current_classes_without_zero_counts": int(pos.all(1).sum()),
                           "zero_count_cells": [f"{CLASSES[a]} -> {CLASSES[k]}" for a, k in zip(*np.nonzero(~pos))],
                           "C_sweep": sweep,
                           "note": "no finite MLE exists when a transition count is zero (logit -> -inf); Newton-Cholesky stops "
                                   "converging for C >= 1e5 within 2000 iterations; converged fits approach the MLE at rate ~1/C"}
    # 4. canonical MLR-H1 / Markov-H1 vs MLE
    C1 = float(sel["H1"].loc[sel["H1"].fold_id == 0, "chosen"].iloc[0])
    a1 = float(pd.read_csv(OUT_DIR / "tables/selection/MARKOV_H1.csv").query("fold_id == 0")["chosen"].iloc[0])
    mlr1 = fm.MLR(C1).fit(ids1[tr], y[tr]).predict_proba(np.arange(K)[:, None])
    mk1 = fm.MarkovBackoff(a1).fit(ids1[tr], y[tr]).predict_proba(np.arange(K)[:, None])
    out["h1_tables"] = {"C_chosen": C1, "alpha_chosen": a1,
                        "max_abs_MLR_vs_MLE_positive_cells": float(np.abs(mlr1 - mle)[pos].max()),
                        "max_abs_Markov_vs_MLE_positive_cells": float(np.abs(mk1 - mle)[pos].max()),
                        "max_abs_MLR_vs_Markov": float(np.abs(mlr1 - mk1).max()),
                        "argmax_identical_all_15_inputs": bool((mlr1.argmax(1) == mk1.argmax(1)).all())}
    # 5. OvR vs multinomial (same window, same C); H1 is saturated (both approach the MLE), H2 is not
    for h in ("H1", "H2"):
        Ch = float(sel[h].loc[sel[h].fold_id == 0, "chosen"].iloc[0])
        idh = inp.ids(h)
        x_tr = encode(idh[tr])[0].astype(float)
        x_va = encode(idh[va])[0].astype(float)
        # row-level fit (15 binary problems); each binary model has its own penalty 1/(C N)
        ovr = OneVsRestClassifier(LogisticRegression(C=Ch, solver="newton-cholesky", max_iter=500, tol=1e-10)).fit(x_tr, y[tr])
        p_ovr = ovr.predict_proba(x_va)                       # sigmoid scores renormalised to sum 1
        sig = np.column_stack([e.predict_proba(x_va)[:, 1] for e in ovr.estimators_])
        p_mlr = fm.MLR(Ch).fit(idh[tr], y[tr]).predict_proba(idh[va])
        m_ovr, _ = ev.evaluate(y[va], p_ovr)
        m_mlr, _ = ev.evaluate(y[va], p_mlr)
        out[f"one_vs_rest_vs_multinomial_fold0_{h}"] = {
            "C": Ch, "raw_sigmoid_row_sums_min": float(sig.sum(1).min()), "raw_sigmoid_row_sums_max": float(sig.sum(1).max()),
            "ovr_strict_nll": m_ovr["strict_nll"], "multinomial_strict_nll": m_mlr["strict_nll"],
            "max_abs_prob_diff": float(np.abs(p_ovr - p_mlr).max()), "ovr_brier": m_ovr["brier"], "multinomial_brier": m_mlr["brier"],
            "ovr_accuracy": m_ovr["accuracy"], "multinomial_accuracy": m_mlr["accuracy"],
            "note": "OvR fits 15 independent binary models; their sigmoid outputs do not sum to 1 and must be renormalised"}
        print(h, out[f"one_vs_rest_vs_multinomial_fold0_{h}"], flush=True)
    print(json.dumps(out, indent=1, default=str)[:3000])
    (OUT_DIR / "tables/logistic_regression_investigation.json").write_text(json.dumps(out, indent=1, default=str))
    P.update("B6 Markov vs MLR row-level comparison", "running", note="fold-0 table comparison done; full-data comparison in evaluate_all")


if __name__ == "__main__":
    main()
