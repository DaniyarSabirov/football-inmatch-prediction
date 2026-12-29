"""Experiment 11, Main Task A: actual model behaviour from the saved out-of-fold predictions.

Inputs: every verified OOF cell (src/experiment11/predictions.py) and the canonical evaluation manifest.
No model is trained; nothing outside results/experiment11_.../behaviour/ is written.

Outputs (results/experiment11_audit_behaviour_imbalance_2026-12-28/behaviour/):
  all_cells_metrics.csv            one row per OOF cell: proper scores, decision metrics, calibration, confidence
  all_cells_per_class.csv          cell x class: support, argmax count, mean probability, P/R/F1, AP, NLL,
                                   Brier output component, Brier | true class, classwise ECE, mean p_true, top-2
  focus_confusion.csv              focus cells: absolute confusion matrix (long), with row / column shares
  focus_transition_*.csv           empirical vs model-implied P(next | current), argmax transitions, per-current
                                   performance, transition-pair groups
  baselines.csv                    majority / persistence (deterministic and probabilistic) / Markov-1 decisions
  empirical_transitions.csv        pooled transition counts and probabilities (current x next)
  bayes_decision_under_empirical_transitions.csv
  summary.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.experiment11 import metrics as MX  # noqa: E402
from src.experiment11 import predictions as PR  # noqa: E402

OUT = ROOT / "results/experiment11_audit_behaviour_imbalance_2026-12-28/behaviour"
K, C = PR.K, PR.CLASSES

# focus cells (source, family, config) -> display label; the canonical source per cell follows the published
# benchmark (unified: FREQ/MARKOV/NB/MLR-H; exp8: XGB/MLR with S-GEO; exp9: other families; exp10: +T)
FOCUS = {
    ("unified", "FREQ", "none"): "FREQ",
    ("unified", "MARKOV", "H1"): "MARKOV|H1", ("unified", "MARKOV", "H2"): "MARKOV|H2",
    ("unified", "MARKOV", "H5"): "MARKOV|H5",
    ("unified", "NB", "H5"): "NB|H5", ("exp9", "HMM", "H5"): "HMM|H5",
    ("exp9", "SMARKOV", "H5+S-DISC-ZP"): "SMARKOV|H5+S-DISC-ZP", ("exp10", "T-MARKOV", "H5+T"): "T-MARKOV|H5+T",
    ("exp9", "HNB-hist-T", "H5+S-GEO"): "HNB-hist-T|H5+S-GEO",
    ("unified", "MLR", "H1"): "MLR|H1", ("unified", "MLR", "H5"): "MLR|H5", ("exp8", "MLR", "H5+S-GEO"): "MLR|H5+S",
    ("exp10", "MLR", "H5+T"): "MLR|H5+T", ("exp10", "MLR", "H5+S+T"): "MLR|H5+S+T",
    ("exp8", "XGB", "H1"): "XGB|H1", ("exp8", "XGB", "H2"): "XGB|H2", ("exp8", "XGB", "H5"): "XGB|H5",
    ("exp8", "XGB", "H1+S-GEO"): "XGB|H1+S", ("exp8", "XGB", "H5+S-GEO"): "XGB|H5+S", ("exp8", "XGB", "S-GEO"): "XGB|S",
    ("exp10", "XGB", "H1+T"): "XGB|H1+T", ("exp10", "XGB", "H5+T"): "XGB|H5+T",
    ("exp10", "XGB", "H1+S+T"): "XGB|H1+S+T", ("exp10", "XGB", "H5+S+T"): "XGB|H5+S+T",
    ("exp9", "MLP", "H1"): "MLP|H1", ("exp9", "MLP", "H5"): "MLP|H5", ("exp9", "MLP", "H5+S-GEO"): "MLP|H5+S",
    ("exp10", "MLP", "H5+S+T"): "MLP|H5+S+T",
    ("exp9", "LSTM", "H5"): "LSTM|H5", ("exp9", "LSTM", "H5+S-GEO"): "LSTM|H5+S", ("exp10", "LSTM", "H5+S+T"): "LSTM|H5+S+T",
    ("exp9", "RF-mix", "H5"): "RF-mix|H5", ("exp9", "RF-mix", "H5+S-GEO"): "RF-mix|H5+S", ("exp9", "RF-orig", "H5"): "RF-orig|H5",
}


def cell_metrics(P: np.ndarray, y: np.ndarray, label: str, cur: np.ndarray) -> tuple[dict, pd.DataFrame, np.ndarray]:
    ll = MX.log_loss(P, y)
    br = MX.brier(P, y)
    yhat = P.argmax(1)
    cm = MX.confusion(y, yhat, K)
    d = MX.prf(cm)
    ap = np.array([MX.average_precision(P[:, c], y == c) for c in range(K)])
    cece = MX.classwise_ece(P, y)
    nll_c = MX.per_class_nll(P, y)
    prof, arr = MX.confidence_profile(P, y)
    pt = MX.true_prob(P, y)
    n = len(y)
    row = {"cell": label, **ll, "brier": br["brier"], "accuracy": d["accuracy"], "macro_f1": d["macro_f1"],
           "weighted_f1": d["weighted_f1"], "balanced_accuracy": d["balanced_accuracy"],
           "macro_ap": float(np.nanmean(ap)), "ece_top15_right": MX.ece_top_label(P, y),
           "mean_classwise_ece": float(cece.mean()), "n_classes_never_predicted": int((d["predicted"] == 0).sum()),
           "n_classes_predicted_lt_100": int((d["predicted"] < 100).sum()),
           "argmax_share_pass_carry": float(np.isin(yhat, [0, 1]).mean()),
           "actual_share_pass_carry": float(np.isin(y, [0, 1]).mean()),
           "argmax_equals_current_share": float((yhat == cur).mean()), **prof}
    pc = pd.DataFrame({
        "cell": label, "class_id": np.arange(K), "class": C, "support": d["support"].astype(int),
        "actual_freq": d["support"] / n, "argmax_count": d["predicted"].astype(int), "argmax_freq": d["predicted"] / n,
        "mean_prob": P.mean(0), "argmax_minus_actual": (d["predicted"] - d["support"]) / n,
        "argmax_over_actual": d["predicted"] / d["support"], "meanprob_over_actual": P.mean(0) / (d["support"] / n),
        "precision": d["precision"], "recall": d["recall"], "f1": d["f1"], "ap": ap, "nll_given_true": nll_c,
        "brier_output_component": br["brier_output_component"], "brier_given_true": br["brier_given_true"],
        "classwise_ece": cece,
        "mean_p_true_given_true": [pt[y == c].mean() for c in range(K)],
        "share_true_rank_le2_given_true": [(arr["rank"][y == c] <= 2).mean() for c in range(K)],
        "share_true_rank_le3_given_true": [(arr["rank"][y == c] <= 3).mean() for c in range(K)],
        "mean_rank_given_true": [arr["rank"][y == c].mean() for c in range(K)],
        "share_errors_true_rank2_given_true": [((arr["rank"] == 2) & (y == c)).sum() / max(1, ((arr["rank"] > 1) & (y == c)).sum()) for c in range(K)],
    })
    return row, pc, cm


def transition_tables(P: np.ndarray, y: np.ndarray, cur: np.ndarray, label: str, emp: np.ndarray) -> list[pd.DataFrame]:
    yhat = P.argmax(1)
    out_prob, out_perf = [], []
    for i in range(K):
        m = cur == i
        if not m.any():
            continue
        mp = P[m].mean(0)
        am = np.bincount(yhat[m], minlength=K) / m.sum()
        for j in range(K):
            out_prob.append({"cell": label, "current_id": i, "current": C[i], "next_id": j, "next": C[j],
                             "empirical": emp[i, j], "mean_predicted": mp[j], "argmax_share": am[j],
                             "diff_mean_pred_minus_emp": mp[j] - emp[i, j]})
        pt = P[m, y[m]]
        with np.errstate(divide="ignore"):
            nll = -np.log(pt)
        out_perf.append({"cell": label, "current_id": i, "current": C[i], "n_rows": int(m.sum()),
                         "strict_nll": float(nll.mean()), "accuracy": float((yhat[m] == y[m]).mean()),
                         "tv_mean_pred_vs_emp": 0.5 * float(np.abs(mp - emp[i]).sum()),
                         "argmax_mode": C[int(np.bincount(yhat[m], minlength=K).argmax())],
                         "empirical_mode": C[int(emp[i].argmax())],
                         "n_distinct_argmax": int((np.bincount(yhat[m], minlength=K) > 0).sum())})
    return [pd.DataFrame(out_prob), pd.DataFrame(out_perf)]


def main() -> int:
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    man = PR.load_manifest()
    y = man["target_class_id"].to_numpy()
    cur = man["current_class_id"].to_numpy()
    fold = man["fold_id"].to_numpy()
    n = len(y)

    # ------------------------------------------------------------- empirical transitions (pooled, all rows)
    T = np.zeros((K, K))
    np.add.at(T, (cur, y), 1)
    emp = T / T.sum(1, keepdims=True)
    et = pd.DataFrame([{"current_id": i, "current": C[i], "next_id": j, "next": C[j], "count": int(T[i, j]),
                        "p_next_given_current": emp[i, j], "row_total": int(T[i].sum())}
                       for i in range(K) for j in range(K)])
    et.to_csv(OUT / "empirical_transitions.csv", index=False)

    # Bayes decision under the (in-sample) empirical transition matrix: what argmax does even with the
    # population-level H1 conditional distribution (descriptive; uses all rows, not a predictive model)
    bay = emp.argmax(1)[cur]
    bd = pd.DataFrame({"class": C, "actual_count": np.bincount(y, minlength=K),
                       "argmax_count_under_empirical_H1": np.bincount(bay, minlength=K)})
    bd["recall_under_empirical_H1_argmax"] = [((bay == c) & (y == c)).sum() / max(1, (y == c).sum()) for c in range(K)]
    bd.to_csv(OUT / "bayes_decision_under_empirical_transitions.csv", index=False)

    # ------------------------------------------------------------- deterministic and probabilistic baselines
    base = []
    train_freq = {k: np.bincount(y[fold != k], minlength=K) / (fold != k).sum() for k in range(5)}
    maj = np.zeros(n, dtype=int)                                    # globally most frequent class (Pass) in every training fold
    assert all(int(train_freq[k].argmax()) == 0 for k in range(5))
    pers = cur.copy()                                               # persistence: next = current
    for name, yh in (("MAJORITY (deterministic: Pass)", maj), ("PERSISTENCE (deterministic: next = current)", pers)):
        cm = MX.confusion(y, yh, K)
        d = MX.prf(cm)
        base.append({"baseline": name, "strict_nll": np.inf, "n_true_class_zero": int((yh != y).sum()),
                     "accuracy": d["accuracy"], "macro_f1": d["macro_f1"], "weighted_f1": d["weighted_f1"],
                     "balanced_accuracy": d["balanced_accuracy"], "n_classes_predicted": int((d["predicted"] > 0).sum()),
                     "note": "point prediction = degenerate distribution; strict log loss = +inf"})
    # probabilistic persistence: p(c|e_t) = r_v 1[c = e_t] + (1 - r_v) * pi_v(c | c != e_t), r_v and pi_v from training folds
    Pp = np.zeros((n, K))
    for k in range(5):
        m, tr = fold == k, fold != k
        r = float((y[tr] == cur[tr]).mean())
        pi = train_freq[k]
        for i in range(K):
            mi = m & (cur == i)
            if not mi.any():
                continue
            q = pi.copy()
            q[i] = 0
            q = q / q.sum()
            Pp[mi] = (1 - r) * q
            Pp[mi, i] += r
    for name, PP in (("PERSISTENCE-prob (training-fold persistence rate, remainder by training frequencies)", Pp),):
        r_, pc, cm = cell_metrics(PP, y, name, cur)
        base.append({"baseline": name, **{k: r_[k] for k in ("strict_nll", "n_true_class_zero", "accuracy", "macro_f1",
                                                              "weighted_f1", "balanced_accuracy")},
                     "n_classes_predicted": int((cm.sum(0) > 0).sum()), "note": "probabilistic variant, separately labelled"})
    base.append({"baseline": "persistence rate per current class (pooled)", "note": json.dumps(
        {C[i]: round(float(T[i, i] / T[i].sum()), 4) for i in range(K)})})

    # ------------------------------------------------------------- all cells
    rows, pcs, conf_rows, tp_all, tf_all = [], [], [], [], []
    inv = pd.read_csv(ROOT / "results/experiment11_audit_behaviour_imbalance_2026-12-28/audit_data/oof_cell_inventory.csv")
    ok = set(zip(inv.loc[inv.status == "OK", "source"], inv.loc[inv.status == "OK", "family"], inv.loc[inv.status == "OK", "config"]))
    cells = [c for c in PR.discover() if (c.source, c.family, c.config) in ok]
    for idx, cell in enumerate(cells):
        P, _ = PR.load(cell, man)
        key = (cell.source, cell.family, cell.config)
        label = FOCUS.get(key, f"{cell.source}:{cell.family}|{cell.config}")
        r_, pc, cm = cell_metrics(P, y, label, cur)
        r_.update(source=cell.source, family=cell.family, config=cell.config, focus=key in FOCUS)
        pc["source"], pc["family"], pc["config"] = cell.source, cell.family, cell.config
        rows.append(r_)
        pcs.append(pc)
        if key in FOCUS:
            for i in range(K):
                for j in range(K):
                    conf_rows.append({"cell": label, "true_id": i, "true": C[i], "pred_id": j, "pred": C[j],
                                      "count": int(cm[i, j]), "row_share": cm[i, j] / max(1, cm[i].sum()),
                                      "col_share": cm[i, j] / max(1, cm[:, j].sum())})
            a, b = transition_tables(P, y, cur, label, emp)
            tp_all.append(a)
            tf_all.append(b)
        print(f"[{idx + 1}/{len(cells)}] {label} strict={r_['strict_nll']:.6f} acc={r_['accuracy']:.4f} "
              f"mF1={r_['macro_f1']:.4f} ({time.time() - t0:.0f}s)", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "all_cells_metrics.csv", index=False)
    pd.concat(pcs).to_csv(OUT / "all_cells_per_class.csv", index=False)
    pd.DataFrame(conf_rows).to_csv(OUT / "focus_confusion.csv", index=False)
    pd.concat(tp_all).to_csv(OUT / "focus_transition_probabilities.csv", index=False)
    pd.concat(tf_all).to_csv(OUT / "focus_performance_by_current.csv", index=False)
    pd.DataFrame(base).to_csv(OUT / "baselines.csv", index=False)

    # transition-pair frequency groups for the focus cells (pair count over all rows)
    pair = cur * K + y
    pcnt = np.bincount(pair, minlength=K * K)
    grp = np.select([pcnt[pair] >= 10000, pcnt[pair] >= 1000, pcnt[pair] >= 100], ["frequent (>=10k)", "intermediate (1k-10k)", "rare (100-1k)"], "very rare (<100)")
    tg = []
    for cell in cells:
        key = (cell.source, cell.family, cell.config)
        if key not in FOCUS:
            continue
        P, _ = PR.load(cell, man)
        pt = P[np.arange(n), y]
        yhat = P.argmax(1)
        for g in np.unique(grp):
            m = grp == g
            with np.errstate(divide="ignore"):
                tg.append({"cell": FOCUS[key], "pair_group": g, "n_rows": int(m.sum()), "n_pairs": int(len(np.unique(pair[m]))),
                           "strict_nll": float(-np.log(pt[m]).mean()), "recall_of_true": float((yhat[m] == y[m]).mean()),
                           "mean_p_true": float(pt[m].mean())})
    pd.DataFrame(tg).to_csv(OUT / "focus_transition_pair_groups.csv", index=False)
    (OUT / "summary.json").write_text(json.dumps({"n_cells": len(cells), "n_focus": len(FOCUS),
                                                   "seconds": round(time.time() - t0, 1)}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
