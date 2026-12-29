r"""Experiment 11, F1: nested decision-layer study (approved 2026-12-28). Probabilities are NEVER modified.

For outer fold v, the decision score of class c is  s_c(x) = log p_c(x) - gamma * log pi_c + b_c, where p are the
STORED outer OOF probabilities (unchanged, so NLL / Brier / calibration are those of the benchmark), pi = the class
frequencies of the rows the model was trained on, and the decision is argmax_c s_c. Rules:
  R0 argmax                   gamma = 0, b = 0                                 (maximises expected accuracy)
  R1 prior power, macro-F1    gamma* = argmax inner macro-F1, gamma in {0, 0.05, ..., 1.5}, b = 0
  R2 prior power, bal. acc.   gamma** = argmax inner balanced accuracy, same grid, b = 0
  R3 balanced Bayes rule      gamma = 1 fixed (no tuning; the decision maximising expected balanced accuracy
                              for calibrated p)
  R4 class offsets, macro-F1  gamma = gamma*, then b by coordinate ascent on inner macro-F1 (3 sweeps, 41-point grid
                              in [-3, 3]); 15 offsets
Nested selection: the inner OOF predictions of fold v (data/interim/experiment11/f1_inner/, produced by the stored
cell's own protocol on v's four training folds) choose gamma / b; each inner prediction uses ITS inner model's
training prior. Fold v's labels never choose a parameter. Ties -> smallest gamma (grid order).
Outputs (results/.../f1_decision/): f1_selected_parameters.csv, f1_metrics.csv, f1_per_class.csv,
f1_frequency_groups.csv, f1_bootstrap_vs_argmax.csv, f1_inner_vs_outer.csv, f1_seed_robustness.csv
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.experiment11 import bootstrap as BS  # noqa: E402
from src.experiment11 import metrics as MX  # noqa: E402
from src.experiment11 import predictions as PR  # noqa: E402

OUT = ROOT / "results/experiment11_audit_behaviour_imbalance_2026-12-28/f1_decision"
INNER = ROOT / "data/interim/experiment11/f1_inner"
K = 15
GAMMA = np.round(np.arange(0, 1.5001, 0.05), 2)
BGRID = np.linspace(-3, 3, 41)
GROUP = {0: "frequent", 1: "frequent", 2: "intermediate", 8: "intermediate"}
CELLS = [  # label, inner family / dir, stored (source, family, config)
    ("MARKOV|H1", "MARKOV/H1", ("unified", "MARKOV", "H1")), ("MARKOV|H5", "MARKOV/H5", ("unified", "MARKOV", "H5")),
    ("MLR|H1", "MLR/H1", ("unified", "MLR", "H1")), ("MLR|H5", "MLR/H5", ("unified", "MLR", "H5")),
    ("XGB|H1", "XGB/H1", ("exp8", "XGB", "H1")), ("XGB|H5", "XGB/H5", ("exp8", "XGB", "H5")),
    ("XGB|H5+S", "XGB/H5_S-GEO", ("exp8", "XGB", "H5+S-GEO")), ("XGB|H5+S+T", "XGB/H5_S_T", ("exp10", "XGB", "H5+S+T")),
    ("MLP|H1", "MLP/H1", ("exp9", "MLP", "H1")), ("MLP|H5", "MLP/H5", ("exp9", "MLP", "H5")),
    ("MLP|H5+S", "MLP/H5_S-GEO", ("exp9", "MLP", "H5+S-GEO")), ("MLP|H5+S+T", "MLP/H5_S_T", ("exp10", "MLP", "H5+S+T")),
    ("MLP|H5+S+T seed1", "MLP/H5_S_T__seed1", ("exp10", "MLP__seed1", "H5+S+T")),
    ("MLP|H5+S+T seed2", "MLP/H5_S_T__seed2", ("exp10", "MLP__seed2", "H5+S+T")),
]


def macro_f1(y, yh):
    return BS.macro_f1_from_cm(MX.confusion(y, yh, K).astype(float))


def bal_acc(y, yh):
    return BS.balanced_accuracy_from_cm(MX.confusion(y, yh, K).astype(float))


def decide(L, logpi, gamma, b):
    return (L - gamma * logpi + b).argmax(1)


def fit_offsets(L, logpi, y, gamma, sweeps=3):
    b = np.zeros(K)
    S0 = L - gamma * logpi
    for _ in range(sweeps):
        for c in range(K):
            S = S0 + b
            So = S.copy()
            So[:, c] = -np.inf
            ao = So.argmax(1)
            mo = So[np.arange(len(y)), ao]
            best, bv = -1.0, b[c]
            for g in BGRID:
                f = macro_f1(y, np.where(S0[:, c] + g > mo, c, ao))
                if f > best + 1e-12:
                    best, bv = f, g
            b[c] = bv
    return b


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    man = PR.load_manifest()
    y, fold, match = man["target_class_id"].to_numpy(), man["fold_id"].to_numpy(), man["match_id"].to_numpy()
    n = len(y)
    g, G = BS.group_index(match)
    W = BS.draws(G)
    cnt = np.bincount(g, minlength=G).astype(float)
    disc = {(c.source, c.family, c.config): c for c in PR.discover()}
    prior_outer = {v: np.bincount(y[fold != v], minlength=K) / (fold != v).sum() for v in range(5)}
    sel, mets, pcs, grp, boot, io = [], [], [], [], [], []
    for label, idir, key in CELLS:
        if not all((INNER / idir / f"outer{v}" / "meta.json").exists() for v in range(5)):
            print(f"skip {label}: inner OOF incomplete", flush=True)
            continue
        P, _ = PR.load(disc[key], man)
        L = np.log(np.maximum(P, 1e-300))
        dec = {r: np.empty(n, int) for r in ("R0 argmax", "R1 prior-power (macro-F1)", "R2 prior-power (balanced acc.)",
                                             "R3 balanced Bayes (gamma = 1)", "R4 class offsets (macro-F1)")}
        for v in range(5):
            d = INNER / idir / f"outer{v}"
            Q = np.load(d / "proba.npy").astype(np.float64)
            rid, uf = np.load(d / "row_id.npy"), np.load(d / "inner_fold.npy")
            meta = json.loads((d / "meta.json").read_text())
            if not np.array_equal(np.sort(rid), np.flatnonzero(fold != v)):
                raise PR.AlignmentError(f"{label} outer {v}: inner rows wrong")
            Q /= Q.sum(1, keepdims=True)                      # float32 storage: renormalise
            Lq = np.log(np.maximum(Q, 1e-300))
            yq = y[rid]
            logpi_q = np.empty((len(rid), K))
            for s in meta["inner"]:
                cc = np.asarray(s["inner_train_class_counts"], float)
                logpi_q[uf == s["inner_held_fold"]] = np.log(cc / cc.sum())
            f1s = [macro_f1(yq, decide(Lq, logpi_q, gm, 0)) for gm in GAMMA]
            bas = [bal_acc(yq, decide(Lq, logpi_q, gm, 0)) for gm in GAMMA]
            g1, g2 = float(GAMMA[int(np.argmax(f1s))]), float(GAMMA[int(np.argmax(bas))])
            b4 = fit_offsets(Lq, logpi_q, yq, g1)
            f1_r4_inner = macro_f1(yq, decide(Lq, logpi_q, g1, b4))
            m = fold == v
            lp = np.log(prior_outer[v])
            dec["R0 argmax"][m] = L[m].argmax(1)
            dec["R1 prior-power (macro-F1)"][m] = decide(L[m], lp, g1, 0)
            dec["R2 prior-power (balanced acc.)"][m] = decide(L[m], lp, g2, 0)
            dec["R3 balanced Bayes (gamma = 1)"][m] = decide(L[m], lp, 1.0, 0)
            dec["R4 class offsets (macro-F1)"][m] = decide(L[m], lp, g1, b4)
            sel.append({"cell": label, "outer_fold": v, "gamma_macro_f1": g1, "gamma_balanced_acc": g2,
                        "inner_macro_f1_at_gamma": max(f1s), "inner_balanced_acc_at_gamma": max(bas),
                        "inner_macro_f1_argmax": f1s[0], "inner_macro_f1_R4": f1_r4_inner,
                        **{f"offset_{PR.CLASSES[c]}": float(b4[c]) for c in range(K)}})
            for r, yh in dec.items():
                yv = y[m]
                io.append({"cell": label, "outer_fold": v, "rule": r, "outer_macro_f1": macro_f1(yv, yh[m]),
                           "outer_balanced_acc": bal_acc(yv, yh[m]), "outer_accuracy": float((yh[m] == yv).mean()),
                           "inner_macro_f1_selected": {"R1 prior-power (macro-F1)": max(f1s), "R4 class offsets (macro-F1)": f1_r4_inner}.get(r)})
        base_cm = BS.per_group_confusion(y, dec["R0 argmax"], g, G)
        for r, yh in dec.items():
            cm = MX.confusion(y, yh, K)
            d = MX.prf(cm)
            fp = cm.sum(0) - np.diag(cm)
            fpr = fp / (n - cm.sum(1))
            mets.append({"cell": label, "rule": r, "accuracy": d["accuracy"], "macro_f1": d["macro_f1"],
                         "weighted_f1": d["weighted_f1"], "balanced_accuracy": d["balanced_accuracy"],
                         "n_classes_predicted": int((d["predicted"] > 0).sum()),
                         "argmax_share_pass_carry": float(np.isin(yh, [0, 1]).mean()),
                         "note": "probabilities unchanged: strict NLL / Brier / ECE = the stored cell"})
            pc = pd.DataFrame({"cell": label, "rule": r, "class_id": np.arange(K), "class": PR.CLASSES,
                               "group": [GROUP.get(c, "infrequent") for c in range(K)], "support": d["support"].astype(int),
                               "predicted": d["predicted"].astype(int), "predicted_share": d["predicted"] / n,
                               "actual_share": d["support"] / n, "precision": d["precision"], "recall": d["recall"],
                               "f1": d["f1"], "false_positive_rate": fpr, "false_positives": fp.astype(int)})
            pcs.append(pc)
            gg = pc.groupby("group").agg(mean_recall=("recall", "mean"), mean_precision=("precision", "mean"),
                                         mean_f1=("f1", "mean"), mean_fpr=("false_positive_rate", "mean"),
                                         predicted_share=("predicted_share", "sum"), actual_share=("actual_share", "sum")).reset_index()
            gg.insert(0, "rule", r)
            gg.insert(0, "cell", label)
            grp.append(gg)
            if r != "R0 argmax":
                cmg = BS.per_group_confusion(y, yh, g, G)
                rec = {"cell": label, "rule": r}
                for nm, fn in (("macro_f1", BS.macro_f1_from_cm), ("balanced_accuracy", BS.balanced_accuracy_from_cm)):
                    rr = fn(np.einsum("bg,gij->bij", W, cmg)) - fn(np.einsum("bg,gij->bij", W, base_cm))
                    rec[f"d_{nm}"] = fn(cmg.sum(0)) - fn(base_cm.sum(0))
                    rec[f"d_{nm}_ci_low"], rec[f"d_{nm}_ci_high"] = BS.ci(rr)
                ra = (np.einsum("bg,gii->b", W, cmg) - np.einsum("bg,gii->b", W, base_cm)) / (W @ cnt)
                rec["d_accuracy"] = float((yh == y).mean() - (dec["R0 argmax"] == y).mean())
                rec["d_accuracy_ci_low"], rec["d_accuracy_ci_high"] = BS.ci(ra)
                boot.append(rec)
        print(f"{label} done", flush=True)
    pd.DataFrame(sel).to_csv(OUT / "f1_selected_parameters.csv", index=False)
    M = pd.DataFrame(mets)
    M.to_csv(OUT / "f1_metrics.csv", index=False)
    pd.concat(pcs).to_csv(OUT / "f1_per_class.csv", index=False)
    pd.concat(grp).to_csv(OUT / "f1_frequency_groups.csv", index=False)
    pd.DataFrame(boot).to_csv(OUT / "f1_bootstrap_vs_argmax.csv", index=False)
    pd.DataFrame(io).to_csv(OUT / "f1_inner_vs_outer.csv", index=False)
    s = M[M.cell.str.startswith("MLP|H5+S+T")]
    if len(s):
        s.pivot_table(index="rule", columns="cell", values=["macro_f1", "balanced_accuracy", "accuracy"]).to_csv(OUT / "f1_seed_robustness.csv")


if __name__ == "__main__":
    main()
