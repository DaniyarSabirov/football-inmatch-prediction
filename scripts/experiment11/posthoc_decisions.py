"""Experiment 11, Hypothesis 6 / Research Task D (decision-level methods and calibration), no training.

For selected stored OOF cells, each method is FITTED on the OOF predictions of the other four outer folds and
APPLIED to the held fold (cross-fitting; the held fold's labels never choose a parameter). Priors pi_v are the
class frequencies of the training folds of outer fold v.

Decision rules (probabilities unchanged; the decision score is NOT a probability):
  argmax                      yhat = argmax_c p_c
  prior_power(g)              yhat = argmax_c log p_c - g log pi_c          (g = 1: balanced / likelihood rule)
  macro_f1_weights            yhat = argmax_c log p_c + b_c, b fitted to maximise macro-F1 (coordinate ascent)
Probability maps (probabilities change; evaluated with all proper scores):
  temperature                 p' = softmax(log p / T), T fitted by NLL
  bias                        p' = softmax(log p + b), b fitted by NLL (convex; b_0 = 0)
  rebalanced(g)               p' ~ p / pi^g   (what an ideal prior shift by class weights w_c ~ pi_c^-g would give;
                              shown to quantify the log-loss cost of re-weighted probabilities)
Outputs: results/.../behaviour/posthoc_{metrics,per_class,bootstrap}.csv
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.experiment11 import bootstrap as BS  # noqa: E402
from src.experiment11 import metrics as MX  # noqa: E402
from src.experiment11 import predictions as PR  # noqa: E402

OUT = ROOT / "results/experiment11_audit_behaviour_imbalance_2026-12-28/behaviour"
K = PR.K
CELLS = [("unified", "MARKOV", "H1"), ("unified", "MARKOV", "H5"), ("unified", "NB", "H5"), ("unified", "MLR", "H5"),
         ("exp10", "MLR", "H5+S+T"), ("exp8", "XGB", "H1"), ("exp8", "XGB", "H5"), ("exp8", "XGB", "H5+S-GEO"),
         ("exp10", "XGB", "H5+S+T"), ("exp10", "MLP", "H5+S+T"), ("exp10", "LSTM", "H5+S+T")]
GAMMAS = [0.25, 0.5, 0.75, 1.0]
GRID = np.linspace(-4, 4, 41)


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def fit_temperature(L, y):
    def f(lt):
        q = softmax(L / np.exp(lt))
        return -np.log(q[np.arange(len(y)), y]).mean()
    r = minimize_scalar(f, bounds=(np.log(0.05), np.log(20)), method="bounded", options={"xatol": 1e-6})
    return float(np.exp(r.x))


def fit_bias(L, y):
    Y = np.eye(K)[y]

    def f(b1):
        b = np.r_[0.0, b1]
        q = softmax(L + b)
        val = -np.log(q[np.arange(len(y)), y]).mean()
        g = (q - Y).mean(0)[1:]
        return val, g
    r = minimize(f, np.zeros(K - 1), jac=True, method="L-BFGS-B", options={"maxiter": 500, "gtol": 1e-9})
    return np.r_[0.0, r.x]


def fit_macro_f1_weights(L, y, sweeps=3):
    b = np.zeros(K)
    for _ in range(sweeps):
        for c in range(K):
            S = L + b
            S_other = S.copy()
            S_other[:, c] = -np.inf
            arg_o = S_other.argmax(1)
            m_o = S_other[np.arange(len(y)), arg_o]
            best_f, best_g = -1, b[c]
            for g in GRID:
                yhat = np.where(L[:, c] + g > m_o, c, arg_o)
                f1 = BS.macro_f1_from_cm(MX.confusion(y, yhat, K).astype(float))
                if f1 > best_f + 1e-12:
                    best_f, best_g = f1, g
            b[c] = best_g
    return b


def evaluate(P, yhat, y, prob_changed):
    d = MX.prf(MX.confusion(y, yhat, K))
    out = {"accuracy": d["accuracy"], "macro_f1": d["macro_f1"], "weighted_f1": d["weighted_f1"],
           "balanced_accuracy": d["balanced_accuracy"],
           "n_classes_predicted": int((d["predicted"] > 0).sum()),
           "argmax_share_pass": float((yhat == 0).mean()), "argmax_share_carry": float((yhat == 1).mean())}
    if prob_changed or P is not None:
        out.update(MX.log_loss(P, y))
        out["brier"] = MX.brier(P, y)["brier"]
        out["ece_top15_right"] = MX.ece_top_label(P, y)
        out["mean_classwise_ece"] = float(MX.classwise_ece(P, y).mean())
        out["macro_ap"] = float(np.nanmean([MX.average_precision(P[:, c], y == c) for c in range(K)]))
    return out, d


def main():
    t0 = time.time()
    man = PR.load_manifest()
    y, fold, match = man["target_class_id"].to_numpy(), man["fold_id"].to_numpy(), man["match_id"].to_numpy()
    n = len(y)
    prior = {v: np.bincount(y[fold != v], minlength=K) / (fold != v).sum() for v in range(5)}
    g, G = BS.group_index(match)
    W = BS.draws(G)
    allcells = {(c.source, c.family, c.config): c for c in PR.discover()}
    rows, pcs, boots, params = [], [], [], []
    for key in CELLS:
        P, _ = PR.load(allcells[key], man)
        label = f"{key[1]}|{key[2]}"
        L = np.log(np.maximum(P, 1e-300))
        methods = {}                                    # name -> (P_eval or None, yhat)
        yh = {"argmax": P.argmax(1)}
        for gm in GAMMAS:
            yh[f"prior_power({gm})"] = np.empty(n, int)
        yh["macro_f1_weights"] = np.empty(n, int)
        Pt, Pb = np.empty_like(P), np.empty_like(P)
        Pr = {gm: np.empty_like(P) for gm in GAMMAS}
        for v in range(5):
            te, trn = fold == v, fold != v
            lp = np.log(prior[v])
            for gm in GAMMAS:
                yh[f"prior_power({gm})"][te] = (L[te] - gm * lp).argmax(1)
                Pr[gm][te] = softmax(L[te] - gm * lp)
            b = fit_macro_f1_weights(L[trn], y[trn])
            yh["macro_f1_weights"][te] = (L[te] + b).argmax(1)
            T = fit_temperature(L[trn], y[trn])
            Pt[te] = softmax(L[te] / T)
            bb = fit_bias(L[trn], y[trn])
            Pb[te] = softmax(L[te] + bb)
            params.append({"cell": label, "fold": v, "temperature": T, **{f"bias_{c}": bb[c] for c in range(K)},
                           **{f"f1w_{c}": b[c] for c in range(K)}})
        for name, yy in yh.items():
            methods[name] = (P, yy, False)
        methods["temperature"] = (Pt, Pt.argmax(1), True)
        methods["bias"] = (Pb, Pb.argmax(1), True)
        for gm in GAMMAS:
            methods[f"rebalanced({gm})"] = (Pr[gm], Pr[gm].argmax(1), True)
        base_cm = BS.per_group_confusion(y, yh["argmax"], g, G)
        base_ll = BS.per_group_sum(-np.log(np.maximum(P[np.arange(n), y], 1e-300)), g, G)
        cnt = np.bincount(g, minlength=G).astype(float)
        for name, (PP, yy, changed) in methods.items():
            r, d = evaluate(PP, yy, y, changed)
            rows.append({"cell": label, "method": name, "probabilities_changed": changed, **r})
            pcs.append(pd.DataFrame({"cell": label, "method": name, "class": PR.CLASSES, "support": d["support"],
                                     "predicted": d["predicted"], "precision": d["precision"], "recall": d["recall"],
                                     "f1": d["f1"]}))
            if name != "argmax":
                cm = BS.per_group_confusion(y, yy, g, G)
                f1r = BS.macro_f1_from_cm(np.einsum("bg,gij->bij", W, cm)) - BS.macro_f1_from_cm(np.einsum("bg,gij->bij", W, base_cm))
                acc_r = (np.einsum("bg,gii->b", W, cm) - np.einsum("bg,gii->b", W, base_cm)) / (W @ cnt)
                rec = {"cell": label, "method": name, "metric_vs_argmax": "macro_f1",
                       "diff": float(BS.macro_f1_from_cm(cm.sum(0)) - BS.macro_f1_from_cm(base_cm.sum(0))),
                       "ci_low": BS.ci(f1r)[0], "ci_high": BS.ci(f1r)[1]}
                boots.append(rec)
                boots.append({"cell": label, "method": name, "metric_vs_argmax": "accuracy",
                              "diff": float((yy == y).mean() - (yh["argmax"] == y).mean()),
                              "ci_low": BS.ci(acc_r)[0], "ci_high": BS.ci(acc_r)[1]})
                if changed:
                    ll = BS.per_group_sum(-np.log(np.maximum(PP[np.arange(n), y], 1e-300)), g, G)
                    llr = BS.pooled_mean_reps(ll, cnt, W) - BS.pooled_mean_reps(base_ll, cnt, W)
                    boots.append({"cell": label, "method": name, "metric_vs_argmax": "strict_nll (vs original p)",
                                  "diff": float(ll.sum() / n - base_ll.sum() / n), "ci_low": BS.ci(llr)[0],
                                  "ci_high": BS.ci(llr)[1]})
        print(f"{label} done ({time.time() - t0:.0f}s)", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "posthoc_metrics.csv", index=False)
    pd.concat(pcs).to_csv(OUT / "posthoc_per_class.csv", index=False)
    pd.DataFrame(boots).to_csv(OUT / "posthoc_bootstrap.csv", index=False)
    pd.DataFrame(params).to_csv(OUT / "posthoc_fitted_parameters.csv", index=False)


if __name__ == "__main__":
    main()
