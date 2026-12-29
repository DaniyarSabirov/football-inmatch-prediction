r"""Experiment 11, item 8: classwise calibration, discrimination, confidence and conditional calibration.

Matching mean predicted probabilities to class frequencies ("calibration-in-the-large") is necessary but NOT
sufficient for calibration. For each focus cell and each class c (one-vs-rest, scores p_c), this script reports:
  * reliability tables: 15 equal-width bins on p_c (right-closed) AND 15 equal-mass bins (quantiles of p_c); per bin:
    n, mean p_c, observed frequency of c; classwise ECE in both binnings and the maximum calibration error
    (MCE, bins with n >= 200);
  * Murphy decomposition of the one-vs-rest Brier score on the equal-mass bins: BS_c ~= REL - RES + UNC
    (REL = calibration error, RES = resolution / discrimination, UNC = base-rate uncertainty pi_c (1 - pi_c));
    the bin-induced residual is reported;
  * calibration intercept a and slope b of the logistic recalibration logit P(y = c) = a + b logit(p_c), fitted by
    Newton's method on all rows (descriptive diagnostic, no model selection); b < 1 = over-confident, b > 1 =
    under-confident; a = 0, b = 1 for perfect calibration;
  * discrimination: one-vs-rest ROC AUC (Mann-Whitney, ties = 1/2) and AP;
  * conditional calibration given the current event: for every (current i, next c) the signed gap
    mean_{rows with e_t = i} p_c - freq(next = c | e_t = i), summarised per current class as the maximum absolute
    gap and the support-weighted mean absolute gap;
  * calibration of DECISIONS: for each class, the mean p_c of the rows where c is the argmax vs the precision of
    those decisions (a calibrated model has mean p_c ~= precision);
  * confidence calibration (top label) in 15 equal-mass bins.
Match-level bootstrap (B = 200, seed 7) 95 % intervals are given for the classwise ECE (equal-mass) and the slope of
the main cell XGB|H5+S+T.
Outputs: results/.../calibration/{classwise_calibration.csv, reliability_bins.csv, conditional_calibration.csv,
decision_calibration.csv, top_label_bins.csv, bootstrap_main_cell.csv}
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.experiment11 import bootstrap as BS  # noqa: E402
from src.experiment11 import metrics as MX  # noqa: E402
from src.experiment11 import predictions as PR  # noqa: E402

OUT = ROOT / "results/experiment11_audit_behaviour_imbalance_2026-12-28/calibration"
PIL = ROOT / "data/interim/experiment11/pilot/MLP"
K = 15
CELLS = {"MARKOV|H1": ("unified", "MARKOV", "H1"), "MARKOV|H5": ("unified", "MARKOV", "H5"), "NB|H5": ("unified", "NB", "H5"),
         "MLR|H5": ("unified", "MLR", "H5"), "MLR|H5+S+T": ("exp10", "MLR", "H5+S+T"), "XGB|H1": ("exp8", "XGB", "H1"),
         "XGB|H5": ("exp8", "XGB", "H5"), "XGB|H5+S+T": ("exp10", "XGB", "H5+S+T"), "MLP|H5+S+T": ("exp10", "MLP", "H5+S+T"),
         "LSTM|H5+S+T": ("exp10", "LSTM", "H5+S+T"), "RF-mix|H5+S": ("exp9", "RF-mix", "H5+S-GEO"),
         "HNB-hist-T|H5+S": ("exp9", "HNB-hist-T", "H5+S-GEO")}


def logit(p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return np.log(p) - np.log1p(-p)


def recal_fit(z, t, iters=50):
    a, b = 0.0, 1.0
    for _ in range(iters):
        s = 1 / (1 + np.exp(-(a + b * z)))
        ga, gb = (s - t).sum(), ((s - t) * z).sum()
        w = s * (1 - s)
        haa, hab, hbb = w.sum(), (w * z).sum(), (w * z * z).sum()
        det = haa * hbb - hab ** 2
        da, db = (hbb * ga - hab * gb) / det, (haa * gb - hab * ga) / det
        a, b = a - da, b - db
        if abs(da) + abs(db) < 1e-10:
            break
    return a, b


def auc(score, pos):
    from scipy.stats import rankdata
    r = rankdata(score)
    n1 = pos.sum()
    n0 = len(pos) - n1
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def eq_mass_bins(p, n_bins=15):
    order = np.argsort(p, kind="mergesort")
    b = np.empty(len(p), int)
    b[order] = np.minimum((np.arange(len(p)) * n_bins) // len(p), n_bins - 1)
    return b


def classwise(P, y, cur, label, bins_out, cond_out, dec_out, top_out):
    n = len(y)
    rows = []
    for c in range(K):
        p, t = P[:, c], (y == c).astype(float)
        out = {"cell": label, "class_id": c, "class": PR.CLASSES[c], "support": int(t.sum()), "base_rate": t.mean(),
               "mean_p": p.mean()}
        for kind, b in (("equal_width", MX._bin_index(p, 15)), ("equal_mass", eq_mass_bins(p))):
            nb = np.bincount(b, minlength=15)
            sp = np.bincount(b, weights=p, minlength=15)
            st = np.bincount(b, weights=t, minlength=15)
            ok = nb > 0
            mp, mt = sp[ok] / nb[ok], st[ok] / nb[ok]
            out[f"ece_{kind}"] = float((nb[ok] * np.abs(mp - mt)).sum() / n)
            big = nb[ok] >= 200
            out[f"mce_{kind}"] = float(np.abs(mp - mt)[big].max()) if big.any() else np.nan
            for i, j in enumerate(np.flatnonzero(ok)):
                bins_out.append({"cell": label, "class": PR.CLASSES[c], "binning": kind, "bin": int(j), "n": int(nb[j]),
                                 "mean_p": float(mp[i]), "observed": float(mt[i])})
            if kind == "equal_mass":
                rel = float((nb[ok] * (mp - mt) ** 2).sum() / n)
                res = float((nb[ok] * (mt - t.mean()) ** 2).sum() / n)
                unc = float(t.mean() * (1 - t.mean()))
                bs = float(((p - t) ** 2).mean())
                out.update(brier_ovr=bs, murphy_REL=rel, murphy_RES=res, murphy_UNC=unc, murphy_residual=bs - (rel - res + unc),
                           skill_vs_base_rate=1 - bs / unc)
        a, b = recal_fit(logit(p), t)
        out.update(calibration_intercept=a, calibration_slope=b, auc=auc(p, t.astype(bool)),
                   ap=MX.average_precision(p, t.astype(bool)))
        yh = P.argmax(1)
        m = yh == c
        dec_out.append({"cell": label, "class": PR.CLASSES[c], "n_decisions": int(m.sum()),
                        "mean_p_on_decisions": float(p[m].mean()) if m.any() else np.nan,
                        "precision_of_decisions": float((y[m] == c).mean()) if m.any() else np.nan})
        rows.append(out)
    # conditional calibration given the current event
    for i in range(K):
        mi = cur == i
        if not mi.any():
            continue
        gap = P[mi].mean(0) - np.bincount(y[mi], minlength=K) / mi.sum()
        w = np.bincount(y[mi], minlength=K) / mi.sum()
        cond_out.append({"cell": label, "current": PR.CLASSES[i], "n_rows": int(mi.sum()), "max_abs_gap": float(np.abs(gap).max()),
                         "argmax_gap_class": PR.CLASSES[int(np.abs(gap).argmax())], "signed_gap_at_max": float(gap[np.abs(gap).argmax()]),
                         "mean_abs_gap": float(np.abs(gap).mean()), "frequency_weighted_abs_gap": float((w * np.abs(gap)).sum())})
    conf = P.max(1)
    corr = (P.argmax(1) == y).astype(float)
    b = eq_mass_bins(conf)
    for j in range(15):
        m = b == j
        top_out.append({"cell": label, "bin": j, "n": int(m.sum()), "mean_confidence": float(conf[m].mean()), "accuracy": float(corr[m].mean())})
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    man = PR.load_manifest()
    y, cur, fold = man["target_class_id"].to_numpy(), man["current_class_id"].to_numpy(), man["fold_id"].to_numpy()
    disc = {(c.source, c.family, c.config): c for c in PR.discover()}
    allr, bins_out, cond_out, dec_out, top_out = [], [], [], [], []
    sys.path.insert(0, str(ROOT / "scripts/experiment11"))
    from evaluate_pilot import load_dir, prior_correct

    def loaders():                                        # one matrix in memory at a time
        for k, v in CELLS.items():
            yield k, PR.load(disc[v], man)[0]
        Pw, metas = load_dir(PIL / "w0.5" / "H5_S_T", man)
        yield "MLP|H5+S+T weighted 0.5 (raw)", Pw
        yield "MLP|H5+S+T weighted 0.5 (prior-corrected)", prior_correct(Pw, metas, man, "class_weights")
    for label, P in loaders():
        allr += classwise(P, y, cur, label, bins_out, cond_out, dec_out, top_out)
        print(label, "done", flush=True)
        del P
    pd.DataFrame(allr).to_csv(OUT / "classwise_calibration.csv", index=False)
    pd.DataFrame(bins_out).to_csv(OUT / "reliability_bins.csv", index=False)
    pd.DataFrame(cond_out).to_csv(OUT / "conditional_calibration.csv", index=False)
    pd.DataFrame(dec_out).to_csv(OUT / "decision_calibration.csv", index=False)
    pd.DataFrame(top_out).to_csv(OUT / "top_label_bins.csv", index=False)
    # bootstrap for the main cell: classwise equal-mass ECE and calibration slope
    g, G = BS.group_index(man["match_id"].to_numpy())
    rng = np.random.default_rng(7)
    P = PR.load(disc[CELLS["XGB|H5+S+T"]], man)[0]
    members = [np.flatnonzero(g == j) for j in range(G)]
    reps = []
    for r in range(200):
        idx = np.concatenate([members[j] for j in rng.integers(0, G, G)])
        Pi, yi = P[idx], y[idx]
        for c in range(K):
            p, t = Pi[:, c], (yi == c).astype(float)
            bb = eq_mass_bins(p)
            nb = np.bincount(bb, minlength=15)
            ece = float((np.abs(np.bincount(bb, weights=p, minlength=15) - np.bincount(bb, weights=t, minlength=15))).sum() / len(p))
            a, s = recal_fit(logit(p), t)
            reps.append({"rep": r, "class": PR.CLASSES[c], "ece_equal_mass": ece, "slope": s, "intercept": a})
    R = pd.DataFrame(reps)
    q = R.groupby("class").agg(ece_lo=("ece_equal_mass", lambda s: s.quantile(0.025)), ece_hi=("ece_equal_mass", lambda s: s.quantile(0.975)),
                               slope_lo=("slope", lambda s: s.quantile(0.025)), slope_hi=("slope", lambda s: s.quantile(0.975)),
                               intercept_lo=("intercept", lambda s: s.quantile(0.025)), intercept_hi=("intercept", lambda s: s.quantile(0.975))).reset_index()
    q.to_csv(OUT / "bootstrap_main_cell.csv", index=False)


if __name__ == "__main__":
    main()
