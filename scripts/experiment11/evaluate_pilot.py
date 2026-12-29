"""Experiment 11: evaluation of the exploratory pilot (configs/experiment11_pilot_v1.yaml).

Every pilot cell is verified with the same loader as the stored benchmark (exact once-per-row coverage of its
folds, valid probabilities). Comparisons are paired (same rows, same folds, same seeds where applicable):
  * weighted / undersampled / focal / weight-decay / training-fraction arms vs the stored baseline OOF of the same
    configuration (MLP|H1, MLP|H5: experiment 9; MLP|H5+S+T: experiment 10), which the pilot reproduced bitwise
    on fold 0 (reproduction gate);
  * weighted arms: raw probabilities q AND prior-corrected p ~ q / w (w = the fold's stored training weights;
    rho for undersampling), and the decision of the weighted model vs the post-hoc rule argmax p / pi^gamma on the
    UNWEIGHTED baseline (pi = training-fold priors) - the test of whether weighting learns anything beyond a prior
    shift;
  * ablations (FLAT path) vs the FLAT reference of the full configuration;
  * proxy audit: how well e_t is recoverable from blocks that exclude it;
  * XGB pilot (folds 0-1 only) vs the stored experiment-10 XGB|H5+S+T restricted to the same rows.
Outputs: results/.../pilot/pilot_metrics.csv, pilot_per_class.csv, pilot_comparisons.csv, pilot_proxy.csv,
pilot_learning_curve.csv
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

OUT = ROOT / "results/experiment11_audit_behaviour_imbalance_2026-12-28/pilot"
PIL = ROOT / "data/interim/experiment11/pilot"
K = PR.K
STORED = {"H1": ("exp9", "MLP", "H1"), "H5": ("exp9", "MLP", "H5"), "H5+S+T": ("exp10", "MLP", "H5+S+T")}


def load_dir(path: Path, man, folds=(0, 1, 2, 3, 4)):
    """Pilot cell -> (P with NaN outside its folds, metas). Verifies exact fold coverage."""
    fold = man["fold_id"].to_numpy()
    P = np.full((len(fold), K), np.nan)
    metas = []
    for k in folds:
        d = path / f"fold{k}"
        r, p = np.load(d / "row_id.npy"), np.load(d / "proba.npy")
        if not np.array_equal(np.sort(r), np.flatnonzero(fold == k)):
            raise PR.AlignmentError(f"{path} fold {k}: rows differ from the manifest fold")
        if not np.isfinite(p).all() or (p < 0).any() or np.abs(p.sum(1) - 1).max() > 1e-9:
            raise PR.AlignmentError(f"{path} fold {k}: invalid probabilities")
        P[r] = p
        metas.append(json.loads((d / "meta.json").read_text()))
    return P, metas


def prior_correct(P, metas, man, key):
    fold = man["fold_id"].to_numpy()
    Q = P.copy()
    for m in metas:
        w = np.asarray(m[key] if key in m else m["class_weights_outer"], float)
        rows = fold == m["fold"]
        Q[rows] = P[rows] / w
        Q[rows] /= Q[rows].sum(1, keepdims=True)
    return Q


def full_metrics(P, y, rows):
    P, y = P[rows], y[rows]
    ll = MX.log_loss(P, y)
    d = MX.prf(MX.confusion(y, P.argmax(1), K))
    ap = np.array([MX.average_precision(P[:, c], y == c) for c in range(K)])
    out = {**ll, "brier": MX.brier(P, y)["brier"], "accuracy": d["accuracy"], "macro_f1": d["macro_f1"],
           "weighted_f1": d["weighted_f1"], "balanced_accuracy": d["balanced_accuracy"], "macro_ap": float(np.nanmean(ap)),
           "ece_top15_right": MX.ece_top_label(P, y), "mean_classwise_ece": float(MX.classwise_ece(P, y).mean()),
           "n_classes_predicted": int((d["predicted"] > 0).sum()),
           "argmax_share_pass_carry": float(np.isin(P.argmax(1), [0, 1]).mean())}
    pc = pd.DataFrame({"class": PR.CLASSES, "support": d["support"], "argmax_freq": d["predicted"] / len(y),
                       "mean_prob": P.mean(0), "precision": d["precision"], "recall": d["recall"], "f1": d["f1"], "ap": ap,
                       "nll_given_true": MX.per_class_nll(P, y)})
    return out, pc


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    man = PR.load_manifest()
    y, fold = man["target_class_id"].to_numpy(), man["fold_id"].to_numpy()
    cur = man["current_class_id"].to_numpy()
    g, G = BS.group_index(man["match_id"].to_numpy())
    W = BS.draws(G)
    disc = {(c.source, c.family, c.config): c for c in PR.discover()}
    prior = {v: np.bincount(y[fold != v], minlength=K) / (fold != v).sum() for v in range(5)}
    cells = {}                                       # label -> (P, rows, yref)
    metas_of = {}
    allrows = np.ones(len(y), bool)
    for cfg, key in STORED.items():
        cells[f"MLP|{cfg} baseline (stored)"] = (PR.load(disc[key], man)[0], allrows, y)
    for arm in ("w0.5", "w1.0", "us0.5", "focal2", "wd0", "wd1e-3", "frac0.25", "frac0.5"):
        for cfg in ("H1", "H5", "H5+S+T"):
            p = PIL / "MLP" / arm / cfg.replace("+", "_")
            if not p.exists():
                continue
            P, metas = load_dir(p, man)
            cells[f"MLP|{cfg} {arm}"] = (P, allrows, y)
            metas_of[f"MLP|{cfg} {arm}"] = metas
            if arm in ("w0.5", "w1.0"):
                cells[f"MLP|{cfg} {arm} prior-corrected"] = (prior_correct(P, metas, man, "class_weights"), allrows, y)
            if arm == "us0.5":
                cells[f"MLP|{cfg} {arm} prior-corrected"] = (prior_correct(P, metas, man, "undersample_rho"), allrows, y)
    for cfg in ("H5", "H5-noCur", "T5", "S+T5", "H5+S+T", "H5+S+T-noCur"):
        P, metas = load_dir(PIL / "MLP/base" / f"FLAT-{cfg.replace('+', '_')}", man)
        cells[f"MLP FLAT:{cfg}"] = (P, allrows, y)
        metas_of[f"MLP FLAT:{cfg}"] = metas
    for w in (1, 2, 5):
        P, _ = load_dir(PIL / f"ST-MARKOV/H{w}_S-DISC-ZP_T-DISC", man)
        cells[f"ST-MARKOV|H{w}+S-DISC-ZP+T-DISC"] = (P, allrows, y)
    # XGB pilot (folds 0, 1)
    xg = PR.load(disc[("exp10", "XGB", "H5+S+T")], man)[0]
    r01 = np.isin(fold, [0, 1])
    cells["XGB|H5+S+T baseline (stored), folds 0-1"] = (xg, r01, y)
    for arm in ("w0.5", "w1.0"):
        p = PIL / "XGB" / arm / "H5_S_T"
        if all((p / f"fold{k}" / "meta.json").exists() for k in (0, 1)):
            P, metas = load_dir(p, man, (0, 1))
            cells[f"XGB|H5+S+T {arm}, folds 0-1"] = (P, r01, y)
            cells[f"XGB|H5+S+T {arm} prior-corrected, folds 0-1"] = (prior_correct(P, metas, man, "class_weights_outer"), r01, y)
    # post-hoc decision rule equivalents on the stored baselines (probabilities unchanged; argmax of p / pi^gamma)
    dec = {}
    for cfg in ("H1", "H5", "H5+S+T"):
        P0 = cells[f"MLP|{cfg} baseline (stored)"][0]
        for gm in (0.5, 1.0):
            yh = np.empty(len(y), int)
            for v in range(5):
                m = fold == v
                yh[m] = (np.log(np.maximum(P0[m], 1e-300)) - gm * np.log(prior[v])).argmax(1)
            dec[f"MLP|{cfg} baseline + post-hoc prior_power({gm})"] = yh

    rows, pcs, stats = [], [], {}
    for lab, (P, rr, yy) in cells.items():
        r, pc = full_metrics(P, yy, rr)
        rows.append({"cell": lab, "n_rows": int(rr.sum()), **r})
        pc.insert(0, "cell", lab)
        pcs.append(pc)
        Pm = np.where(np.isnan(P), 1.0 / K, P)
        pt = Pm[np.arange(len(y)), y]
        stats[lab] = {"ll": BS.per_group_sum(np.where(rr, -np.log(np.maximum(pt, 1e-300)), 0.0), g, G),
                      "cnt": BS.per_group_sum(rr.astype(float), g, G),
                      "cm": BS.per_group_confusion(y[rr], Pm[rr].argmax(1), g[rr], G)}
        print(f"{lab:55s} NLL {r['strict_nll']:.5f} acc {r['accuracy']:.4f} mF1 {r['macro_f1']:.4f} bAcc {r['balanced_accuracy']:.4f}", flush=True)
    for lab, yh in dec.items():
        d = MX.prf(MX.confusion(y, yh, K))
        rows.append({"cell": lab, "n_rows": len(y), "accuracy": d["accuracy"], "macro_f1": d["macro_f1"],
                     "weighted_f1": d["weighted_f1"], "balanced_accuracy": d["balanced_accuracy"],
                     "n_classes_predicted": int((d["predicted"] > 0).sum()),
                     "argmax_share_pass_carry": float(np.isin(yh, [0, 1]).mean()), "note": "decision rule only; probabilities = baseline"})
        stats[lab] = {"cm": BS.per_group_confusion(y, yh, g, G), "cnt": np.bincount(g, minlength=G).astype(float)}
    # XGB (folds 0-1): post-hoc prior_power on the stored unweighted XGB, restricted to the same rows
    for gm in (0.5, 1.0):
        yh = np.empty(int(r01.sum()), int)
        sub = fold[r01]
        for v in (0, 1):
            m = sub == v
            yh[m] = (np.log(np.maximum(xg[r01][m], 1e-300)) - gm * np.log(prior[v])).argmax(1)
        lab = f"XGB|H5+S+T baseline + post-hoc prior_power({gm}), folds 0-1"
        d = MX.prf(MX.confusion(y[r01], yh, K))
        rows.append({"cell": lab, "n_rows": int(r01.sum()), "accuracy": d["accuracy"], "macro_f1": d["macro_f1"],
                     "weighted_f1": d["weighted_f1"], "balanced_accuracy": d["balanced_accuracy"],
                     "n_classes_predicted": int((d["predicted"] > 0).sum()),
                     "argmax_share_pass_carry": float(np.isin(yh, [0, 1]).mean()), "note": "decision rule only; probabilities = baseline"})
        stats[lab] = {"cm": BS.per_group_confusion(y[r01], yh, g[r01], G), "cnt": BS.per_group_sum(r01.astype(float), g, G)}
    pd.DataFrame(rows).to_csv(OUT / "pilot_metrics.csv", index=False)
    pd.concat(pcs).to_csv(OUT / "pilot_per_class.csv", index=False)

    def compare(a, b, what):
        sa, sb = stats[a], stats[b]
        rec = {"comparison": what, "reference": a, "candidate": b}
        if "ll" in sa and "ll" in sb:
            r = BS.pooled_mean_reps(sb["ll"], sb["cnt"], W) - BS.pooled_mean_reps(sa["ll"], sa["cnt"], W)
            rec["d_nll"] = sb["ll"].sum() / sb["cnt"].sum() - sa["ll"].sum() / sa["cnt"].sum()
            rec["d_nll_ci_low"], rec["d_nll_ci_high"] = BS.ci(r)
        for name, fn in (("macro_f1", BS.macro_f1_from_cm), ("balanced_accuracy", BS.balanced_accuracy_from_cm)):
            rr = fn(np.einsum("bg,gij->bij", W, sb["cm"])) - fn(np.einsum("bg,gij->bij", W, sa["cm"]))
            rec[f"d_{name}"] = fn(sb["cm"].sum(0)) - fn(sa["cm"].sum(0))
            rec[f"d_{name}_ci_low"], rec[f"d_{name}_ci_high"] = BS.ci(rr)
        acc = lambda s: np.einsum("bg,gii->b", W, s["cm"]) / (W @ s["cnt"])
        rec["d_accuracy"] = np.trace(sb["cm"].sum(0)) / sb["cnt"].sum() - np.trace(sa["cm"].sum(0)) / sa["cnt"].sum()
        rec["d_accuracy_ci_low"], rec["d_accuracy_ci_high"] = BS.ci(acc(sb) - acc(sa))
        return rec

    comps = []
    for cfg in ("H1", "H5", "H5+S+T"):
        base = f"MLP|{cfg} baseline (stored)"
        for arm in ("w0.5", "w1.0", "us0.5", "focal2", "wd0", "wd1e-3", "frac0.25", "frac0.5"):
            for suf in ("", " prior-corrected"):
                lab = f"MLP|{cfg} {arm}{suf}"
                if lab in stats:
                    comps.append(compare(base, lab, f"{arm}{suf} vs baseline"))
        for gm, arm in ((0.5, "w0.5"), (1.0, "w1.0")):
            ph = f"MLP|{cfg} baseline + post-hoc prior_power({gm})"
            comps.append(compare(base, ph, f"post-hoc prior_power({gm}) vs baseline (decision only)"))
            if f"MLP|{cfg} {arm}" in stats:
                comps.append(compare(ph, f"MLP|{cfg} {arm}", f"weighted training {arm} vs post-hoc prior_power({gm}) (decisions)"))
    abl = [("H5", "H5-noCur", "remove e_t from H5"), ("H5+S+T", "H5+S+T-noCur", "remove e_t from H5+S+T"),
           ("H5+S+T", "S+T5", "remove all event history from H5+S+T"), ("S+T5", "T5", "remove S from S+T (no history)"),
           ("H5-noCur", "H5+S+T-noCur", "add S+T to lags-only"), ("H5", "H5+S+T", "add S+T to H5 (FLAT path)")]
    for a, b, what in abl:
        comps.append(compare(f"MLP FLAT:{a}", f"MLP FLAT:{b}", what))
    for arm in ("w0.5", "w1.0"):
        for suf in ("", " prior-corrected"):
            lab = f"XGB|H5+S+T {arm}{suf}, folds 0-1"
            if lab in stats:
                comps.append(compare("XGB|H5+S+T baseline (stored), folds 0-1", lab, f"XGB {arm}{suf} vs baseline (folds 0-1)"))
    for gm, arm in ((0.5, "w0.5"), (1.0, "w1.0")):
        ph = f"XGB|H5+S+T baseline + post-hoc prior_power({gm}), folds 0-1"
        comps.append(compare("XGB|H5+S+T baseline (stored), folds 0-1", ph, f"XGB post-hoc prior_power({gm}) vs baseline (folds 0-1)"))
        lab = f"XGB|H5+S+T {arm}, folds 0-1"
        if lab in stats:
            comps.append(compare(ph, lab, f"XGB weighted training {arm} vs post-hoc prior_power({gm}) (decisions, folds 0-1)"))
    pd.DataFrame(comps).to_csv(OUT / "pilot_comparisons.csv", index=False)

    # proxy audit: recover the CURRENT class e_t from blocks without e_t
    prox = []
    hcur = np.zeros(len(y))
    for v in range(5):
        pi = np.bincount(cur[fold != v], minlength=K) / (fold != v).sum()
        hcur[fold == v] = -np.log(pi[cur[fold == v]])
    prox.append({"blocks": "none (training-fold frequency of e_t)", "nll_current": float(hcur.mean()),
                 "accuracy_current": float((cur == 0).mean()), "macro_f1_current": np.nan})
    for name in ("lags1-4", "S", "T5", "S+T5", "lags+S+T5"):
        P, _ = load_dir(PIL / "MLP/base" / f"PROXY-{name.replace('+', '_')}", man)
        r = MX.log_loss(P, cur)
        d = MX.prf(MX.confusion(cur, P.argmax(1), K))
        prox.append({"blocks": name, "nll_current": r["strict_nll"], "accuracy_current": d["accuracy"],
                     "macro_f1_current": d["macro_f1"],
                     "share_of_e_t_entropy_explained": 1 - r["strict_nll"] / float(hcur.mean())})
    pd.DataFrame(prox).to_csv(OUT / "pilot_proxy.csv", index=False)

    # learning curve and generalisation gap (MLP; unweighted fit / stop NLL at the restored epoch)
    lc = []
    for cfg in ("H5", "H5+S+T"):
        for arm in ("frac0.25", "frac0.5", "wd0", "wd1e-3"):
            lab = f"MLP|{cfg} {arm}"
            if lab not in metas_of:
                continue
            for m in metas_of[lab]:
                rows_v = fold == m["fold"]
                P = cells[lab][0]
                lc.append({"configuration": cfg, "arm": arm, "fold": m["fold"], "fit_rows": m["fit_rows"],
                           "fit_nll": m["fit_nll_unweighted"], "stop_nll": m["stop_nll_unweighted"],
                           "validation_nll": float(-np.log(P[rows_v][np.arange(rows_v.sum()), y[rows_v]]).mean()),
                           "best_epoch": m["best_epoch"]})
    for cfg, d in (("H5", PIL / "MLP/_gate/H5"), ("H5+S+T", PIL / "MLP/_gate/H5_S_T"), ("H1", PIL / "MLP/_gate/H1")):
        m = json.loads((d / "fold0/meta.json").read_text())
        p = np.load(d / "fold0/proba.npy")
        rv = fold == 0
        lc.append({"configuration": cfg, "arm": "base (gate, 100 % of fit matches)", "fold": 0, "fit_rows": m["fit_rows"],
                   "fit_nll": m["fit_nll_unweighted"], "stop_nll": m["stop_nll_unweighted"],
                   "validation_nll": float(-np.log(p[np.arange(rv.sum()), y[rv]]).mean()), "best_epoch": m["best_epoch"]})
    pd.DataFrame(lc).to_csv(OUT / "pilot_learning_curve.csv", index=False)


if __name__ == "__main__":
    main()
