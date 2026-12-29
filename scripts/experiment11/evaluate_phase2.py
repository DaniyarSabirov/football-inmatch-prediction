"""Experiment 11 phase 2: evaluation of F2 (RF temporal), F3 (Markov smoothing) and F4 (NB ablation).

Every new cell is loaded with exact coverage checks (all 690,147 rows once, per-fold rows = manifest folds, valid
probabilities) and scored with the independent metric module. Matched comparisons (same rows, folds and protocol
except the one tested change) use the paired match-level bootstrap (304 matches, B = 1000, seed 7).
Outputs: results/.../phase2/{phase2_metrics.csv, phase2_per_class.csv, phase2_comparisons.csv, f3_selected.csv,
f4_selected.csv}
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

OUT = ROOT / "results/experiment11_audit_behaviour_imbalance_2026-12-28/phase2"
# --v2 (consolidation 2026-12-29): F4 V1-V3 from the float64 re-run (f4_nb_f64) + NB-joint; outputs to phase2_v2/
V2 = "--v2" in sys.argv
if V2:
    OUT = ROOT / "results/experiment11_audit_behaviour_imbalance_2026-12-28/phase2_v2"
I11 = ROOT / "data/interim/experiment11"
K = 15


def load_npy_dir(d: Path, man) -> np.ndarray:
    fold = man["fold_id"].to_numpy()
    P = np.full((len(fold), K), np.nan)
    for k in range(5):
        r, p = np.load(d / f"fold{k}" / "row_id.npy"), np.load(d / f"fold{k}" / "proba.npy").astype(np.float64)
        if not np.array_equal(np.sort(r), np.flatnonzero(fold == k)):
            raise PR.AlignmentError(f"{d} fold {k}: rows")
        P[r] = p / p.sum(1, keepdims=True)
    if np.isnan(P).any() or (P < 0).any():
        raise PR.AlignmentError(f"{d}: coverage / validity")
    return P


def load_npz_dir(d: Path, man) -> np.ndarray:
    fold = man["fold_id"].to_numpy()
    P = np.full((len(fold), K), np.nan)
    for k in range(5):
        z = np.load(d / f"fold{k}.npz")
        r, p = z["row_id"], z["proba"].astype(np.float64)
        if not np.array_equal(np.sort(r), np.flatnonzero(fold == k)):
            raise PR.AlignmentError(f"{d} fold {k}: rows")
        P[r] = p / p.sum(1, keepdims=True)
    if np.isnan(P).any():
        raise PR.AlignmentError(f"{d}: coverage")
    return P


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    man = PR.load_manifest()
    y = man["target_class_id"].to_numpy()
    g, G = BS.group_index(man["match_id"].to_numpy())
    W = BS.draws(G)
    cnt = np.bincount(g, minlength=G).astype(float)
    disc = {(c.source, c.family, c.config): c for c in PR.discover()}
    cells: dict[str, callable] = {}
    # stored baselines
    for w in (1, 2, 5):
        cells[f"MARKOV|H{w} (stored, hard a, n_min 20)"] = ("stored", ("unified", "MARKOV", f"H{w}"))
        cells[f"SMARKOV|H{w}+S-DISC-ZP (stored)"] = ("stored", ("exp9", "SMARKOV", f"H{w}+S-DISC-ZP"))
        cells[f"T-MARKOV|H{w}+T-DISC (stored)"] = ("stored", ("exp10", "T-MARKOV", f"H{w}+T"))
        cells[f"ST-MARKOV|H{w}+S-DISC-ZP+T-DISC (exp11 pilot, hard)"] = ("npydir", I11 / f"pilot/ST-MARKOV/H{w}_S-DISC-ZP_T-DISC")
        for v in ("RF-orig", "RF-mix"):
            cells[f"{v}|H{w} (stored)"] = ("stored", ("exp9", v, f"H{w}"))
            cells[f"{v}|H{w}+S (stored)"] = ("stored", ("exp9", v, f"H{w}+S-GEO"))
            for cfg in (f"H{w}+T", f"H{w}+S+T"):
                cells[f"{v}|{cfg} (F2)"] = ("npydir", I11 / f"f2_rf/{v}/{cfg.replace('+', '_')}")
    for fam, lab in (("MARKOV", "MARKOV|H{w}"), ("SMARKOV", "SMARKOV|H{w}+S-DISC-ZP"), ("T-MARKOV", "T-MARKOV|H{w}+T-DISC"),
                     ("ST-MARKOV", "ST-MARKOV|H{w}+S-DISC-ZP+T-DISC")):
        for m in ("hd", "ad", "hard"):
            for w in (1, 2, 5):
                cells[f"{lab.format(w=w)} (F3 {m})"] = ("npzdir", I11 / f"f3_markov/{fam}/{m}/H{w}")
    cells["NB|H1 (stored)"] = ("stored", ("unified", "NB", "H1"))
    cells["NB|H5 (stored)"] = ("stored", ("unified", "NB", "H5"))
    for v in ("HNB-hist", "HNB-hist-T", "HNB-gauss", "HNB-gauss-T"):
        cells[f"{v}|H5+S (stored, 40 columns)"] = ("stored", ("exp9", v, "H5+S-GEO"))
    f4root = "f4_nb_f64" if V2 else "f4_nb"
    for var in ("V1", "V2", "V3"):
        for t in ("hist", "hist-T", "gauss", "gauss-T"):
            cells[f"HNB-{t}|H5+S {var} (F4)"] = ("npydir", I11 / f"{f4root}/{var}-{t}/H5_S-GEO")
    if V2:
        for t in ("", "-T"):
            cells[f"HNB-hist{t}|H5+S NB-joint eta_H x eta_S (F4)"] = ("npydir", I11 / f"f4_nb_f64/NB-joint{t}/H5_S-GEO")
    for t in ("", "-T"):
        cells[f"HNB-hist{t}|H5+S V4ext block eta (F4)"] = ("npydir", I11 / f"f4_nb/V4ext{t}/H5_S-GEO")
        cells[f"HNB-hist{t}|H5+S V4 block eta (F4)"] = ("npydir", I11 / f"f4_nb/V4{t}/H5_S-GEO")
        cells[f"NB{t}|H5 history eta (F4)"] = ("npydir", I11 / f"f4_nb/NB-eta{t}/H5")

    stats, rows, pcs = {}, [], []
    for lab, (kind, ref) in cells.items():
        try:
            if kind == "stored":
                P = PR.load(disc[ref], man)[0]
            elif kind == "npydir":
                P = load_npy_dir(ref, man)
            else:
                P = load_npz_dir(ref, man)
        except (FileNotFoundError, KeyError, PR.AlignmentError) as exc:
            rows.append({"cell": lab, "status": f"not available: {type(exc).__name__}"})
            continue
        ll = MX.log_loss(P, y)
        f64_note = None
        if kind == "npydir" and "f4_nb/" in str(ref) and "gauss" in str(ref):   # float32 legacy only (v1)
            # float32 storage underflows Gaussian-NB probabilities < ~1e-45 to 0 (experiment-11 storage defect,
            # decision log #23): the strict NLL is taken from the float64 values recorded per fold before the cast
            ms = [json.loads((ref / f"fold{k}" / "meta.json").read_text()) for k in range(5)]
            nk = np.array([(man["fold_id"].to_numpy() == k).sum() for k in range(5)], float)
            v = np.array([m["outer_strict_nll_float64"] for m in ms])
            ll = {**ll, "strict_nll": float((nk * v).sum() / nk.sum()), "n_true_class_zero": 0}
            f64_note = "strict NLL from float64 fold metadata (float32 storage underflow); no bootstrap CI"
        cm = MX.confusion(y, P.argmax(1), K)
        d = MX.prf(cm)
        ap = [MX.average_precision(P[:, c], y == c) for c in range(K)]
        conf = P.max(1)
        rows.append({"cell": lab, "status": "ok", **ll, "brier": MX.brier(P, y)["brier"], "accuracy": d["accuracy"],
                     "macro_f1": d["macro_f1"], "weighted_f1": d["weighted_f1"], "balanced_accuracy": d["balanced_accuracy"],
                     "macro_ap": float(np.nanmean(ap)), "ece_top15_right": MX.ece_top_label(P, y),
                     "mean_classwise_ece": float(MX.classwise_ece(P, y).mean()), "n_classes_predicted": int((d["predicted"] > 0).sum()),
                     "share_rows_wrong_conf_ge_0.8": float(((conf >= 0.8) & (P.argmax(1) != y)).mean()),
                     "mean_max_probability": float(conf.mean()), "note": f64_note})
        pcs.append(pd.DataFrame({"cell": lab, "class": PR.CLASSES, "support": d["support"], "precision": d["precision"],
                                 "recall": d["recall"], "f1": d["f1"], "ap": ap, "nll_given_true": MX.per_class_nll(P, y),
                                 "mean_prob": P.mean(0), "classwise_ece": MX.classwise_ece(P, y)}))
        pt = P[np.arange(len(y)), y]
        stats[lab] = {"ll": BS.per_group_sum(-np.log(np.maximum(pt, 1e-300)), g, G), "zero": int((pt == 0).sum()) if f64_note is None else -1,
                      "cm": BS.per_group_confusion(y, P.argmax(1), g, G)}
        print(f"{lab:60s} NLL {ll['strict_nll']:.5f} mF1 {d['macro_f1']:.4f}", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "phase2_metrics.csv", index=False)
    if pcs:
        pd.concat(pcs).to_csv(OUT / "phase2_per_class.csv", index=False)

    def cmp(a, b, what):
        if a not in stats or b not in stats:
            return {"comparison": what, "reference": a, "candidate": b, "status": "missing"}
        sa, sb = stats[a], stats[b]
        rec = {"comparison": what, "reference": a, "candidate": b, "status": "ok"}
        if sa["zero"] == -1 or sb["zero"] == -1:
            rec["d_nll"] = np.nan
            rec["note"] = "Gaussian-NB float32 storage underflow: NLL difference from float64 fold metadata only (no CI)"
        elif sa["zero"] == 0 and sb["zero"] == 0:
            r = BS.pooled_mean_reps(sb["ll"], cnt, W) - BS.pooled_mean_reps(sa["ll"], cnt, W)
            rec["d_nll"] = (sb["ll"].sum() - sa["ll"].sum()) / cnt.sum()
            rec["d_nll_ci_low"], rec["d_nll_ci_high"] = BS.ci(r)
            rec["share_matches_improved"] = float(((sb["ll"] - sa["ll"]) < 0).mean())
        else:
            rec["d_nll"] = np.nan
            rec["note"] = f"strict NLL infinite (zero rows: reference {sa['zero']}, candidate {sb['zero']})"
        for nm, fn in (("macro_f1", BS.macro_f1_from_cm), ("balanced_accuracy", BS.balanced_accuracy_from_cm)):
            rr = fn(np.einsum("bg,gij->bij", W, sb["cm"])) - fn(np.einsum("bg,gij->bij", W, sa["cm"]))
            rec[f"d_{nm}"] = fn(sb["cm"].sum(0)) - fn(sa["cm"].sum(0))
            rec[f"d_{nm}_ci_low"], rec[f"d_{nm}_ci_high"] = BS.ci(rr)
        rec["d_accuracy"] = (np.trace(sb["cm"].sum(0)) - np.trace(sa["cm"].sum(0))) / cnt.sum()
        return rec

    comps = []
    for w in (1, 2, 5):
        for v in ("RF-orig", "RF-mix"):
            comps += [cmp(f"{v}|H{w} (stored)", f"{v}|H{w}+T (F2)", "F2 temporal (T_w)"),
                      cmp(f"{v}|H{w}+S (stored)", f"{v}|H{w}+S+T (F2)", "F2 temporal given S"),
                      cmp(f"{v}|H{w}+T (F2)", f"{v}|H{w}+S+T (F2)", "F2 spatial given T")]
        for base, lab in ((f"MARKOV|H{w} (stored, hard a, n_min 20)", f"MARKOV|H{w}"), (f"SMARKOV|H{w}+S-DISC-ZP (stored)", f"SMARKOV|H{w}+S-DISC-ZP"),
                          (f"T-MARKOV|H{w}+T-DISC (stored)", f"T-MARKOV|H{w}+T-DISC"),
                          (f"ST-MARKOV|H{w}+S-DISC-ZP+T-DISC (exp11 pilot, hard)", f"ST-MARKOV|H{w}+S-DISC-ZP+T-DISC")):
            for m in ("hd", "ad", "hard"):
                comps.append(cmp(base, f"{lab} (F3 {m})", f"F3 smoothing {m} vs stored"))
    for lab in ("MARKOV|H{w}", "SMARKOV|H{w}+S-DISC-ZP", "T-MARKOV|H{w}+T-DISC", "ST-MARKOV|H{w}+S-DISC-ZP+T-DISC"):
        for m in ("hd", "ad", "hard"):
            comps.append(cmp(f"{lab.format(w=2)} (F3 {m})", f"{lab.format(w=5)} (F3 {m})", f"F3 history H2 -> H5 under {m}"))
            comps.append(cmp(f"{lab.format(w=1)} (F3 {m})", f"{lab.format(w=5)} (F3 {m})", f"F3 history H1 -> H5 under {m}"))
    for t in ("hist", "hist-T", "gauss", "gauss-T"):
        for var in ("V1", "V2", "V3"):
            comps.append(cmp(f"HNB-{t}|H5+S (stored, 40 columns)", f"HNB-{t}|H5+S {var} (F4)", f"F4 de-duplication {var} ({t})"))
    for t in ("", "-T"):
        comps.append(cmp(f"HNB-hist{t}|H5+S (stored, 40 columns)", f"HNB-hist{t}|H5+S V4 block eta (F4)", f"F4 spatial block exponent{t}"))
        comps.append(cmp(f"HNB-hist{t}|H5+S (stored, 40 columns)", f"HNB-hist{t}|H5+S V4ext block eta (F4)", f"F4 spatial block exponent{t} (extended grid)"))
        comps.append(cmp(f"NB{t}|H5 history eta (F4)" if t else "NB|H5 (stored)", f"HNB-hist{t}|H5+S V4ext block eta (F4)", f"F4 spatial evidence at weight eta{t}: H5 -> H5+S"))
        comps.append(cmp("NB|H5 (stored)", f"NB{t}|H5 history eta (F4)", f"F4 history exponent{t}"))
        comps.append(cmp("NB|H1 (stored)", f"NB{t}|H5 history eta (F4)", f"F4 history exponent{t}: H5 vs H1"))
        if V2:
            j = f"HNB-hist{t}|H5+S NB-joint eta_H x eta_S (F4)"
            comps.append(cmp(f"NB{t}|H5 history eta (F4)", j, f"F4 joint weighting{t}: spatial added at jointly tuned exponents"))
            comps.append(cmp(f"HNB-hist{t}|H5+S (stored, 40 columns)", j, f"F4 joint weighting{t} vs stored HNB"))
            comps.append(cmp("NB|H1 (stored)", j, f"F4 joint weighting{t} vs NB|H1"))
    pd.DataFrame(comps).to_csv(OUT / "phase2_comparisons.csv", index=False)
    # selected parameters
    sel = []
    for p in sorted((I11 / "f3_markov").rglob("fold*.json")):
        m = json.loads(p.read_text())
        sel.append({k: m[k] for k in ("family", "method", "window", "fold", "selected", "at_grid_edge", "outer_strict_nll_float64")})
    pd.DataFrame(sel).to_csv(OUT / "f3_selected.csv", index=False)
    sel = []
    for p in sorted((I11 / "f4_nb").rglob("meta.json")):
        m = json.loads(p.read_text())
        sel.append({"variant": p.parts[-4] if False else p.parent.parent.parent.name, "fold": m.get("fold"),
                    "alpha": m.get("selected_alpha", m.get("alpha")), "eta": m.get("eta"), "temperature": m.get("temperature"),
                    "n_spatial_columns": m.get("n_spatial_columns"), "outer_strict_nll_float64": m.get("outer_strict_nll_float64")})
    pd.DataFrame(sel).to_csv(OUT / "f4_selected.csv", index=False)


if __name__ == "__main__":
    main()
