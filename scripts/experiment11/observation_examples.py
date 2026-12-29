"""Experiment 11, Task 7.4: deterministic observation-level examples from the stored OOF predictions.

Reference model: XGB (experiment 8 / 10 theta_A) on H1, H5, H5+S-GEO and H5+S+T (same rows, same folds).
Selection rules (all deterministic; ties broken by the smaller row_id); the display model is XGB|H5+S+T unless
the category compares configurations:
  C1 correct_frequent       per class in {Pass, Carry, Pressure}: correct rows, the row with median p_true
  C2 correct_infrequent     per other class with >= 1 correct row: the median-p_true correct row
  C3 wrong_pass_carry       argmax in {Pass, Carry}, y not in {Pass, Carry}: for the 5 most frequent true classes
                            of such errors, the median-NLL row
  C4 wrong_other            argmax not in {Pass, Carry}, wrong: the 3 most frequent (pred, true) pairs, median-NLL row
  C5 confident_wrong        max p >= 0.9 and wrong: the 3 most confident rows and the median-confidence row
  C6 low_margin_wrong       wrong with p(1) - p(2) < 0.02: the median-NLL row and the row at the 90th NLL percentile
  C7 history  (H1 vs H5)    d = NLL(H1) - NLL(H5): rows nearest to the 0.1 %, 50 % and 99.9 % quantiles of d
  C8 spatial  (H5 vs H5+S)  d = NLL(H5) - NLL(H5+S-GEO): same quantiles
  C9 temporal (H5+S vs H5+S+T) d = NLL(H5+S-GEO) - NLL(H5+S+T): same quantiles
Each example records ids, the current event, the 4 earlier canonical events, actual and predicted next event, the
full 15-class distribution of every compared configuration, NLL, and selected S-GEO / T values.
Outputs: results/.../behaviour/observation_examples.{csv,md}, observation_example_category_sizes.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.experiment11 import predictions as PR  # noqa: E402

OUT = ROOT / "results/experiment11_audit_behaviour_imbalance_2026-12-28/behaviour"
C = PR.CLASSES + ["<START>"]
CFG = {"H1": ("exp8", "XGB", "H1"), "H5": ("exp8", "XGB", "H5"), "H5+S": ("exp8", "XGB", "H5+S-GEO"),
       "H5+S+T": ("exp10", "XGB", "H5+S+T")}
SFEAT = ["actor_x", "actor_y", "actor_distance_to_goal", "nearest_opponent_distance", "opponents_within_5m",
         "teammates_within_5m", "visible_opponent_count", "visible_teammate_count"]
TFEAT = ["t_tau_s", "t_gap_lag1_s", "t_gap_lag2_s", "t_in_stoppage"]


def median_row(idx: np.ndarray, val: np.ndarray) -> int:
    order = np.lexsort((idx, val))
    return int(idx[order[(len(order) - 1) // 2]])


def nearest_quantile_row(d: np.ndarray, q: float) -> int:
    t = np.quantile(d, q)
    dist = np.abs(d - t)
    cand = np.flatnonzero(dist == dist.min())
    return int(cand.min())


def main():
    man = PR.load_manifest()
    y = man["target_class_id"].to_numpy()
    n = len(y)
    cells = {(c.source, c.family, c.config): c for c in PR.discover()}
    P = {k: PR.load(cells[v], man)[0] for k, v in CFG.items()}
    nll = {k: -np.log(p[np.arange(n), y]) for k, p in P.items()}
    feats_s = pd.read_parquet(ROOT / "data/interim/spatial_features_experiment8/spatial_features.parquet", columns=["row_id", *SFEAT])
    feats_t = pd.read_parquet(ROOT / "data/interim/temporal_experiment10/temporal_features.parquet", columns=["row_id", "period", *TFEAT])
    assert np.array_equal(feats_s["row_id"].to_numpy(), np.arange(n)) and np.array_equal(feats_t["row_id"].to_numpy(), np.arange(n))
    D = P["H5+S+T"]
    yhat = D.argmax(1)
    srt = np.sort(D, 1)
    conf, margin = srt[:, -1], srt[:, -1] - srt[:, -2]
    pt = D[np.arange(n), y]
    picks, sizes = [], []

    def add(cat, rid, note, compare=("H5+S+T",)):
        picks.append((cat, int(rid), note, compare))

    for c in (0, 1, 8):
        idx = np.flatnonzero((yhat == y) & (y == c))
        sizes.append({"category": f"C1 correct_frequent {C[c]}", "n_rows": len(idx)})
        add("C1 correct_frequent", median_row(idx, pt[idx]), f"median p_true among {len(idx)} correct {C[c]} rows")
    for c in range(15):
        if c in (0, 1, 8):
            continue
        idx = np.flatnonzero((yhat == y) & (y == c))
        sizes.append({"category": f"C2 correct_infrequent {C[c]}", "n_rows": len(idx)})
        if len(idx):
            add("C2 correct_infrequent", median_row(idx, pt[idx]), f"median p_true among {len(idx)} correct {C[c]} rows")
    m3 = np.isin(yhat, [0, 1]) & ~np.isin(y, [0, 1])
    sizes.append({"category": "C3 wrong_pass_carry (all)", "n_rows": int(m3.sum())})
    for c in pd.Series(y[m3]).value_counts().index[:5]:
        idx = np.flatnonzero(m3 & (y == c))
        add("C3 wrong_pass_carry", median_row(idx, nll["H5+S+T"][idx]), f"true {C[c]}: median NLL among {len(idx)} rows")
    m4 = ~np.isin(yhat, [0, 1]) & (yhat != y)
    sizes.append({"category": "C4 wrong_other (all)", "n_rows": int(m4.sum())})
    pairs = pd.Series(list(zip(yhat[m4], y[m4]))).value_counts().index[:3]
    for a, b in pairs:
        idx = np.flatnonzero(m4 & (yhat == a) & (y == b))
        add("C4 wrong_other", median_row(idx, nll["H5+S+T"][idx]), f"pred {C[a]} / true {C[b]}: median NLL among {len(idx)}")
    m5 = (conf >= 0.9) & (yhat != y)
    sizes.append({"category": "C5 confident_wrong (max p >= 0.9)", "n_rows": int(m5.sum())})
    idx = np.flatnonzero(m5)
    order = idx[np.lexsort((idx, -conf[idx]))]
    for rid in order[:3]:
        add("C5 confident_wrong", rid, f"top confidence among {len(idx)} rows")
    add("C5 confident_wrong", median_row(idx, conf[idx]), "median confidence")
    m6 = (margin < 0.02) & (yhat != y)
    sizes.append({"category": "C6 low_margin_wrong (margin < 0.02)", "n_rows": int(m6.sum())})
    idx = np.flatnonzero(m6)
    add("C6 low_margin_wrong", median_row(idx, nll["H5+S+T"][idx]), f"median NLL among {len(idx)}")
    q90 = np.quantile(nll["H5+S+T"][idx], 0.9)
    add("C6 low_margin_wrong", int(idx[np.argmin(np.abs(nll["H5+S+T"][idx] - q90))]), "NLL nearest the 90th percentile")
    for cat, a, b in (("C7 history (H1 -> H5)", "H1", "H5"), ("C8 spatial (H5 -> H5+S)", "H5", "H5+S"),
                      ("C9 temporal (H5+S -> H5+S+T)", "H5+S", "H5+S+T")):
        d = nll[a] - nll[b]
        sizes.append({"category": f"{cat}: share of rows improved (d > 0)", "n_rows": int((d > 0).sum()), "share": float((d > 0).mean())})
        for q, what in ((0.999, "large improvement (99.9 % quantile of d)"), (0.5, "median d"), (0.001, "large deterioration (0.1 % quantile of d)")):
            add(cat, nearest_quantile_row(d, q), f"{what}; d = {np.quantile(d, q):+.3f} nats", (a, b))

    rec = []
    H = man[["e_tm4", "e_tm3", "e_tm2", "e_tm1"]].to_numpy()
    for cat, rid, note, compare in picks:
        r = man.iloc[rid]
        base = {"category": cat, "selection_rule": note, "row_id": rid, "match_id": int(r.match_id),
                "period": int(r.period), "current_event_id": r.current_event_id, "current_index": int(r.current_index),
                "history_oldest_first": " > ".join(C[h] for h in H[rid]), "current_event": r.current_class,
                "actual_next": r.target_class, "fold": int(r.fold_id),
                **{f"S:{k}": feats_s.at[rid, k] for k in SFEAT}, **{f"T:{k}": feats_t.at[rid, k] for k in TFEAT}}
        for cfg in compare:
            p = P[cfg][rid]
            rec.append({**base, "configuration": f"XGB|{cfg}", "predicted_next": C[int(p.argmax())],
                        "p_actual": float(p[r.target_class_id]), "nll": float(nll[cfg][rid]),
                        "p_max": float(p.max()), **{f"p:{C[c]}": float(p[c]) for c in range(15)}})
    ex = pd.DataFrame(rec)
    ex.to_csv(OUT / "observation_examples.csv", index=False)
    pd.DataFrame(sizes).to_csv(OUT / "observation_example_category_sizes.csv", index=False)
    lines = ["# Observation-level examples (deterministic selection; see the script docstring for the rules)", ""]
    for (cat, rid), g in ex.groupby(["category", "row_id"], sort=False):
        r = g.iloc[0]
        lines.append(f"### {cat} - row {rid} ({r.selection_rule})")
        lines.append(f"match {r.match_id}, period {r.period}, event `{r.current_event_id}` (index {r.current_index}), fold {r.fold}")
        lines.append(f"- history (oldest first): {r.history_oldest_first} > **{r.current_event}** -> actual next **{r.actual_next}**")
        lines.append("- S-GEO: " + ", ".join(f"{k[2:]}={r[k]:.2f}" if pd.notna(r[k]) else f"{k[2:]}=NaN" for k in g.columns if k.startswith("S:")))
        lines.append("- T: " + ", ".join(f"{k[2:]}={r[k]:.2f}" if pd.notna(r[k]) else f"{k[2:]}=NaN" for k in g.columns if k.startswith("T:")))
        for _, rr in g.iterrows():
            top = sorted(((rr[f"p:{C[c]}"], C[c]) for c in range(15)), reverse=True)
            dist = ", ".join(f"{nm} {pp:.3f}" for pp, nm in top)
            lines.append(f"- {rr.configuration}: predicted **{rr.predicted_next}**, p(actual) = {rr.p_actual:.4f}, NLL = {rr.nll:.3f}; full distribution: {dist}")
        lines.append("")
    (OUT / "observation_examples.md").write_text("\n".join(lines))
    print(pd.DataFrame(sizes).to_string())


if __name__ == "__main__":
    main()
