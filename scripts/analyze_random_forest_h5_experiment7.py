"""Supplementary DESCRIPTIVE analysis of experiment 7 (RF-H5), evaluation only.

Under the canonical unclipped log loss, RF-H5's pooled loss is +inf (exact zero true-class
probabilities), so the canonical current-class decomposition and the canonical permutation
importance are infinite / undefined in the affected strata and folds. This script recomputes
them under the PRESPECIFIED clipped-sensitivity convention of the experiment (sklearn 1.9:
-log clip(p, eps, 1 - eps), eps = float64 machine epsilon; researcher decision 2026-11-26),
and profiles the rows whose observed class received probability 0.

Nothing is refitted; nothing feeds back into any choice. Inputs: the stored predictions and
the stored outer-forest checkpoints (read with allow_pickle=False). Output:
``<output_dir>/supplementary_analysis/`` with its own checksum file.

Usage:
    .venv/bin/python scripts/analyze_random_forest_h5_experiment7.py
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.sequence_models import random_forest_h5_experiment as rh  # noqa: E402
from src.sequence_models.canonical_task import CLASSES, K  # noqa: E402
from src.sequence_models.event_history import HistoryRows, position_label  # noqa: E402

CFG = yaml.safe_load((ROOT / "configs/random_forest_h5_experiment7_v1.yaml").read_text())
RES = ROOT / CFG["output_dir"]
OUT = RES / "supplementary_analysis"
ART = ROOT / CFG["artefact_dir"]
NAME = "RF-H5"
REFS = ["XGB-H5", "LSTM-H5", "MLP-H5", "MLR-H5", "markov2"]


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    OUT.mkdir(exist_ok=True)
    table = pd.read_parquet(ROOT / "data/interim/canonical_task/actions15_360current_v1/observations.parquet")
    tb = table[table["tier"] == "tier_b"].reset_index(drop=True)
    rows = HistoryRows.from_table(tb)
    y, ids = rows.y, rows.ctx
    pred = {"RF": pd.read_parquet(ART / "oof_predictions_rf_h5.parquet")}
    if not (np.array_equal(pred["RF"]["event_id"].to_numpy(), rows.event_id) and np.array_equal(pred["RF"]["y"].to_numpy(), y)):
        raise SystemExit("prediction rows not aligned")
    proba = {NAME: pred["RF"][[f"{NAME}__p{c}" for c in range(K)]].to_numpy()}
    fold = pred["RF"]["fold_id"].to_numpy()
    for key, models in (("experiment5_predictions", ["XGB-H5", "markov2"]), ("experiment6a_predictions", ["MLR-H5"]),
                        ("experiment6b_predictions", ["MLP-H5"]), ("experiment6c_predictions", ["LSTM-H5"])):
        o = pd.read_parquet(ROOT / CFG[key])
        if not np.array_equal(o["event_id"].to_numpy(), rows.event_id):
            raise SystemExit(f"{key} not aligned")
        for m in models:
            proba[m] = o[[f"{m}__p{c}" for c in range(K)]].to_numpy()
    n = len(y)
    loss = {m: rh.clipped_nll_rows(p[np.arange(n), y]) for m, p in proba.items()}

    # (1) clipped decomposition by CURRENT class: Delta = sum_c (N_c / N) mean_c(delta)
    dec = []
    for r in REFS:
        d = loss[NAME] - loss[r]
        for c in range(K):
            s = ids[:, 4] == c
            dec.append({"reference": r, "current_class": CLASSES[c], "n_rows": int(s.sum()), "share_of_rows": float(s.mean()),
                        "mean_difference": float(d[s].mean()), "contribution": float(d[s].sum() / n),
                        "share_of_total_difference": float(d[s].sum() / d.sum()),
                        "rf_log_loss": float(loss[NAME][s].mean()), "reference_log_loss": float(loss[r][s].mean())})
        assert abs(sum(x["contribution"] for x in dec if x["reference"] == r) - d.mean()) < 1e-12
    dec = pd.DataFrame(dec)
    dec.to_csv(OUT / "decomposition_by_current_class_clipped_sensitivity.csv", index=False)

    # (2) rows whose observed class has probability exactly 0 (all three seeds)
    zr = []
    for col, label in ((NAME, "primary"), ("RF-H5_seed1", "seed1"), ("RF-H5_seed2", "seed2")):
        p = pred["RF"][[f"{col}__p{c}" for c in range(K)]].to_numpy()
        for i in np.flatnonzero(p[np.arange(n), y] == 0):
            zr.append({"forest": label, "row": int(i), "event_id": rows.event_id[i], "match_id": int(rows.match_id[i]),
                       "fold_id": int(fold[i]), "seq_pos": int(rows.seq_pos[i]),
                       **{f"{position_label(4 - j)}": ("<START>" if ids[i, j] == 15 else CLASSES[ids[i, j]]) for j in range(5)},
                       "observed_target": CLASSES[y[i]], "rf_argmax": CLASSES[int(p[i].argmax())], "rf_p_max": float(p[i].max()),
                       "n_rows_same_history_all_folds": int((ids == ids[i]).all(axis=1).sum()),
                       "n_same_history_and_target_all_folds": int(((ids == ids[i]).all(axis=1) & (y == y[i])).sum()),
                       **{f"p_observed_{m}": float(proba[m][i, y[i]]) for m in REFS}})
    pd.DataFrame(zr).to_csv(OUT / "true_class_zero_rows.csv", index=False)

    # (3) permutation importance, same protocol as xgboost_experiment.permutation_importance
    #     (seed 11, 10 repeats, whole categorical position blocks), clipped loss
    rng = np.random.default_rng(int(CFG["evaluation"]["permutation_seed"]))
    groups = {position_label(4 - j): [j] for j in range(5)}
    groups["E_{t-4..t-1} (all history)"] = [0, 1, 2, 3]
    groups["E_{t-4..t-2} (beyond Markov-2 context)"] = [0, 1, 2]
    perm = []
    for f in range(5):
        path = next((ROOT / CFG["checkpoint_dir"] / f"fold{f}").glob(f"f{f}_outer_*_r0.done.npz"))
        with np.load(path, allow_pickle=False) as z:
            fa = rh.ForestArrays.from_arrays(z, "forest__")
        va = fold == f
        x, yy = ids[va], y[va]
        base = fa.predict_proba_ids(x)
        if not np.array_equal(base, proba[NAME][va]):
            raise SystemExit(f"fold {f}: stored forest does not reproduce the stored predictions")
        bl = rh.clipped_nll_rows(base[np.arange(len(yy)), yy]).mean()
        for g, cols in groups.items():
            dl = []
            for _ in range(int(CFG["evaluation"]["permutation_repeats"])):
                xp = x.copy()
                xp[:, cols] = x[rng.permutation(len(x))][:, cols]
                pp = fa.predict_proba_ids(xp)
                dl.append(rh.clipped_nll_rows(pp[np.arange(len(yy)), yy]).mean() - bl)
            perm.append({"fold_id": f, "position": g, "base_log_loss_clipped": float(bl), "log_loss_increase_mean": float(np.mean(dl)),
                         "log_loss_increase_sd": float(np.std(dl, ddof=1))})
        print(f"fold {f} done", flush=True)
    pd.DataFrame(perm).to_csv(OUT / "permutation_importance_rf_h5_clipped_sensitivity.csv", index=False)

    files = {p.name: sha(p) for p in sorted(OUT.glob("*.csv"))}
    (OUT / "checksums.json").write_text(json.dumps({"note": "descriptive supplementary analysis (clipped sensitivity); "
                                                            "written after checksums.json / checksums_supplementary.json",
                                                    "script_sha256": sha(Path(__file__)), "files": files}, indent=1))
    print(dec[dec.current_class.isin(["Pressure", "Pass", "Carry", "Ball Recovery", "Shot", "Duel", "Interception", "Goal Keeper"])]
          .round(5).to_string())
    print(pd.DataFrame(zr).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
