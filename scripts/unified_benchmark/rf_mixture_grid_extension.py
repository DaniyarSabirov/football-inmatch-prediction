"""Grid-edge follow-up for the RF mixture remedies (uniform / prior mixture).

The inner CV of rf_remedies.py chose the smallest lambda of its grid (1e-6) in every fold.
Here lambda is extended down to 1e-12 using only the stored INNER true-class probabilities
(selection), and the corresponding OUTER results are reported as a descriptive sensitivity
table, never used for selection.
Output: tables/rf_mixture_grid_extension.csv
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/unified_benchmark"))

from rf_remedies import selection  # noqa: E402
from src.unified_benchmark.data import OUT_DIR, load_inputs  # noqa: E402
from src.unified_benchmark.registry import K  # noqa: E402

GRID = [1e-12, 1e-10, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2]


def main(features=("H5",)) -> None:
    rf = yaml.safe_load((ROOT / "configs/random_forest_h5_experiment7_v1.yaml").read_text())
    inp = load_inputs()
    y, mid = inp.rows.y, inp.rows.match_id
    rows = []
    for feat in features:
        for k in range(5):
            cand, ci, inner_pt, outer_p = selection(feat, k, rf)
            f = next(g for g in inp.folds if g.fold_id == k)
            va = np.isin(mid, f.validation_match_ids)
            tr = np.isin(mid, f.train_match_ids)
            pi_o = np.bincount(y[tr], minlength=K) / tr.sum()
            inner = [g for g in inp.folds if g.fold_id != k]
            pt_o = outer_p[np.arange(va.sum()), y[va]]
            for lam in GRID:
                for variant in ("mix_uniform", "mix_prior"):
                    ll, n, zeros = 0.0, 0, 0
                    for held in inner:
                        itr_m = [m for g in inner if g is not held for m in g.validation_match_ids]
                        itr, hv = np.isin(mid, itr_m), np.isin(mid, held.validation_match_ids)
                        pi = np.bincount(y[itr], minlength=K) / itr.sum()
                        pt = inner_pt[held.fold_id]
                        zeros += int((pt == 0).sum())
                        q = (1 - lam) * pt + lam * (1 / K if variant == "mix_uniform" else pi[y[hv]])
                        ll += float(-np.log(q).sum())
                        n += int(hv.sum())
                    qo = (1 - lam) * pt_o + lam * (1 / K if variant == "mix_uniform" else pi_o[y[va]])
                    rows.append({"feature": feat, "fold_id": k, "variant": variant, "lambda": lam,
                                 "pooled_inner_strict_nll": ll / n, "inner_rows_true_class_zero_unsmoothed": zeros,
                                 "outer_strict_nll_DESCRIPTIVE_ONLY": float(-np.log(qo).mean()),
                                 "outer_rows_true_class_zero_unsmoothed": int((pt_o == 0).sum())})
            print(feat, k, "done", flush=True)
    d = pd.DataFrame(rows)
    best = d.loc[d.groupby(["feature", "fold_id", "variant"])["pooled_inner_strict_nll"].idxmin()]
    d["inner_argmin"] = d.index.isin(best.index)
    d.to_csv(OUT_DIR / "tables/rf_mixture_grid_extension.csv", index=False)
    print(best[["feature", "fold_id", "variant", "lambda", "pooled_inner_strict_nll", "inner_rows_true_class_zero_unsmoothed"]].to_string())


if __name__ == "__main__":
    main(tuple(sys.argv[1:]) or ("H5",))
