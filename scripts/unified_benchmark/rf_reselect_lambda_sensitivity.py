"""Inner-CV-only sensitivity of the RF re-selection to the a-priori mixture weight lambda.

For each window and outer fold, the candidate with the smallest pooled inner log loss of
p' = (1 - lam) p + lam / K is recorded for lam in {1e-12, 1e-9, 1e-6, 1e-4, 1e-3, 1e-2}. Only the stored
inner true-class probabilities are used; no outer-fold data are read.
Output: tables/rf_reselect_lambda_sensitivity.csv.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import rf_reselect as R  # noqa: E402
from src.unified_benchmark.data import OUT_DIR  # noqa: E402
from src.unified_benchmark.registry import K  # noqa: E402

LAMS = [1e-12, 1e-9, 1e-6, 1e-4, 1e-3, 1e-2]


def main() -> None:
    cands = yaml.safe_load((ROOT / "configs/random_forest_h5_experiment7_v1.yaml").read_text())["random_forest"]["candidates"]
    recs = []
    for feat in ("H1", "H2", "H5"):
        for k in range(5):
            prim, inner, _ = R.inner_and_primary(feat, k, cands)
            for lam in LAMS:
                sc = []
                for c in cands:
                    ll = n = 0.0
                    for h in range(5):
                        if h == k:
                            continue
                        pt = inner[(c["name"], h)]
                        ll += float(-np.log((1 - lam) * pt + lam / K).sum())
                        n += len(pt)
                    sc.append(ll / n)
                best = int(np.argmin(sc))
                recs.append({"feature": feat, "fold_id": k, "lambda": lam, "primary_candidate": cands[prim]["name"],
                             "selected_candidate": cands[best]["name"], "inner_mixed_ll": sc[best]})
    d = pd.DataFrame(recs)
    d.to_csv(OUT_DIR / "tables/rf_reselect_lambda_sensitivity.csv", index=False)
    print(d.pivot_table(index=["feature", "fold_id"], columns="lambda", values="selected_candidate", aggfunc="first").to_string())


if __name__ == "__main__":
    main()
