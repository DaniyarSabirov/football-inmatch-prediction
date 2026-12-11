"""Calibration diagnostics of every primary configuration (descriptive; no recalibration is fitted).

For each configuration: mean top-label confidence vs accuracy (over-/under-confidence), top-label
expected calibration error with 15 equal-width bins (ECE), and the class-wise reliability of the
Shot probability (10 equal-width bins).
Outputs: tables/calibration_summary.csv, tables/reliability_shot.csv.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/unified_benchmark"))

from evaluate_all import CONFIGS, load_manifest, load_proba  # noqa: E402
from src.unified_benchmark.data import OUT_DIR  # noqa: E402
from src.unified_benchmark.registry import SHOT  # noqa: E402


def ece_top(p: np.ndarray, y: np.ndarray, bins: int = 15) -> float:
    conf = p.max(1)
    hit = (p.argmax(1) == y).astype(float)
    b = np.minimum((conf * bins).astype(int), bins - 1)
    n = np.bincount(b, minlength=bins)
    sc = np.bincount(b, weights=conf, minlength=bins)
    sh = np.bincount(b, weights=hit, minlength=bins)
    return float(np.abs(sc - sh).sum() / len(y))


def main() -> None:
    man = load_manifest()
    y = man["target_class_id"].to_numpy()
    out, rel = [], []
    for c in CONFIGS:
        if not c[8]:
            continue
        p = load_proba(c, man)
        if p is None:
            continue
        conf = p.max(1)
        out.append({"config_id": c[0], "mean_top_confidence": float(conf.mean()), "accuracy": float((p.argmax(1) == y).mean()),
                    "overconfidence": float(conf.mean() - (p.argmax(1) == y).mean()), "ece_top_label_15bins": ece_top(p, y),
                    "mean_entropy_nats": float(-(np.where(p > 0, p * np.log(np.where(p > 0, p, 1)), 0)).sum(1).mean()),
                    "mean_p_shot": float(p[:, SHOT].mean()), "shot_prevalence": float((y == SHOT).mean())})
        s = p[:, SHOT]
        b = np.minimum((s * 10).astype(int), 9)
        for k in range(10):
            m = b == k
            if m.any():
                rel.append({"config_id": c[0], "bin": k, "bin_low": k / 10, "bin_high": (k + 1) / 10, "n_rows": int(m.sum()),
                            "mean_predicted_shot": float(s[m].mean()), "observed_shot_rate": float((y[m] == SHOT).mean())})
        print(out[-1], flush=True)
        del p
    pd.DataFrame(out).to_csv(OUT_DIR / "tables/calibration_summary.csv", index=False)
    pd.DataFrame(rel).to_csv(OUT_DIR / "tables/reliability_shot.csv", index=False)


if __name__ == "__main__":
    main()
