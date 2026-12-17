"""Read-only descriptive paired comparisons for external-audit finding A7 (no training, no final-test data).

Loads stored out-of-fold probability matrices (development rows only) and computes event-weighted paired match
bootstrap differences (B = 1000, seed 7, same multiplicities as the registered evaluator) for:
  * XGB|H5+S+T  vs  MLP|H5+S+T (replicates r = 0, 1, 2)          -- is the numerically best model better?
  * XGB|H5+S+T  vs  LSTM|H5+S+T (r = 0)
  * T-MARKOV|H2+T vs MARKOV|H5                                  -- claim "T-MARKOV H2 beats the H5 chain"
These are POST-HOC, DESCRIPTIVE comparisons (not registered; no multiplicity correction claimed).
Output: tables/a7_posthoc_paired_comparisons.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parents[1] / "tables"
MAN = ROOT / "results/unified_benchmark_audit_2026-12-07/canonical_evaluation_manifest.parquet"
CK10 = ROOT / "data/interim/temporal_experiment10/checkpoints/primary"
MARKOV = ROOT / "data/interim/unified_benchmark_audit/predictions"
B, SEED = 1000, 7


def load_ckpt(d: Path, n: int) -> np.ndarray:
    P = np.full((n, 15), np.nan)
    for k in range(5):
        f = d / f"fold{k}"
        P[np.load(f / "row_id.npy")] = np.load(f / "proba.npy")
    assert not np.isnan(P).any(), d
    return P


def main():
    man = pd.read_parquet(MAN, columns=["row_id", "match_id", "target_class_id", "current_event_id"])
    assert (man["row_id"].to_numpy() == np.arange(len(man))).all()
    n, y = len(man), man["target_class_id"].to_numpy()
    matches, g = np.unique(man["match_id"].to_numpy(), return_inverse=True)
    rng = np.random.default_rng(SEED)
    mult = np.stack([np.bincount(rng.integers(0, len(matches), len(matches)), minlength=len(matches))
                     for _ in range(B)]).astype(np.float64)
    nj = np.bincount(g, minlength=len(matches)).astype(float)

    def nll(P):
        return -np.log(P[np.arange(n), y])

    def markov(w):
        df = pd.read_parquet(MARKOV / f"MARKOV_H{w}.parquet").set_index("event_id").loc[man["current_event_id"]]
        assert (df["y"].to_numpy() == y).all()
        return df[[f"p{c}" for c in range(15)]].to_numpy(np.float64)

    models = {
        "XGB|H5+S+T": load_ckpt(CK10 / "XGB/H5_S_T", n),
        "MLP|H5+S+T r0": load_ckpt(CK10 / "MLP/H5_S_T", n),
        "MLP|H5+S+T r1": load_ckpt(CK10 / "MLP__seed1/H5_S_T", n),
        "MLP|H5+S+T r2": load_ckpt(CK10 / "MLP__seed2/H5_S_T", n),
        "LSTM|H5+S+T r0": load_ckpt(CK10 / "LSTM/H5_S_T", n),
        "T-MARKOV|H2+T": load_ckpt(CK10 / "T-MARKOV/H2_T", n),
        "MARKOV|H5": markov(5),
    }
    L = {k: nll(v) for k, v in models.items()}
    pairs = [("MLP|H5+S+T r0", "XGB|H5+S+T"), ("MLP|H5+S+T r1", "XGB|H5+S+T"), ("MLP|H5+S+T r2", "XGB|H5+S+T"),
             ("LSTM|H5+S+T r0", "XGB|H5+S+T"), ("MARKOV|H5", "T-MARKOV|H2+T")]
    rows = []
    for a, b in pairs:
        sd = np.bincount(g, weights=L[a] - L[b], minlength=len(matches))
        delta = sd.sum() / nj.sum()
        rep = (mult @ sd) / (mult @ nj)
        p = min(1.0, 2 * min((1 + (rep <= 0).sum()) / (B + 1), (1 + (rep >= 0).sum()) / (B + 1)))
        rows.append({"reference_A": a, "comparison_B": b, "L_A": L[a].mean(), "L_B": L[b].mean(),
                     "delta_A_minus_B": delta, "ci95_lo": np.quantile(rep, 0.025), "ci95_hi": np.quantile(rep, 0.975),
                     "ci90_lo": np.quantile(rep, 0.05), "ci90_hi": np.quantile(rep, 0.95), "p_two_sided": p,
                     "share_matches_B_better": float((sd > 0).mean()),
                     "equivalent_within_0.002": bool(np.quantile(rep, 0.05) > -0.002 and np.quantile(rep, 0.95) < 0.002),
                     "designation": "post-hoc descriptive (not registered)"})
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "a7_posthoc_paired_comparisons.csv", index=False)
    pd.set_option("display.width", 250)
    print(df.round(6).to_string())


if __name__ == "__main__":
    main()
