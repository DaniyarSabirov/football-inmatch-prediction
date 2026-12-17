"""Independent reproduction of the Experiment 10 confirmatory inference (external-audit finding A6).

Read-only: uses only results/temporal_features_experiment10_2026-12-15/final/{per_match_delta_confirmatory,
confirmatory_comparisons}.csv. Re-implements (independently of evaluate_10c.py) the event-weighted paired match
bootstrap (B = 1000, seed 7, numpy default_rng multiplicities over matches sorted ascending), the registered
two-sided bootstrap p-value, Holm's step-down, and two POST-HOC sensitivity bounds that are NOT part of the
registered protocol: (i) a Bonferroni-adjusted two-sided percentile interval at level 1 - 0.05/8 and (ii) a
one-sided Bonferroni lower bound at level 1 - 0.05/8, both compared with delta = 0.002 nats.
Output: tables/a6_inference_reproduction.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
F = ROOT / "results/temporal_features_experiment10_2026-12-15/final"
OUT = Path(__file__).resolve().parents[1] / "tables"
B, SEED, DELTA, M = 1000, 7, 0.002, 8


def main():
    pm = pd.read_csv(F / "per_match_delta_confirmatory.csv")
    conf = pd.read_csv(F / "confirmatory_comparisons.csv").set_index("comparison")
    order = list(conf.index)
    matches = np.sort(pm["match_id"].unique())
    rng = np.random.default_rng(SEED)
    mult = np.stack([np.bincount(rng.integers(0, len(matches), len(matches)), minlength=len(matches))
                     for _ in range(B)]).astype(np.float64)
    rows = []
    for comp in order:
        d = pm[pm.comparison == comp].set_index("match_id").loc[matches]
        n = d["n_rows"].to_numpy(np.float64)
        sd = (d["nll_baseline"] - d["nll_temporal"]).to_numpy() * n          # summed NLL difference per match
        delta = sd.sum() / n.sum()
        rep = (mult @ sd) / (mult @ n)
        p = min(1.0, 2 * min((1 + (rep <= 0).sum()) / (B + 1), (1 + (rep >= 0).sum()) / (B + 1)))
        q = lambda a: float(np.quantile(rep, a))                              # numpy 'linear' = evaluator
        a_b = 0.05 / M
        rows.append({"comparison": comp, "n_matches": len(d), "n_rows": int(n.sum()),
                     "delta_reproduced": delta, "delta_published": conf.loc[comp, "delta"],
                     "abs_diff_delta": abs(delta - conf.loc[comp, "delta"]),
                     "ci95_lo": q(0.025), "ci95_hi": q(0.975), "ci95_lo_published": conf.loc[comp, "ci95_lo"],
                     "ci95_hi_published": conf.loc[comp, "ci95_hi"],
                     "ci90_lo": q(0.05), "ci90_hi": q(0.95),
                     "abs_diff_ci": max(abs(q(0.025) - conf.loc[comp, "ci95_lo"]), abs(q(0.975) - conf.loc[comp, "ci95_hi"]),
                                        abs(q(0.05) - conf.loc[comp, "ci90_lo"]), abs(q(0.95) - conf.loc[comp, "ci90_hi"])),
                     "p_raw": p, "p_raw_published": conf.loc[comp, "p_raw"],
                     "n_replicates_le_0": int((rep <= 0).sum()), "min_replicate": float(rep.min()),
                     "posthoc_bonferroni_two_sided_lo": q(a_b / 2),
                     "posthoc_bonferroni_one_sided_lo": q(a_b),
                     "posthoc_bonferroni_lo_gt_delta": q(a_b / 2) > DELTA,
                     "bootstrap_se": float(rep.std(ddof=1)),
                     "normal_z_vs_0": delta / float(rep.std(ddof=1)),
                     "normal_z_vs_delta": (delta - DELTA) / float(rep.std(ddof=1))})
    df = pd.DataFrame(rows)
    adj, running = np.empty(M), 0.0
    for rank, i in enumerate(np.argsort(df["p_raw"].to_numpy(), kind="stable")):
        running = max(running, min(1.0, (M - rank) * df["p_raw"].iloc[i]))
        adj[i] = running
    df["p_holm"] = adj
    df["p_holm_published"] = [conf.loc[c, "p_holm"] for c in df.comparison]
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "a6_inference_reproduction.csv", index=False)
    pd.set_option("display.width", 250)
    print(df[["comparison", "n_matches", "n_rows", "abs_diff_delta", "abs_diff_ci", "p_raw", "p_holm",
              "min_replicate", "posthoc_bonferroni_two_sided_lo", "posthoc_bonferroni_one_sided_lo",
              "normal_z_vs_delta"]].to_string())
    print("max |delta diff|", df.abs_diff_delta.max(), " max |CI diff|", df.abs_diff_ci.max())


if __name__ == "__main__":
    main()
