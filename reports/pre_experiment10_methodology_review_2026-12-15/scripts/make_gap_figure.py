"""Figure: distribution of the canonical gap Delta_tau_{t,1} on eligible Tier B rows (development only, read-only)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
FIG = Path(__file__).resolve().parents[1] / "figures"
FIG.mkdir(exist_ok=True)
final_test = set(json.loads((ROOT / "results/markov_hmm_pilot/split_manifest.json").read_text())["final_test_match_ids"])
raw = pd.read_pickle(ROOT / "data/interim/sequence_models/event_table_development_v2.pkl")
obs = pd.read_parquet(ROOT / "data/interim/canonical_task/actions15_360current_v1/observations.parquet")
assert not (set(raw.match_id) & final_test) and not (set(obs.match_id) & final_test)
obs = obs[obs.tier == "tier_b"].sort_values(["match_id", "period", "seq_pos"], kind="stable")
obs["tau"] = obs.event_id.map(raw.set_index("event_id").t_seconds)
obs["gap"] = obs.groupby("sequence_id").tau.diff()
g = obs.loc[obs.row_eligible, "gap"].dropna().to_numpy()
lg = np.log1p(g)

fig, ax = plt.subplots(figsize=(6.4, 3.0))
ax.hist(lg, bins=120, color="#257de0", edgecolor="white", linewidth=0.3)
ticks = [0, 0.5, 1, 2, 5, 10, 30, 100, 350]
ax.set_xticks(np.log1p(ticks), [str(t) for t in ticks])
ax.set_xlabel(r"$\Delta\tau_{t,1}$ (s), axis scaled as $\log(1+\Delta\tau/1\,\mathrm{s})$")
ax.set_ylabel("eligible rows")
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="y", color="#e6e6e6", linewidth=0.6)
ax.set_axisbelow(True)
ax.annotate(f"exactly 0 s: {np.mean(g == 0):.1%}", xy=(0.02, lg.size * 0), xytext=(0.6, 0.85),
            textcoords="axes fraction", fontsize=8)
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(FIG / f"gap_distribution.{ext}", dpi=200)
print(len(g), float(np.median(g)))
