r"""Diagnostic (offline, NOT a model input): where does the spatial gain come from in time?

For the confirmatory comparisons (H_w vs H_w+S-GEO, both families) the per-row log-loss difference
d_i = l_i(history) - l_i(history + S-GEO) is broken down by
- the time gap between the current and the target event (from the raw timestamps): 0 s, (0, 1], (1, 3], > 3 s;
- whether the two events are annotated as related (``related_events``: e.g. Duel / Dribble pairs that
  share one moment and one 360 snapshot);
- the class of the target event.
A gain concentrated in simultaneous / related pairs would indicate that the snapshot mostly encodes
the annotation structure of simultaneous events rather than a forecast of the next action.
Uses outcome-type fields (timestamps of the TARGET, related_events) for this offline breakdown only.
Writes tables/diagnostic_gain_by_time_gap.csv and tables/diagnostic_gain_by_target_class.csv.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.spatial_experiment8 import data as D  # noqa: E402
from src.spatial_experiment8 import evaluation as V  # noqa: E402
from src.spatial_experiment8.extraction import load_raw_match  # noqa: E402
from src.unified_benchmark import evaluation as E  # noqa: E402


def ts(e):
    h, m, s = e["timestamp"].split(":")
    return int(e["period"]), int(h) * 3600 + int(m) * 60 + float(s)


def main():
    can = D.load_canonical()
    man = can.manifest
    gap, related = np.full(len(man), np.nan), np.zeros(len(man), bool)
    for mid, g in man.groupby("match_id"):
        events, _ = load_raw_match(int(mid), can.final_test)
        ev = {e["id"]: e for e in events}
        for i, cur, tgt in zip(g.index, g.current_event_id, g.target_event_id):
            a, b = ev[cur], ev[tgt]
            pa, ta = ts(a)
            pb, tb = ts(b)
            gap[i] = tb - ta if pa == pb else np.nan
            related[i] = tgt in (a.get("related_events") or []) or cur in (b.get("related_events") or [])
    y = can.y
    bins = pd.cut(pd.Series(gap), [-np.inf, 0.0, 1.0, 3.0, np.inf], labels=["<=0 s", "(0,1] s", "(1,3] s", ">3 s"])
    rows, crow = [], []
    for fam in ("XGB", "MLR"):
        for w in ("H1", "H2", "H5"):
            pa, _ = V.assemble("primary", fam, w, man)
            pb, _ = V.assemble("primary", fam, f"{w}+S-GEO", man)
            d = E.nll_rows(y, pa) - E.nll_rows(y, pb)
            N = len(y)
            for lab, mask in [*[(f"gap {b}", (bins == b).to_numpy()) for b in bins.cat.categories],
                              ("related pair", related), ("not related", ~related)]:
                rows.append({"family": fam, "comparison": f"{w} -> {w}+S-GEO", "subset": lab, "rows": int(mask.sum()),
                             "share_rows": mask.mean(), "mean_gain": d[mask].mean(),
                             "contribution_to_total_gain": d[mask].sum() / N, "share_of_total_gain": d[mask].sum() / d.sum()})
            for k, cl in enumerate(E.CLASSES):
                m = y == k
                crow.append({"family": fam, "comparison": f"{w} -> {w}+S-GEO", "target_class": cl, "rows": int(m.sum()),
                             "mean_gain": d[m].mean(), "share_of_total_gain": d[m].sum() / d.sum()})
    out = D.OUT_DIR / "tables"
    pd.DataFrame(rows).to_csv(out / "diagnostic_gain_by_time_gap.csv", index=False)
    pd.DataFrame(crow).to_csv(out / "diagnostic_gain_by_target_class.csv", index=False)
    print(pd.DataFrame(rows).round(4).to_string())


if __name__ == "__main__":
    main()
