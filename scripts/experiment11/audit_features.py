"""Experiment 11, Audit B (part 3): feature availability, missingness and temporal validity.

T (experiment 10): tau and the gaps Delta tau_{t,i} = tau_{t-i+1} - tau_{t-i} (i = 1..4) are recomputed from the RAW
event timestamps of the canonical sequences (independent re-derivation; tier B only), and compared with
data/interim/temporal_experiment10/temporal_features.parquet. A gap must be missing exactly where the window has
<START>, and no value may use a later record (tau_{t+1} is never read).
S (experiment 8): missingness per S-GEO column and exact functional duplicates inside S-GEO (relevant for the
naive-Bayes analysis).
Outputs: results/.../audit_data/feature_audit.json, sgeo_missingness.csv
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/experiment11"))
from audit_dataset_rebuild import CID, RAW, START, companion, tier_b_ids  # noqa: E402
from src.experiment11 import predictions as PR  # noqa: E402

OUT = ROOT / "results/experiment11_audit_behaviour_imbalance_2026-12-28/audit_data"


def ts_seconds(s: str) -> float:
    h, m, sec = s.split(":")
    return int(h) * 3600 + int(m) * 60 + float(sec)


def main():
    tb, _ = tier_b_ids()
    rec = []
    for mid in tb:
        events = sorted(json.loads((RAW / "events" / f"{mid}.json").read_text()), key=lambda e: e["index"])
        prev = None
        for ev in events:
            comp = companion(prev, ev)
            prev = ev
            if ev["period"] == 5 or ev["type"]["name"] not in CID or comp:
                continue
            rec.append((ev["id"], mid, ev["period"], ts_seconds(ev["timestamp"])))
    o = pd.DataFrame(rec, columns=["event_id", "match_id", "period", "tau"])
    g = o.groupby(["match_id", "period"])["tau"]
    for i in range(1, 5):
        o[f"gap{i}"] = g.shift(i - 1) - g.shift(i)          # tau_{t-i+1} - tau_{t-i}
    man = PR.load_manifest(["row_id", "current_event_id", "e_tm1", "e_tm2", "e_tm3", "e_tm4"])
    o = o.set_index("event_id").loc[man["current_event_id"].to_numpy()]
    tt = pd.read_parquet(ROOT / "data/interim/temporal_experiment10/temporal_features.parquet")
    assert np.array_equal(tt["current_event_id"].to_numpy(), man["current_event_id"].to_numpy())
    res = {"rows": len(o), "tau_max_abs_diff_s": float(np.abs(o["tau"].to_numpy() - tt["tau_s"].to_numpy()).max())}
    for i in range(1, 5):
        a, b = o[f"gap{i}"].to_numpy(), tt[f"t_gap_lag{i}_s"].to_numpy()
        res[f"gap{i}_missing_pattern_equal"] = bool(np.array_equal(np.isnan(a), np.isnan(b)))
        res[f"gap{i}_missing_equals_START_in_window"] = bool(np.array_equal(np.isnan(b), man[f"e_tm{i}"].to_numpy() == START))
        m = ~np.isnan(a)
        res[f"gap{i}_max_abs_diff_s"] = float(np.abs(a[m] - b[m]).max())
        res[f"gap{i}_share_zero"] = float((b[m] == 0).mean())
        res[f"gap{i}_share_negative"] = float((b[m] < 0).mean())
    # the zero-gap indicator and log transform
    res["gap1_zero_indicator_consistent"] = bool(((tt["t_gap_lag1_zero"] == 1) == (tt["t_gap_lag1_s"] == 0)).all())
    # S-GEO
    from src.spatial_experiment8.registry import columns_of
    sgeo = columns_of(["S-GEO"])
    S = pd.read_parquet(ROOT / "data/interim/spatial_features_experiment8/spatial_features.parquet", columns=["row_id", *sgeo])
    miss = S[sgeo].isna().mean().rename("missing_share").to_frame()
    miss.to_csv(OUT / "sgeo_missingness.csv")
    res["sgeo_columns"] = len(sgeo)
    res["sgeo_columns_with_missing"] = int((miss["missing_share"] > 0).sum())
    res["sgeo_rows_with_any_missing_share"] = float(S[sgeo].isna().any(axis=1).mean())
    dup = {}
    if {"actor_x", "actor_distance_to_goal_line"} <= set(sgeo):
        d = (105 - S["actor_x"] - S["actor_distance_to_goal_line"]).abs()
        dup["actor_distance_to_goal_line == 105 - actor_x (max abs dev)"] = float(d.max())
    if {"actor_distance_to_touchline", "actor_distance_to_longitudinal_centerline"} <= set(sgeo):
        d = (34 - S["actor_distance_to_longitudinal_centerline"] - S["actor_distance_to_touchline"]).abs()
        dup["actor_distance_to_touchline == 34 - centreline distance (max abs dev)"] = float(d.max())
    num = S[sgeo].select_dtypes("number")
    arr = num.corr().abs().to_numpy(copy=True)
    np.fill_diagonal(arr, 0)
    cor = pd.DataFrame(arr, index=num.columns, columns=num.columns)
    pairs = [(a, b, float(cor.loc[a, b])) for i, a in enumerate(cor.index) for b in cor.columns[i + 1:] if cor.loc[a, b] > 0.95]
    res["sgeo_exact_functional_duplicates"] = dup
    res["sgeo_pairs_abs_corr_gt_0.95"] = sorted(pairs, key=lambda t: -t[2])
    (OUT / "feature_audit.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
