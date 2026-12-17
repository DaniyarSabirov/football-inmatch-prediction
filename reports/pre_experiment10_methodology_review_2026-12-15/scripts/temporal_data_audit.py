"""Read-only temporal data audit for the pre-Experiment-10 methodology review (2026-12-15).

Development data only. Reads:
  * data/interim/sequence_models/event_table_development_v2.pkl  (raw development event table;
    the canonical task's configured cache, see configs/actions15_360current_v1.yaml)
  * data/interim/canonical_task/actions15_360current_v1/observations.parquet (canonical rows)
  * results/markov_hmm_pilot/split_manifest.json -- ONLY to assert that no final-test match
    id is present (the same check as splits.assert_no_final_test); no final-test data is read.

Writes only into ../audit_outputs/. Modifies nothing else. No model is trained.
Run: .venv/bin/python reports/pre_experiment10_methodology_review_2026-12-15/scripts/temporal_data_audit.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parents[1] / "audit_outputs"
OUT.mkdir(exist_ok=True)

RAW = ROOT / "data/interim/sequence_models/event_table_development_v2.pkl"
OBS = ROOT / "data/interim/canonical_task/actions15_360current_v1/observations.parquet"
SPLIT = ROOT / "results/markov_hmm_pilot/split_manifest.json"
Q = [0.0, 0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99, 0.999, 1.0]


def quantiles(x: np.ndarray) -> dict:
    x = x[np.isfinite(x)]
    return {f"q{q:g}": float(np.quantile(x, q)) for q in Q} | {"n": int(x.size), "mean": float(x.mean()),
                                                                "sd": float(x.std())}


def main() -> None:
    final_test = set(json.loads(SPLIT.read_text())["final_test_match_ids"])
    raw = pd.read_pickle(RAW)
    obs = pd.read_parquet(OBS)
    assert not (set(raw["match_id"].unique()) & final_test), "final-test match in raw table"
    assert not (set(obs["match_id"].unique()) & final_test), "final-test match in canonical table"
    res: dict = {"inputs": {"raw_rows": int(len(raw)), "raw_matches": int(raw["match_id"].nunique()),
                            "obs_rows": int(len(obs)), "obs_matches": int(obs["match_id"].nunique())}}

    # ---- 1. raw timestamp presence and precision -------------------------------------------
    ts = raw["timestamp"]
    res["raw_timestamp"] = {
        "missing_timestamp": int(ts.isna().sum()),
        "missing_t_seconds": int(raw["t_seconds"].isna().sum()),
        "format_examples": ts.dropna().head(3).tolist(),
        "fraction_digits_distribution": ts.dropna().str.split(".").str[1].str.len().value_counts().to_dict(),
        "fraction_ms_nonzero_share": float((np.round(raw["t_seconds"] * 1000) % 1000 != 0).mean()),
        "periods": raw["period"].value_counts().sort_index().to_dict(),
    }
    # minute/second vs timestamp: is `minute` cumulative match clock?
    first_min = raw.groupby("period")["minute"].min().to_dict()
    res["raw_timestamp"]["min_minute_by_period"] = {int(k): int(v) for k, v in first_min.items()}
    res["raw_timestamp"]["min_t_seconds_by_period"] = raw.groupby("period")["t_seconds"].min().round(3).to_dict()

    # ---- 2. index order vs timestamp order (raw, within match-period) ----------------------
    raw = raw.sort_values(["match_id", "index"], kind="stable").reset_index(drop=True)
    same = (raw["match_id"].to_numpy()[1:] == raw["match_id"].to_numpy()[:-1]) & \
           (raw["period"].to_numpy()[1:] == raw["period"].to_numpy()[:-1])
    d = np.diff(raw["t_seconds"].to_numpy())[same]
    res["raw_consecutive_gaps"] = {"pairs": int(same.sum()), "negative": int((d < 0).sum()),
                                   "zero": int((d == 0).sum()), "zero_share": float((d == 0).mean()),
                                   "min_negative": float(d.min()), "quantiles": quantiles(d)}
    neg_pos = np.flatnonzero(same)[d < 0]
    ex = []
    for p in neg_pos[:8]:
        a, b = raw.iloc[p], raw.iloc[p + 1]
        ex.append({"match_id": int(a.match_id), "period": int(a.period), "index_a": int(a["index"]), "type_a": a.type,
                   "ts_a": a.timestamp, "index_b": int(b["index"]), "type_b": b.type, "ts_b": b.timestamp})
    res["raw_negative_gap_examples"] = ex
    # which type pairs produce negative gaps
    if len(neg_pos):
        pairs = pd.Series([f"{raw.type.iat[p]} -> {raw.type.iat[p + 1]}" for p in neg_pos])
        res["raw_negative_gap_type_pairs_top"] = pairs.value_counts().head(10).to_dict()
    zero_pos = np.flatnonzero(same)[d == 0]
    zp = pd.Series(raw.type.to_numpy()[zero_pos] + " -> " + raw.type.to_numpy()[zero_pos + 1])
    res["raw_zero_gap_type_pairs_top"] = zp.value_counts().head(12).to_dict()

    # ---- 3. period lengths ------------------------------------------------------------------
    plen = raw.groupby(["match_id", "period"])["t_seconds"].max().reset_index()
    res["period_last_event_seconds"] = {int(p): quantiles(g["t_seconds"].to_numpy())
                                        for p, g in plen.groupby("period")}
    nominal = {1: 2700, 2: 2700, 3: 900, 4: 900}
    plen["over_nominal"] = plen["t_seconds"] > plen["period"].map(nominal)
    res["periods_exceeding_nominal_length_share"] = plen.groupby("period")["over_nominal"].mean().to_dict()

    # ---- 4. canonical rows: join timestamps ----------------------------------------------
    t_of = raw.set_index("event_id")["t_seconds"]
    obs = obs.sort_values(["match_id", "period", "seq_pos"], kind="stable").reset_index(drop=True)
    obs["tau"] = obs["event_id"].map(t_of)
    tb = obs[obs["tier"] == "tier_b"]
    res["tier_values"] = obs["tier"].value_counts().to_dict() if "tier" in obs.columns else None
    tb = tb.reset_index(drop=True)
    res["canonical"] = {"tier_b_rows": int(len(tb)), "eligible": int(tb["row_eligible"].sum()),
                        "missing_tau": int(tb["tau"].isna().sum())}
    seq = tb["sequence_id"].to_numpy()
    same_c = np.r_[False, seq[1:] == seq[:-1]]
    gap_prev = np.where(same_c, tb["tau"].diff().to_numpy(), np.nan)   # tau_t - tau_{t-1}
    tb["gap_prev"] = gap_prev
    elig = tb["row_eligible"].to_numpy()
    g = gap_prev[elig]
    res["canonical_gap_prev_eligible"] = {
        "undefined_first_in_period": int(np.isnan(g).sum()), "negative": int((g < 0).sum()),
        "zero": int((g == 0).sum()), "zero_share_of_defined": float((g == 0).sum() / np.isfinite(g).sum()),
        "gt30": int((g > 30).sum()), "gt60": int((g > 60).sum()), "gt120": int((g > 120).sum()),
        "quantiles": quantiles(g)}
    # history availability for h = 5 within the period
    tb["pos_in_seq"] = tb.groupby("sequence_id").cumcount()
    res["history_availability_eligible"] = {f"lags_available_ge_{k}": float((tb.loc[elig, "pos_in_seq"] >= k).mean())
                                            for k in (1, 2, 4)}
    # time since period start
    tau_e = tb.loc[elig, "tau"].to_numpy()
    res["period_elapsed_eligible"] = {"lt5s": int((tau_e < 5).sum()), "lt10s": int((tau_e < 10).sum()),
                                      "lt30s": int((tau_e < 30).sum()), "quantiles": quantiles(tau_e)}
    # window duration D for h = 5 (tau_t - tau_{t-4}), defined only when 4 lags in period
    tb["tau_lag4"] = tb.groupby("sequence_id")["tau"].shift(4)
    D = (tb["tau"] - tb["tau_lag4"]).to_numpy()[elig]
    res["window_duration_h5_eligible"] = quantiles(D) | {"undefined": int(np.isnan(D).sum())}

    # gap by previous->current class pair (does the gap proxy the event types?)
    tb["prev_symbol"] = tb.groupby("sequence_id")["symbol"].shift(1)
    sub = tb[elig & np.isfinite(gap_prev)]
    pair = sub.groupby(["prev_symbol", "symbol"])["gap_prev"].agg(["size", "median", "mean",
                                                                   lambda s: float((s == 0).mean())])
    pair.columns = ["n", "median_gap", "mean_gap", "zero_share"]
    pair = pair.sort_values("n", ascending=False)
    pair.head(40).to_csv(OUT / "gap_by_previous_current_class_pair_top40.csv")
    # eta^2 of gap explained by the pair (log1p gap) -- a crude redundancy indicator
    lg = np.log1p(np.clip(sub["gap_prev"].to_numpy(), 0, None))
    grp_mean = sub.assign(lg=lg).groupby(["prev_symbol", "symbol"])["lg"].transform("mean").to_numpy()
    res["log1p_gap_share_of_variance_explained_by_class_pair"] = float(1 - np.var(lg - grp_mean) / np.var(lg))

    # by current class: gap distribution
    bycls = sub.groupby("symbol")["gap_prev"].describe(percentiles=[0.5, 0.9])
    bycls.to_csv(OUT / "gap_prev_by_current_class.csv")

    # ---- 5. same-timestamp later raw records (leakage risk for timestamp-based windows) ----
    raw_key = raw[["match_id", "period", "index", "t_seconds", "type"]].copy()
    nxt = raw_key.groupby(["match_id", "period"]).shift(-1)
    raw_key["next_t"] = nxt["t_seconds"]
    raw_key["next_type"] = nxt["type"]
    m = tb.loc[elig, ["match_id", "period", "index", "tau"]].merge(
        raw_key[["match_id", "period", "index", "next_t", "next_type"]], on=["match_id", "period", "index"], how="left")
    tie = m["next_t"].to_numpy() <= m["tau"].to_numpy()
    res["eligible_rows_whose_next_raw_record_has_ts_le_current"] = {
        "count": int(tie.sum()), "share": float(tie.mean()),
        "next_type_top": m.loc[tie, "next_type"].value_counts().head(8).to_dict()}
    # skipped raw events and filtered vs raw gap
    raw_key["prev_t_raw"] = raw_key.groupby(["match_id", "period"])["t_seconds"].shift(1)
    m2 = tb.loc[elig, ["match_id", "period", "index", "tau", "gap_prev"]].merge(
        raw_key[["match_id", "period", "index", "prev_t_raw"]], on=["match_id", "period", "index"], how="left")
    raw_gap = (m2["tau"] - m2["prev_t_raw"]).to_numpy()
    both = np.isfinite(raw_gap) & np.isfinite(m2["gap_prev"].to_numpy())
    res["raw_vs_canonical_prev_gap_eligible"] = {
        "raw_gap_quantiles": quantiles(raw_gap), "rows_both_defined": int(both.sum()),
        "share_canonical_gap_gt_raw_gap": float((m2["gap_prev"].to_numpy()[both] > raw_gap[both] + 1e-9).mean())}

    # ---- 6. rate counts (index-based, canonical observations, last W seconds) -----------
    counts = {}
    for W in (5, 10, 30):
        c = np.zeros(len(tb), dtype=np.int32)
        for _, idx in tb.groupby("sequence_id").indices.items():
            t = tb["tau"].to_numpy()[idx]
            # strictly earlier observations (index order) with tau >= tau_t - W
            lo = np.searchsorted(np.maximum.accumulate(t), t - W, side="left")
            c[idx] = np.arange(len(idx)) - lo
        counts[W] = c[elig]
        res.setdefault("count_prev_canonical_obs_in_last_W_s", {})[str(W)] = quantiles(c[elig].astype(float))
    res["count_note"] = ("Counts strictly-earlier canonical observations (index order) whose timestamp lies in "
                         "[tau_t - W, tau_t]; running max makes it robust to rare negative raw gaps.")

    # ---- 7. large-gap examples -----------------------------------------------------------
    big = tb[elig & (tb["gap_prev"] > 120)].head(10)
    rows = []
    for _, r in big.iterrows():
        prev = tb[(tb.sequence_id == r.sequence_id) & (tb.pos_in_seq == r.pos_in_seq - 1)].iloc[0]
        between = raw[(raw.match_id == r.match_id) & (raw["index"] > prev["index"]) & (raw["index"] < r["index"])]
        rows.append({"match_id": int(r.match_id), "period": int(r.period), "prev_index": int(prev["index"]),
                     "prev_symbol": prev.symbol, "index": int(r["index"]), "symbol": r.symbol,
                     "gap_s": round(float(r.gap_prev), 3), "raw_types_between": between.type.value_counts().to_dict()})
    res["large_gap_examples_gt120s"] = rows

    # ---- 8. manual example: one sequence excerpt -----------------------------------------
    s0 = tb[tb["sequence_id"] == tb.loc[elig, "sequence_id"].iloc[1000]].head(12)
    s0[["match_id", "period", "index", "symbol", "tau", "gap_prev", "row_eligible"]].to_csv(
        OUT / "manual_example_sequence_excerpt.csv", index=False)

    (OUT / "temporal_audit_results.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(res, indent=1, default=str)[:20000])


if __name__ == "__main__":
    main()
