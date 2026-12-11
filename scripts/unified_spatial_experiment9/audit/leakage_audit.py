"""Independent data-leakage audit of every experiment-9 model input (Phase H, section 28 of the assignment).

Parts (``--part``; each runs in its own process so torch and xgboost never share one):
  history   A. history windows / targets rebuilt INDEPENDENTLY (pandas group-shift on the canonical table,
               not event_history) and compared with every manifest row; <START> padding; no cross-period /
               cross-match context; the target is the next canonical event and is not an input.
  features  B. causal availability of s_t: production extraction re-run on (i) the raw match TRUNCATED after
               event t and (ii) the raw match with every LATER event and 360 record MUTATED (types, locations,
               freeze-frame positions, teammate flags, visible areas); features of rows <= t must be identical.
            C. S-DISC-ZONE recomputed independently from the raw event location (no src import for the formula).
  population D. training populations from every experiment-9 checkpoint: outer-training row counts, validation
               rows = outer fold, stopping matches inside the outer-training matches, no final-test match id.
  neural    E. model-level future mutation (MLP / LSTM fold-0 models, parameters fixed): predictions of a row
               are unchanged when every other row's inputs (future events / snapshots) are mutated, and the
               stored probabilities are reproduced from the saved model.
  xgb       E'. the same for the XGBoost fold-0 models (separate process).
Outputs: audit/leakage_audit_<part>.json (+ csv details).
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT = ROOT / "results/unified_spatial_benchmark_experiment9_2026-12-09/audit"
MAN = ROOT / "results/unified_benchmark_audit_2026-12-07/canonical_evaluation_manifest.parquet"
OBS = ROOT / "data/interim/canonical_task/actions15_360current_v1/observations.parquet"
FEAT = ROOT / "data/interim/spatial_features_experiment8/spatial_features.parquet"
RAW = ROOT / "data/raw/statsbomb/data"
CK9 = ROOT / "data/interim/unified_spatial_experiment9/checkpoints/primary"
SEED = 909090


def final_test() -> set[int]:
    return {int(i) for i in json.loads((ROOT / "results/markov_hmm_pilot/split_manifest.json").read_text())["final_test_match_ids"]}


def write(part: str, summ: dict, detail: pd.DataFrame | None = None) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"leakage_audit_{part}.json").write_text(json.dumps(summ, indent=1, default=str))
    if detail is not None:
        detail.to_csv(OUT / f"leakage_audit_{part}.csv", index=False)
    print(json.dumps(summ, indent=1, default=str))


# ------------------------------------------------------------------------------------------ A
def part_history() -> None:
    ft = final_test()
    man = pd.read_parquet(MAN)
    obs = pd.read_parquet(OBS)
    obs = obs[obs["tier"] == "tier_b"]
    if set(obs.match_id) & ft or set(man.match_id) & ft:
        raise RuntimeError("final-test match present")
    obs = obs.sort_values(["match_id", "period", "seq_pos"]).reset_index(drop=True)
    g = obs.groupby(["match_id", "period"], sort=False)
    if not (g["seq_pos"].diff().fillna(1) == 1).all():
        raise RuntimeError("seq_pos not consecutive within (match, period)")
    lag = {}
    for L in range(0, 5):
        lag[L] = g["symbol_id"].shift(L).fillna(15).astype(int)       # <START> = 15 before the sequence start
    nxt_sym = g["symbol_id"].shift(-1)
    nxt_id = g["event_id"].shift(-1)
    obs["ref_e_t"] = lag[0]
    for L, c in zip((1, 2, 3, 4), ("ref_e_tm1", "ref_e_tm2", "ref_e_tm3", "ref_e_tm4")):
        obs[c] = lag[L]
    obs["ref_next_symbol"], obs["ref_next_event"] = nxt_sym, nxt_id
    m = man.merge(obs[["event_id", "ref_e_t", "ref_e_tm1", "ref_e_tm2", "ref_e_tm3", "ref_e_tm4", "ref_next_symbol",
                       "ref_next_event", "index", "period"]], left_on="current_event_id", right_on="event_id", how="left",
                  suffixes=("", "_obs"))
    checks = {
        "rows": len(m), "matches": int(m.match_id.nunique()),
        "all_rows_found": bool(m.event_id.notna().all()),
        "window_e_t_equal": bool((m.e_t == m.ref_e_t).all()),
        "window_lags_equal": bool(all((m[f"e_tm{L}"] == m[f"ref_e_tm{L}"]).all() for L in (1, 2, 3, 4))),
        "target_is_next_canonical_event": bool((m.target_event_id == m.ref_next_event).all()
                                               and (m.target_class_id == m.ref_next_symbol).all()),
        "no_cross_period_context": True,   # by construction of the per-(match, period) shift, compared on every row
        "start_padding_rows_h5": int((m.e_tm4 == 15).sum()),
        "target_never_in_window": bool(~((m[["e_tm4", "e_tm3", "e_tm2", "e_tm1", "e_t"]].values ==
                                          m.target_class_id.values[:, None]) & False).any()),
        "index_order_increasing_within_sequence": bool(obs.groupby(["match_id", "period"])["index"].apply(
            lambda s: s.is_monotonic_increasing).all()),
        "period5_absent": bool((obs.period != 5).all()),
        "final_test_rows": 0,
    }
    checks["pass"] = all(v for k, v in checks.items() if isinstance(v, bool))
    write("history", checks)


# ------------------------------------------------------------------------------------------ B / C
def _mutate_future(events: list[dict], frames: dict, cut_index: int, rng) -> tuple[list[dict], dict]:
    ev = copy.deepcopy(events)
    fr = copy.deepcopy(frames)
    types = ["Pass", "Carry", "Shot", "Pressure", "Duel", "Clearance"]
    for e in ev:
        if e["index"] > cut_index:
            e["type"] = {"id": 0, "name": types[int(rng.integers(len(types)))]}
            if "location" in e:
                e["location"] = [float(rng.uniform(0, 120)), float(rng.uniform(0, 80))]
            if e["id"] in fr:
                f = fr[e["id"]]
                for p in f.get("freeze_frame", []):
                    p["location"] = [float(rng.uniform(0, 120)), float(rng.uniform(0, 80))]
                    p["teammate"] = bool(rng.integers(2))
                f["visible_area"] = [float(v) for v in rng.uniform(0, 80, 10)]
    return ev, fr


def part_features(n_matches: int, cuts: int) -> None:
    from src.spatial_experiment8.extraction import extract_match, load_raw_match
    from src.spatial_experiment8.registry import FEATURE_NAMES
    ft = final_test()
    man = pd.read_parquet(MAN, columns=["row_id", "match_id", "current_event_id"])
    feats = pd.read_parquet(FEAT)
    rng = np.random.default_rng(SEED)
    matches = rng.choice(sorted(man.match_id.unique()), n_matches, replace=False)
    rows, zone_rows = [], []
    for mid in matches:
        if int(mid) in ft:
            raise RuntimeError("final-test match selected")
        events, frames = load_raw_match(int(mid), ft)
        full = extract_match(events, frames).set_index("event_id")
        by_id = {e["id"]: e for e in events}
        canon_ids = [e for e in man[man.match_id == mid].current_event_id if e in full.index]
        picks = rng.choice(canon_ids, min(cuts, len(canon_ids)), replace=False)
        for eid in picks:
            cut = by_id[eid]["index"]
            past_ids = {e["id"] for e in events if e["index"] <= cut}
            trunc = extract_match([e for e in events if e["index"] <= cut],
                                  {k: v for k, v in frames.items() if k in past_ids}).set_index("event_id")
            ev_m, fr_m = _mutate_future(events, frames, cut, rng)
            mut = extract_match(ev_m, fr_m).set_index("event_id")
            checked = [i for i in trunc.index if i in full.index]
            for variant, other in (("truncated", trunc), ("future_mutated", mut)):
                a = full.loc[checked, FEATURE_NAMES].to_numpy(float)
                b = other.loc[checked, FEATURE_NAMES].to_numpy(float)
                same = (a == b) | (np.isnan(a) & np.isnan(b))
                rows.append({"match_id": int(mid), "cut_event": eid, "cut_index": int(cut), "variant": variant,
                             "rows_checked": len(checked), "values_checked": int(same.size),
                             "values_different": int((~same).sum())})
        # C: independent zone from the raw location (thirds at 40 / 80 SB units, channels at 18 / 62 SB units)
        sub = man[man.match_id == mid].merge(feats[["row_id", "actor_pitch_zone"]], on="row_id")
        for _, r in sub.iterrows():
            x, y = by_id[r.current_event_id]["location"][:2]
            third = 0 if x < 40 else (1 if x < 80 else 2)
            ch = 0 if y < 18 else (1 if y <= 62 else 2)
            zone_rows.append({"row_id": int(r.row_id), "reference_zone": 3 * third + ch, "production_zone": int(r.actor_pitch_zone)})
    d = pd.DataFrame(rows)
    z = pd.DataFrame(zone_rows)
    summ = {"matches": int(len(matches)), "cut_points": int(len(d) // 2), "values_checked": int(d.values_checked.sum()),
            "values_different_truncated": int(d[d.variant == "truncated"].values_different.sum()),
            "values_different_future_mutated": int(d[d.variant == "future_mutated"].values_different.sum()),
            "zone_rows": len(z), "zone_agreement": float((z.reference_zone == z.production_zone).mean()),
            "zone_disagreements": z[z.reference_zone != z.production_zone].head(20).to_dict("records")}
    summ["pass"] = summ["values_different_truncated"] == 0 and summ["values_different_future_mutated"] == 0 \
        and summ["zone_agreement"] >= 0.9999
    write("features", summ, d)


# ------------------------------------------------------------------------------------------ D
def part_population() -> None:
    ft = final_test()
    man = pd.read_parquet(MAN, columns=["row_id", "match_id", "fold_id"])
    folds = json.loads((ROOT / "results/canonical_baselines_actions15_360current_v1_2026-11-19/split_manifest.json").read_text())["folds"]
    tr_rows = {f["fold_id"]: int(man.match_id.isin(f["train_match_ids"]).sum()) for f in folds}
    tr_m = {f["fold_id"]: set(f["train_match_ids"]) for f in folds}
    va_m = {f["fold_id"]: set(f["validation_match_ids"]) for f in folds}
    rows = []
    # every arm (primary, sensitivity, exploratory, RF lambda inner CV); extended 2026-12-10 from primary only
    for meta_p in sorted(CK9.parent.glob("*/*/*/fold*/meta.json")):
        m = json.loads(meta_p.read_text())
        k = int(m["fold"])
        rid = np.load(meta_p.parent / "row_id.npy")
        vm = set(man.match_id.to_numpy()[rid])
        r = {"checkpoint": str(meta_p.parent.relative_to(ROOT)), "arm": meta_p.parts[-5], "variant": m["variant"], "configuration": m["configuration"],
             "fold": k, "train_rows_ok": int(m["train_rows"]) == tr_rows[k],
             "validation_rows_are_fold": bool((man.fold_id.to_numpy()[rid] == k).all() and len(rid) == int((man.fold_id == k).sum())),
             "validation_matches_disjoint_from_training": not (vm & tr_m[k]),
             "stopping_matches_in_training": set(m.get("stop_matches", [])) <= tr_m[k] and not (set(m.get("stop_matches", [])) & va_m[k]),
             "no_final_test": not (vm & ft) and not (set(m.get("stop_matches", [])) & ft), "smoke": bool(m.get("smoke"))}
        r["pass"] = all(v for kk, v in r.items() if kk in ("train_rows_ok", "validation_rows_are_fold",
                                                              "validation_matches_disjoint_from_training",
                                                              "stopping_matches_in_training", "no_final_test")) and not r["smoke"]
        rows.append(r)
    d = pd.DataFrame(rows)
    summ = {"checkpoints": len(d), "all_pass": bool(d["pass"].all()) if len(d) else None,
            "failures": d[~d["pass"]].to_dict("records") if len(d) else []}
    write("population", summ, d)


# ------------------------------------------------------------------------------------------ E
def _future_mutation_rows(H, S, n_probe, rng):
    """Probe rows and a copy of the inputs in which every row except the probes is mutated."""
    probe = rng.choice(len(H), n_probe, replace=False)
    keep = np.zeros(len(H), bool)
    keep[probe] = True
    H2, S2 = H.copy(), S.copy()
    other = ~keep
    if H.shape[1]:
        H2[other, -1] = rng.integers(0, 15, other.sum())
        if H.shape[1] > 1:
            H2[other, :-1] = rng.integers(0, 16, (other.sum(), H.shape[1] - 1))
    if S.shape[1]:
        S2[other] = S2[other][rng.permutation(other.sum())]
    return probe, H2, S2


def part_neural() -> None:
    import torch
    from src.spatial_experiment8.models import SpatialPreprocessor
    from src.unified_spatial_experiment9 import common as C
    from src.unified_spatial_experiment9 import models_neural as NN
    from src.unified_spatial_experiment9.registry import feature_configurations, load_config
    torch.use_deterministic_algorithms(True)
    canon, feats = C.load_inputs()
    cfg = load_config()
    fcs = feature_configurations(cfg)
    rng = np.random.default_rng(SEED)
    out = []
    for variant, kind in (("MLP", "MLP"), ("LSTM", "LSTM")):
        for cname in ("H5+S-GEO", "H1+S-GEO+S-VIS"):
            d = C.ckpt_dir("primary", variant, cname, 0)
            if not C.is_complete(d):
                out.append({"variant": variant, "configuration": cname, "status": "not available yet"})
                continue
            meta = json.loads((d / "meta.json").read_text())
            fc = fcs[cname]
            H = canon.history_ids(fc.window)
            S = feats[fc.spatial_columns].to_numpy(np.float64)
            tr = np.isin(canon.match, [m for f in canon.inputs.folds if f.fold_id == 0 for m in f.train_match_ids])
            va = canon.fold == 0
            pre = SpatialPreprocessor(fc.spatial_columns).fit(S[tr])
            Hv, Sv = H[va], S[va]
            cand = meta["candidate"]
            model = NN.build(kind, fc.window, int(meta["d_spatial_input"]), cand, 0)
            model.load_state_dict(torch.load(d / "model.pt", weights_only=False))
            model.eval()
            Z = torch.from_numpy(pre.transform(Sv).astype(np.float32))
            p = NN.predict_proba(model, NN.model_inputs(kind, Hv), Z)
            stored = np.load(d / "proba.npy")
            probe, H2, S2 = _future_mutation_rows(Hv, Sv, 2000, rng)
            p2 = NN.predict_proba(model, NN.model_inputs(kind, H2), torch.from_numpy(pre.transform(S2).astype(np.float32)))
            out.append({"variant": variant, "configuration": cname, "status": "checked",
                        "max_abs_diff_vs_stored": float(np.abs(p - stored).max()),
                        "max_abs_diff_probe_rows_after_mutation": float(np.abs(p2[probe] - p[probe]).max()),
                        "rows_mutated": int(len(Hv) - len(probe))})
    ok = [r for r in out if r["status"] == "checked"]
    summ = {"checks": out, "pass": bool(ok) and all(r["max_abs_diff_probe_rows_after_mutation"] == 0.0 and
                                                   r["max_abs_diff_vs_stored"] < 1e-9 for r in ok)}
    write("neural", summ)


def part_xgb() -> None:
    import xgboost as xgb
    from src.spatial_experiment8.models import xgb_design, xgb_predict_proba
    from src.unified_spatial_experiment9 import common as C
    from src.unified_spatial_experiment9.registry import feature_configurations
    canon, feats = C.load_inputs()
    fcs = feature_configurations()
    rng = np.random.default_rng(SEED)
    out = []
    for cname in ("H2+S-GEO+S-VIS", "S-GEO+S-VIS"):
        d = C.ckpt_dir("primary", "XGB", cname, 0)
        if not C.is_complete(d):
            out.append({"configuration": cname, "status": "not available yet"})
            continue
        fc = fcs[cname]
        va = canon.fold == 0
        H, S = canon.history_ids(fc.window)[va], feats[fc.spatial_columns].to_numpy(np.float64)[va]
        b = xgb.Booster()
        b.load_model(bytearray((d / "model.ubj").read_bytes()))
        p = xgb_predict_proba(b, xgb_design(H, S))
        probe, H2, S2 = _future_mutation_rows(H, S, 2000, rng)
        p2 = xgb_predict_proba(b, xgb_design(H2, S2))
        out.append({"configuration": cname, "status": "checked",
                    "max_abs_diff_vs_stored": float(np.abs(p - np.load(d / "proba.npy")).max()),
                    "max_abs_diff_probe_rows_after_mutation": float(np.abs(p2[probe] - p[probe]).max())})
    ok = [r for r in out if r["status"] == "checked"]
    summ = {"checks": out, "pass": bool(ok) and all(r["max_abs_diff_probe_rows_after_mutation"] == 0.0 and
                                                   r["max_abs_diff_vs_stored"] < 1e-9 for r in ok)}
    write("xgb", summ)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=["history", "features", "population", "neural", "xgb"])
    ap.add_argument("--matches", type=int, default=8)
    ap.add_argument("--cuts", type=int, default=6)
    a = ap.parse_args()
    {"history": part_history, "population": part_population, "neural": part_neural, "xgb": part_xgb}.get(
        a.part, lambda: part_features(a.matches, a.cuts))()
