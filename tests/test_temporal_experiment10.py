"""Mandatory pre-training tests of experiment 10 (temporal features, registration temporal_features_experiment10_v1).

Numbering follows the registered test plan (reports/pre_experiment10_methodology_review_2026-12-15/
proposed_experiment10_protocol.md section 9). Tests marked ``data`` read development data only (Tier B canonical
table and the development raw-event cache); final-test matches are asserted absent.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.temporal_experiment10 import features as TF

ROOT = Path(__file__).resolve().parents[1]


# ------------------------------------------------------------------------------------------ helpers
def _seq_frame(taus_by_seq: dict[tuple[int, int], list[float]]) -> tuple[pd.DataFrame, pd.Series]:
    rows, tau = [], {}
    idx = 0
    for (match, period), taus in taus_by_seq.items():
        for pos, t in enumerate(taus):
            idx += 1
            eid = f"m{match}p{period}i{idx}"
            rows.append({"match_id": match, "period": period, "sequence_id": f"{match}_{period}", "seq_pos": pos,
                         "index": idx, "event_id": eid})
            tau[eid] = t
    return pd.DataFrame(rows), pd.Series(tau)


def _brute_gap(taus, t, i):
    return np.nan if t - i < 0 else taus[t - i + 1] - taus[t - i]


def _feq(a, b) -> bool:
    a, b = np.asarray(a, float), np.asarray(b, float)
    return bool(np.array_equal(np.isnan(a), np.isnan(b)) and np.array_equal(a[~np.isnan(a)], b[~np.isnan(b)]))


# ------------------------------------------------------------------------------------------ 1-2 parsing and units
def test_01_timestamp_parsing():
    from src.sequence_models.raw_events import timestamp_to_seconds
    assert timestamp_to_seconds("00:00:00.000") == 0.0
    assert timestamp_to_seconds("01:02:03.456") == pytest.approx(3723.456, abs=1e-9)
    assert timestamp_to_seconds("00:46:55.485") == pytest.approx(2815.485, abs=1e-9)


def test_02_units_and_log_reference_time():
    assert TF.TAU0_SECONDS == 1.0
    assert TF.gap_log(np.array([0.0]))[0] == 0.0
    assert TF.gap_log(np.array([np.e - 1]))[0] == pytest.approx(1.0, abs=1e-12)
    assert TF.NOMINAL_PERIOD_SECONDS == {1: 2700.0, 2: 2700.0, 3: 900.0, 4: 900.0}


# ------------------------------------------------------------------------------------------ 3 gap indexing
def test_03_worked_example_and_lag_order():
    taus = [61.0, 63.0, 63.5, 68.5, 69.0]          # 12:01.0, 12:03.0, 12:03.5, 12:08.5, 12:09.0 (mm:ss)
    f = TF.sequence_features(np.array(taus), 1)
    g = [f[f"t_gap_lag{i}_s"][4] for i in range(1, 5)]
    assert g == pytest.approx([0.5, 5.0, 0.5, 2.0])
    assert sum(g) == pytest.approx(8.0)                              # D_t = tau_t - tau_{t-4}
    assert TF.temporal_columns(5) == TF.CLOCK_COLUMNS + [f"t_gap_lag{i}_{k}" for i in (1, 2, 3, 4) for k in ("log", "zero")]
    assert TF.temporal_columns(1) == TF.CLOCK_COLUMNS                 # aligned design: H1 has no gap
    assert TF.temporal_columns(2) == TF.CLOCK_COLUMNS + ["t_gap_lag1_log", "t_gap_lag1_zero"]
    assert TF.temporal_columns(1, "C5") == TF.temporal_columns(5)     # design C probe: 4 gaps for H1
    assert len(TF.temporal_columns(5)) == 14 and len(TF.temporal_columns(2)) == 8 and len(TF.temporal_columns(1)) == 6


def test_03b_random_sequences_match_bruteforce():
    rng = np.random.default_rng(0)
    for _ in range(50):
        n = int(rng.integers(1, 12))
        taus = np.cumsum(rng.choice([0.0, 0.0, 0.3, 1.2, 40.0], n))
        f = TF.sequence_features(taus, int(rng.integers(1, 5)))
        for t in range(n):
            for i in range(1, 5):
                assert _feq([f[f"t_gap_lag{i}_s"][t]], [_brute_gap(taus, t, i)])


# ------------------------------------------------------------------------------------------ 4-5 zeros vs missing
def test_04_identical_timestamps_are_genuine_zero_gaps():
    f = TF.sequence_features(np.array([10.0, 10.0, 12.0]), 2)
    assert f["t_gap_lag1_s"][1] == 0.0 and f["t_gap_lag1_log"][1] == 0.0 and f["t_gap_lag1_zero"][1] == 1.0
    assert f["t_gap_lag1_zero"][2] == 0.0


def test_05_missing_history_is_distinct_from_zero():
    f = TF.sequence_features(np.array([5.0, 5.0]), 1)
    assert np.isnan(f["t_gap_lag1_log"][0]) and f["t_gap_lag1_zero"][0] == 0.0          # missing
    assert f["t_gap_lag1_log"][1] == 0.0 and f["t_gap_lag1_zero"][1] == 1.0              # genuine zero
    for i in (2, 3, 4):
        assert np.isnan(f[f"t_gap_lag{i}_log"]).all() and (f[f"t_gap_lag{i}_zero"] == 0).all()


def test_05b_missing_gap_encoding_in_mlr_and_neural_preprocessor():
    """SpatialPreprocessor (MLR, MLP, LSTM): a missing gap -> standardised value 0 (training mean) + missing
    indicator 1; a genuine zero gap -> (0 - mean)/sd, indicator 0, zero flag 1. The two are distinguishable."""
    from src.spatial_experiment8.models import SpatialPreprocessor
    cols = ["t_gap_lag1_log", "t_gap_lag1_zero"]
    S = np.array([[np.nan, 0.0], [0.0, 1.0], [np.log1p(2.0), 0.0], [np.log1p(5.0), 0.0]])
    pre = SpatialPreprocessor(cols).fit(S)
    Z = pre.transform(S)
    assert pre.indicator == ["t_gap_lag1_log"]
    names = pre.output_names()
    miss = Z[:, names.index("missing(t_gap_lag1_log)")]
    zero_flag_col = Z[:, names.index("z(t_gap_lag1_zero)")]
    assert miss.tolist() == [1.0, 0.0, 0.0, 0.0]
    assert Z[0, 0] == pytest.approx(0.0) and Z[1, 0] != pytest.approx(0.0)
    assert zero_flag_col[1] > zero_flag_col[0]


# ------------------------------------------------------------------------------------------ 6 neural alignment
def test_06_neural_cells_append_temporal_block_after_spatial_and_keep_history():
    import yaml
    import importlib
    w = importlib.import_module("scripts.temporal_experiment10.run_worker")
    reg = yaml.safe_load((ROOT / "configs/temporal_features_experiment10_v1.yaml").read_text())
    cells = w.cell_table(reg)
    from src.spatial_experiment8.registry import columns_of
    c = cells["H5+S+T"]
    assert c.spatial_columns == columns_of(["S-GEO"]) + TF.temporal_columns(5)
    assert c.window == 5 and c.seed_name == "H5+S-GEO"                 # matched seeds with the baseline
    assert cells["H5+T"].spatial_columns == TF.temporal_columns(5) and cells["H5+T"].seed_name == "H5"
    assert cells["H1+T"].temporal_cols == TF.CLOCK_COLUMNS
    assert cells["H1+T^(5)"].temporal_cols == TF.temporal_columns(5)
    assert cells["H5+S+T-CLOCK"].temporal_cols == TF.CLOCK_COLUMNS
    assert cells["H5+S+T-GAP"].temporal_cols == TF.gap_columns(range(1, 5))
    assert cells["H5+S-GEO"].temporal_cols == [] and cells["H5+S-GEO"].seed_name == "H5+S-GEO"


# ------------------------------------------------------------------------------------------ 7 boundaries
def test_07_period_and_match_boundaries():
    obs, tau = _seq_frame({(1, 1): [0.5, 1.0, 2700.5], (1, 2): [0.2, 0.9], (2, 1): [3.0]})
    fr = TF.build_feature_frame(obs, tau)
    first = fr.groupby("sequence_id").head(1)
    assert first["t_gap_lag1_log"].isna().all()                       # no gap crosses a sequence
    assert fr.loc[3, "t_tau_s"] == 0.2 and fr.loc[3, "t_period_2"] == 1.0   # tau resets per period
    assert fr.loc[2, "t_in_stoppage"] == 1.0 and fr.loc[2, "t_stoppage_elapsed_s"] == pytest.approx(0.5)
    with pytest.raises(ValueError):
        TF.sequence_features(np.array([1.0]), 5)                       # penalty shoot-out is not part of the task
    with pytest.raises(ValueError):
        TF.sequence_features(np.array([3.0, 2.0]), 1)                  # negative canonical gap is an error


# ------------------------------------------------------------------------------------------ 8 + 10 forbidden inputs
FORBIDDEN_TOKENS = ("possession", "duration", "time_to_next", "related_events", "outcome", "end_location",
                    "recipient", "n_skipped", "target")


def _code_identifiers(path: Path) -> set[str]:
    tree = ast.parse(path.read_text())
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            out.add(node.id)
        elif isinstance(node, ast.Attribute):
            out.add(node.attr)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and len(node.value) < 60:
            out.add(node.value)                                          # column-name literals (not docstrings)
    return out


def test_08_10_feature_code_reads_no_forbidden_field():
    for p in (ROOT / "src/temporal_experiment10/features.py", ROOT / "src/temporal_experiment10/data.py"):
        ids = _code_identifiers(p)
        bad = {i for i in ids for tok in FORBIDDEN_TOKENS if tok in i.lower()}
        assert not bad, f"{p.name} references forbidden fields {bad}"


def test_08b_forbidden_columns_have_no_influence():
    obs, tau = _seq_frame({(1, 1): [0.0, 1.0, 1.0, 4.0, 9.0]})
    base = TF.build_feature_frame(obs, tau)
    rng = np.random.default_rng(1)
    noisy = obs.assign(possession=rng.integers(0, 9, len(obs)), duration=rng.random(len(obs)),
                       time_to_next_event_seconds=rng.random(len(obs)), target_id=rng.integers(0, 15, len(obs)))
    other = TF.build_feature_frame(noisy, tau)
    for c in TF.ALL_MODEL_COLUMNS:
        assert _feq(base[c], other[c])


# ------------------------------------------------------------------------------------------ 9 windows
def test_09_tempo_counts_are_index_based_and_exposure_truncated():
    taus = np.array([0.0, 2.0, 2.0, 2.0, 8.0, 40.0])
    f = TF.sequence_features(taus, 1)
    for t in range(len(taus)):
        for W in TF.TEMPO_WINDOWS:
            brute = sum(1 for j in range(t) if taus[j] >= taus[t] - W)    # strictly earlier positions only
            assert f[f"t_nprev_{W}s"][t] == brute
            assert f[f"t_exposure_{W}s"][t] == min(W, taus[t])
    assert f["t_nprev_5s"][1] == 1 and f["t_nprev_5s"][2] == 2          # a same-time LATER record is never counted


# ------------------------------------------------------------------------------------------ 11-12 synthetic causality
def test_11_12_prefix_invariance_and_future_perturbation_synthetic():
    rng = np.random.default_rng(2)
    taus = list(np.cumsum(rng.choice([0.0, 0.4, 1.1, 3.0, 30.0], 40)))
    obs, tau = _seq_frame({(7, 1): taus})
    full = TF.build_feature_frame(obs, tau)
    for t in rng.choice(len(obs), 15, replace=False):
        cut = obs[obs["index"] <= obs["index"].iat[t]]
        pre = TF.build_feature_frame(cut, tau)
        later = obs["index"] > obs["index"].iat[t]
        tau2 = tau.copy()
        tau2[obs.loc[later, "event_id"].to_numpy()] += rng.uniform(0, 100)        # shift the future
        keep = ~(later & (rng.random(len(obs)) < 0.5))                            # delete half of the future
        pert = TF.build_feature_frame(obs[keep].reset_index(drop=True), tau2)
        for c in TF.ALL_MODEL_COLUMNS:
            assert _feq([full[c].iat[t]], [pre[c].iat[t]])
            assert _feq([full[c].iat[t]], [pert.loc[pert["event_id"] == obs["event_id"].iat[t], c].iat[0]])


# ------------------------------------------------------------------------------------------ data tests (development only)
@pytest.fixture(scope="module")
def dev():
    from src.spatial_experiment8.data import load_canonical
    from src.temporal_experiment10 import data as D
    canon = load_canonical()
    tb = canon.inputs.table
    tau = D.raw_timestamps(sorted(tb["match_id"].unique().tolist()), canon.final_test)
    return canon, tb, tau


def test_11_12_prefix_invariance_and_future_perturbation_on_development_matches(dev):
    canon, tb, tau = dev
    rng = np.random.default_rng(20261215)
    matches = rng.choice(sorted(tb["match_id"].unique()), 20, replace=False)
    n_checked = 0
    for m in matches:
        obs = tb[tb["match_id"] == m].reset_index(drop=True)
        full = TF.build_feature_frame(obs, tau)
        for t in rng.choice(len(obs), 25, replace=False):
            cut_idx = obs["index"].iat[t]
            pre = TF.build_feature_frame(obs[obs["index"] <= cut_idx], tau)
            later = (obs["index"] > cut_idx).to_numpy()
            tau2 = tau.copy()
            ev_later = obs.loc[later, "event_id"].to_numpy()
            tau2.loc[ev_later] = tau2.loc[ev_later] + rng.uniform(0, 60)
            keep = ~(later & (rng.random(len(obs)) < 0.3))
            pert = TF.build_feature_frame(obs[keep].reset_index(drop=True), tau2)
            pr = pert.set_index("event_id")
            for c in TF.ALL_MODEL_COLUMNS:
                assert _feq([full[c].iat[t]], [pre[c].iat[t]]), (m, t, c)
                assert _feq([full[c].iat[t]], [pr.at[obs["event_id"].iat[t], c]]), (m, t, c)
            n_checked += 1
    assert n_checked == 500


def test_13_row_alignment_and_15_determinism(dev):
    from src.temporal_experiment10 import data as D
    canon, _, _ = dev
    t1 = D.build_temporal_table(canon)
    t2 = D.build_temporal_table(canon)
    man = canon.manifest
    assert len(t1) == D.N_ROWS == 690_147 and man["match_id"].nunique() == 304
    assert np.array_equal(t1["row_id"], man["row_id"]) and np.array_equal(t1["current_event_id"], man["current_event_id"])
    cols = ["row_id", "current_event_id", "tau_s"] + TF.ALL_MODEL_COLUMNS + TF.DIAGNOSTIC_COLUMNS
    assert TF.array_sha256(t1, cols) == TF.array_sha256(t2, cols)
    for i, col in zip((1, 2, 3, 4), ("e_tm1", "e_tm2", "e_tm3", "e_tm4")):     # missing gap <=> <START> at that lag
        assert np.array_equal(man[col].to_numpy() == 15, t1[f"t_gap_lag{i}_log"].isna().to_numpy())
    assert (t1["t_gap_lag1_s"].dropna() >= 0).all()
    if D.FEATURE_MANIFEST.exists():                                             # the stored table is this table
        assert json.loads(D.FEATURE_MANIFEST.read_text())["content_sha256"] == TF.array_sha256(t1, cols)


def test_14_train_only_preprocessing():
    from src.spatial_experiment8.models import SpatialPreprocessor
    rng = np.random.default_rng(3)
    S = rng.normal(size=(200, 3))
    S[rng.random(200) < 0.1, 0] = np.nan
    tr = np.arange(200) < 150
    a = SpatialPreprocessor(["t_tau_s", "t_gap_lag1_log", "t_gap_lag1_zero"]).fit(S[tr])
    S2 = S.copy()
    S2[~tr] = rng.normal(100, 50, size=(50, 3))                        # validation rows changed arbitrarily
    b = SpatialPreprocessor(["t_tau_s", "t_gap_lag1_log", "t_gap_lag1_zero"]).fit(S2[tr])
    assert np.array_equal(a.mean, b.mean) and np.array_equal(a.std, b.std) and a.indicator == b.indicator


def test_16_evaluator_rejects_invalid_probabilities():
    from src.unified_benchmark.evaluation import InvalidProbabilities, check_probabilities
    p = np.full((3, 15), 1 / 15)
    check_probabilities(p)
    p[0, 0] += 0.1
    with pytest.raises(InvalidProbabilities):
        check_probabilities(p)


def test_18_final_test_isolation(dev):
    from src.sequence_models.splits import LeakageError
    from src.temporal_experiment10 import data as D
    canon, tb, tau = dev
    ft = set(canon.final_test)
    assert len(ft) == 83 and not (set(tb["match_id"]) & ft) and not (set(canon.manifest["match_id"]) & ft)
    with pytest.raises(LeakageError):
        D.raw_timestamps([sorted(ft)[0]], canon.final_test)


def test_19_tmarkov_state_bins_and_missing_level():
    """T-MARKOV state (added before any T-MARKOV fit): registered gap bins with closed right edges; an undefined
    lag-1 gap gets its own level (never merged with a zero gap); H1 uses the clock state only."""
    import numpy as np
    import pandas as pd
    from scripts.temporal_experiment10.run_worker import tmarkov_state
    t = pd.DataFrame({"t_gap_lag1_s": [np.nan, 0.0, 0.0004, 1.0, 1.0001, 3.0, 3.5, 10.0, 10.2, 349.6],
                      "t_in_stoppage": [0, 1, 0, 0, 1, 0, 0, 0, 0, 1]})
    q, n, _ = tmarkov_state(2, t)
    assert n == 6 and q.tolist() == [5, 0, 1, 1, 2, 2, 3, 3, 4, 4]
    q1, n1, name1 = tmarkov_state(1, t)
    assert n1 == 2 and name1 == "t_in_stoppage" and q1.tolist() == [0, 1, 0, 0, 1, 0, 0, 0, 0, 1]
    with pytest.raises(ValueError):
        tmarkov_state(5, pd.DataFrame({"t_gap_lag1_s": [-0.1], "t_in_stoppage": [0]}))
