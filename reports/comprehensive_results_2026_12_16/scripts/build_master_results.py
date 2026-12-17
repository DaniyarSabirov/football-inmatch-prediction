"""Build the consolidated master results table (all models x all variants x all configurations).

READ-ONLY with respect to every experiment: reads published CSV/JSON result artefacts only, writes into
reports/comprehensive_results_2026_12_16/. No model is trained, no prediction is recomputed, no final-test data is
touched (final-test ids are never loaded).

Outputs (in reports/comprehensive_results_2026_12_16/):
  master_results_all_models_all_variants.csv   every reported result row (incl. re-reports, flagged)
  unified_main_comparison.csv                  compact family x configuration matrix (strict NLL, matched protocol)
  model_feature_coverage_matrix.csv            variant x configuration status matrix
  tables/*.csv                                 helper tables for the report

Duplicate handling: an experiment frequently re-reports the predictions of an earlier one (e.g. Exp 10 re-reports
the Exp 8 baselines). Such a row is kept but flagged ``duplicate_of`` = record id of the representative record,
which is the record with the most non-missing metrics (ties: the earliest experiment). Two rows are considered the
same predictions only if family, variant label, configuration, replicate and population agree AND the strict and
clipped log losses agree within 1e-9. Different training protocols therefore never collapse.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
R = ROOT / "results"
OUT = Path(__file__).resolve().parents[1]
TAB = OUT / "tables"
N_CANON = 690147
METRICS = ["strict_nll", "clipped_nll", "brier", "accuracy", "macro_f1", "weighted_f1", "shot_ap", "ece_top"]

E5 = R / "xgboost_experiment5_actions15_360current_v1_2026-11-20"
E5B = R / "xgboost_experiment5b_h2_actions15_360current_v1_2026-11-21"
E6A = R / "logistic_h5_experiment6a_actions15_360current_v1_2026-11-23"
E6B = R / "mlp_h5_experiment6b_actions15_360current_v1_2026-11-23"
E6C = R / "lstm_h5_experiment6c_actions15_360current_v1_2026-11-25"
E7 = R / "random_forest_h5_experiment7_actions15_360current_v1_2026-11-26"
CB = R / "canonical_baselines_actions15_360current_v1_2026-11-19"
UB = R / "unified_benchmark_audit_2026-12-07"
E8 = R / "spatial_features_experiment8_2026-12-08"
E9 = R / "unified_spatial_benchmark_experiment9_2026-12-09"
E10 = R / "temporal_features_experiment10_2026-12-15"
ORDER = {"canonical baselines": 0, "Exp 5": 1, "Exp 5B": 2, "Exp 6A": 3, "Exp 6B": 4, "Exp 6C": 5, "Exp 7": 6,
         "Unified history-only benchmark": 7, "Exp 8": 8, "Exp 9": 9, "Exp 10": 10,
         "Exp 1": -4, "Exp 2": -3, "Exp 3": -2, "Exp 4": -1}

FAMILY_OF = {"FREQ": "Empirical frequency", "MARKOV": "Markov chain", "MARKOV-noSTART": "Markov chain",
             "SMARKOV": "Markov chain", "T-MARKOV": "Markov chain", "HMM": "Hidden Markov model",
             "MLR": "Multinomial logistic regression", "NB": "Naive Bayes", "HNB-hist": "Naive Bayes",
             "HNB-gauss": "Naive Bayes", "HNB-hist-T": "Naive Bayes", "HNB-gauss-T": "Naive Bayes",
             "RF-orig": "Random forest", "RF-mix": "Random forest", "XGB": "Gradient-boosted trees (XGBoost)",
             "MLP": "Multilayer perceptron", "LSTM-6C": "LSTM", "LSTM-fusion": "LSTM", "FusionHead": "LSTM (head only)"}

rows: list[dict] = []


def add(**kw):
    rec = {k: np.nan for k in METRICS}
    rec.update({"n_true_class_zero": np.nan, "replicate": 0, "population": "canonical: 690,147 rows / 304 matches",
                "comparability_group": "A: canonical task actions15_360current_v1, full evaluation population",
                "designation": "primary", "protocol": "", "notes": "", "metrics_available": ""})
    rec.update(kw)
    rec["family"] = FAMILY_OF.get(rec["variant"], rec.get("family", ""))
    rows.append(rec)


def window_of(cfg: str) -> str:
    for w in ("H1", "H2", "H5"):
        if cfg == w or cfg.startswith(w + "+"):
            return w
    return "none"


# ------------------------------------------------------------------ canonical baselines and experiments 5-7
ORIG_MAP = {"frequency": ("FREQ", "none", "closed form, Lidstone alpha = 1"),
            "markov1": ("MARKOV", "H1", "closed form, alpha nested"),
            "markov2": ("MARKOV-noSTART", "H2", "historical rule: <START> context unavailable -> order-1 back-off"),
            "logistic_F0": ("MLR", "H1", "L-BFGS, C nested (canonical baselines)"),
            "XGB-F0": ("XGB", "H1", "Exp 5 random search (20 candidates), rounds by inner early stopping"),
            "XGB-H5": ("XGB", "H5", "Exp 5 random search (20 candidates), rounds by inner early stopping"),
            "XGB-H2": ("XGB", "H2", "Exp 5B random search (20 candidates)"),
            "MLR-H5": ("MLR", "H5", "Exp 6A newton-cholesky, C nested"),
            "MLP-H5": ("MLP", "H5", "Exp 6B: 8 candidates, nested selection"),
            "LSTM-H5": ("LSTM-6C", "H5", "Exp 6C: 8 candidates, nested selection; logits = W h_w + b"),
            "RF-H5": ("RF-orig", "H5", "Exp 7: 8 candidates, nested selection, unsmoothed")}
for exp, d in [("canonical baselines", CB), ("Exp 5", E5), ("Exp 5B", E5B), ("Exp 6A", E6A), ("Exp 6B", E6B),
               ("Exp 6C", E6C), ("Exp 7", E7)]:
    m = pd.read_csv(d / "model_comparison.csv")
    for _, r in m.iterrows():
        v, cfg, prot = ORIG_MAP[r["model"]]
        add(source_experiment=exp, source_file=str((d / "model_comparison.csv").relative_to(ROOT)),
            source_label=r["model"], variant=v, configuration=cfg, protocol=prot, n_rows=int(r["n_rows"]),
            strict_nll=r["log_loss"], clipped_nll=np.nan if np.isinf(r["log_loss"]) else r["log_loss"],
            brier=r["brier"], accuracy=r["accuracy"], macro_f1=r["macro_f1"], weighted_f1=r["weighted_f1"],
            shot_ap=r["shot_average_precision"], ece_top=r["top_label_ece"],
            designation="historical rule (superseded)" if v == "MARKOV-noSTART" else "primary",
            notes="ECE: experiment-specific evaluator (top-label, 15 bins)")

# ------------------------------------------------------------------ unified history-only benchmark (2026-12-07)
u = pd.read_csv(UB / "tables/all_configurations_metrics.csv")
cal = pd.read_csv(UB / "tables/calibration_summary.csv").set_index("config_id")["ece_top_label_15bins"]
for _, r in u.iterrows():
    cid = r["config_id"]
    if cid.startswith("hist:") or "historical rule" in cid:
        lab = cid.replace("hist:", "")
        if lab in ORIG_MAP:
            v, cfg, prot = ORIG_MAP[lab]
        else:
            v, cfg, prot = "MARKOV-noSTART", "H2", ORIG_MAP["markov2"][2]
        des = "historical rule (superseded)" if v == "MARKOV-noSTART" else "re-report of earlier experiment"
        rep = 0
    else:
        fam, rest = cid.split("|")
        cfg = rest.split(" ")[0]
        cfg = "none" if cfg == "-" else cfg
        extra = rest[len(rest.split(" ")[0]):].strip()
        v = {"RF": "RF-orig", "LSTM": "LSTM-6C"}.get(fam, fam)
        rep = int(extra[-1]) if extra.startswith("seed") else 0
        des = "primary" if r["primary"] else ("seed replicate (descriptive)" if extra.startswith("seed") else "sensitivity / remedy variant")
        if extra and not extra.startswith("seed"):
            v = {"mix_uniform": "RF-mixU (inner-CV)", "mix_prior": "RF-mixP (inner-CV)", "leaf_dirichlet": "RF-leafDir (inner-CV)",
                 "leaf_laplace": "RF-leafLap (inner-CV)", "reselect_mix1e-6": "RF-reselect (mix 1e-6)"}[extra]
        prot = r["provenance"]
    add(source_experiment="Unified history-only benchmark", source_file=str((UB / "tables/all_configurations_metrics.csv").relative_to(ROOT)),
        source_label=cid, variant=v, configuration=cfg, protocol=prot, replicate=rep, n_rows=int(r["n_rows"]),
        strict_nll=r["strict_nll"], n_true_class_zero=r["n_true_class_zero"], clipped_nll=r["clipped_nll"], brier=r["brier"],
        accuracy=r["accuracy"], macro_f1=r["macro_f1"], weighted_f1=r["weighted_f1"], shot_ap=r["shot_ap"],
        ece_top=cal.get(cid, np.nan), designation=des)
for v in ("RF-mixU (inner-CV)", "RF-mixP (inner-CV)", "RF-leafDir (inner-CV)", "RF-leafLap (inner-CV)", "RF-reselect (mix 1e-6)"):
    FAMILY_OF[v] = "Random forest"
for rr in rows:
    rr["family"] = FAMILY_OF.get(rr["variant"], rr["family"])

# ------------------------------------------------------------------ experiment 8
m8 = pd.read_csv(E8 / "model_comparison.csv")
for _, r in m8.iterrows():
    arm = r["arm"]
    des = {"primary": "primary", "tuning_sensitivity": "tuning sensitivity (exploratory)",
           "exploratory": "exploratory (ablation)", "historical": "re-report of earlier experiment",
           "polished": "solver sensitivity (Newton-polished)"}[arm]
    prot = {"XGB": "Exp 8 matched protocol: theta_A fixed, rounds by nested inner CV",
            "MLR": "Exp 8 matched protocol: C = 10 fixed, L-BFGS (3,000-it. cap)"}[r["family"]]
    if arm == "tuning_sensitivity":
        prot = "Exp 8 tuning sensitivity: candidate grid by inner CV"
    if arm == "historical":
        prot = "historical tuned protocol (Exp 5 / 5B / 6A)"
    if arm == "polished":
        prot = "Exp 8 primary fit + Newton polish to max|grad| <= 1e-6"
    add(source_experiment="Exp 8", source_file=str((E8 / "model_comparison.csv").relative_to(ROOT)),
        source_label=f"{arm}|{r['family']}|{r['configuration']}", variant=r["family"], configuration=r["configuration"],
        protocol=prot, n_rows=int(r["n_rows"]), strict_nll=r["strict_nll"], n_true_class_zero=r["n_true_class_zero"],
        clipped_nll=r["clipped_nll"], brier=r["brier"], accuracy=r["accuracy"], macro_f1=r["macro_f1"],
        weighted_f1=r["weighted_f1"], shot_ap=r["shot_ap"], ece_top=r["ece_top"], designation=des)
cc8 = pd.read_csv(E8 / "tables/exploratory_complete_case.csv")
for _, r in cc8.iterrows():
    add(source_experiment="Exp 8", source_file=str((E8 / "tables/exploratory_complete_case.csv").relative_to(ROOT)),
        source_label=f"complete-case|{r['family']}|{r['configuration']}", variant=r["family"],
        configuration=r["configuration"], protocol="Exp 8 primary predictions restricted to complete-case rows",
        n_rows=int(r["rows_complete_case"]), strict_nll=r["strict_nll_complete_case"],
        population=f"canonical subset: {int(r['rows_complete_case']):,} complete-case rows",
        comparability_group="B: canonical task, row subset (not comparable with group A)",
        designation="exploratory (subset)", metrics_available="strict only")

# ------------------------------------------------------------------ experiment 9 (primary matrix)
m9 = pd.read_csv(E9 / "model_comparison.csv")
P9 = {"MLP": "Exp 9 fixed candidate F ([128,64], dropout 0.1, wd 1e-4, lr 1e-3), AdamW, early stopping",
      "LSTM": "Exp 9 fixed candidate (2x64 LSTM + 64-unit ReLU fusion head), AdamW, early stopping",
      "FusionHead": "Exp 9 LSTM fusion head on phi(s_t) only (no sequence branch)",
      "RF-orig": "Exp 9: candidate C (200 trees, min leaf 20, sqrt), unsmoothed",
      "RF-mix": "Exp 9: candidate C + mixture with Laplace prior, lambda by OOB log loss",
      "HNB-hist": "Exp 9: alpha nested", "HNB-gauss": "Exp 9: alpha nested",
      "HNB-hist-T": "Exp 9: alpha nested + temperature kappa by inner CV",
      "HNB-gauss-T": "Exp 9: alpha nested + temperature kappa by inner CV",
      "SMARKOV": "Exp 9: alpha nested, n_min = 20", "HMM": "Exp 9: 8 states, Baum-Welch, windowed filtering",
      "XGB": "Exp 8 matched protocol: theta_A fixed, rounds by nested inner CV",
      "MLR": "Exp 8 matched protocol: C = 10 fixed, L-BFGS (3,000-it. cap)",
      "FREQ": "closed form", "MARKOV": "unified refit, alpha nested", "NB": "unified refit, alpha nested"}
for _, r in m9.iterrows():
    v = {"LSTM": "LSTM-fusion"}.get(r["variant"], r["variant"])
    des = "primary"
    if v in ("HMM",):
        des = "exploratory (adapted)"
    elif v in ("SMARKOV", "HNB-hist", "HNB-gauss", "HNB-hist-T", "HNB-gauss-T", "FusionHead"):
        des = "adapted variant"
    if r["source"] != "exp9":
        des = "re-report of earlier experiment"
    add(source_experiment="Exp 9", source_file=str((E9 / "model_comparison.csv").relative_to(ROOT)),
        source_label=f"{r['variant']}|{r['configuration']}", variant=v, configuration=r["configuration"],
        protocol=P9.get(r["variant"], ""), n_rows=int(r["n_rows"]), strict_nll=r["strict_nll"],
        n_true_class_zero=r["n_true_class_zero"], clipped_nll=r["clipped_nll"], brier=r["brier"], accuracy=r["accuracy"],
        macro_f1=r["macro_f1"], weighted_f1=r["weighted_f1"], shot_ap=r["shot_ap"], ece_top=r["ece_top"], designation=des)

# experiment 9 sensitivity tables (strict log loss only)
st = pd.read_csv(E9 / "tables/neural_seed_sensitivity.csv")
for _, r in st.iterrows():
    for cfg in ("H5", "H5+S-GEO"):
        add(source_experiment="Exp 9", source_file=str((E9 / "tables/neural_seed_sensitivity.csv").relative_to(ROOT)),
            source_label=f"seed|{r['family']}|{cfg}|r{r['replicate']}", variant={"LSTM": "LSTM-fusion"}.get(r["family"], r["family"]),
            configuration=cfg, replicate=int(r["replicate"]), protocol=P9[r["family"]], n_rows=N_CANON,
            strict_nll=r[f"strict_nll_{cfg}"], designation="seed replicate (descriptive)" if r["replicate"] else "primary",
            metrics_available="strict only")
nt = pd.read_csv(E9 / "tables/neural_tuning_sensitivity.csv")
for _, r in nt.iterrows():
    add(source_experiment="Exp 9", source_file=str((E9 / "tables/neural_tuning_sensitivity.csv").relative_to(ROOT)),
        source_label=f"tuning|{r['family']}|cand{r['candidate']}|{r['configuration']}",
        variant={"LSTM": "LSTM-fusion"}.get(r["family"], r["family"]), configuration=r["configuration"],
        protocol=f"Exp 9 neural tuning sensitivity: candidate {r['candidate']} {r['settings']}", n_rows=N_CANON,
        strict_nll=r["strict_nll"], designation="tuning sensitivity (exploratory)", metrics_available="strict only",
        notes="candidate 1 = the registered primary candidate")
rl = pd.read_csv(E9 / "tables/rf_lambda_sensitivity.csv")
for _, r in rl.iterrows():
    add(source_experiment="Exp 9", source_file=str((E9 / "tables/rf_lambda_sensitivity.csv").relative_to(ROOT)),
        source_label=f"rf_lambda_innercv|{r['configuration']}", variant="RF-mix (inner-CV lambda)",
        configuration=r["configuration"], protocol="Exp 9: RF-mix with lambda by match-grouped inner CV instead of OOB",
        n_rows=N_CANON, strict_nll=r["strict_nll_inner_cv_lambda"], designation="smoothing sensitivity (exploratory)",
        metrics_available="strict only")
FAMILY_OF["RF-mix (inner-CV lambda)"] = "Random forest"
gk = pd.read_csv(E9 / "tables/goalkeeper_exclusion_sensitivity.csv")
for _, r in gk.iterrows():
    v = {"LSTM": "LSTM-fusion"}.get(r["variant"], r["variant"])
    add(source_experiment="Exp 9", source_file=str((E9 / "tables/goalkeeper_exclusion_sensitivity.csv").relative_to(ROOT)),
        source_label=f"gk_excl|{r['variant']}", variant=v, configuration="H1+S-LOCAL-exclGK",
        protocol=P9.get(r["variant"], ""), n_rows=N_CANON, strict_nll=r["strict_nll_H1+S-LOCAL-exclGK"],
        designation="feature sensitivity (exploratory)", metrics_available="strict only")
lg = pd.read_csv(E9 / "exploratory_logo.csv")
for _, r in lg.iterrows():
    v = {"LSTM": "LSTM-fusion"}.get(r["variant"], r["variant"])
    add(source_experiment="Exp 9", source_file=str((E9 / "exploratory_logo.csv").relative_to(ROOT)),
        source_label=f"logo|{r['variant']}|-{r['removed_group']}", variant=v,
        configuration=f"H5+S-GEO+S-VIS-minus-{r['removed_group']}", protocol=P9.get(r["variant"], ""), n_rows=N_CANON,
        strict_nll=r["strict_nll_without_group"], designation="exploratory (leave-one-group-out ablation)",
        metrics_available="strict only", notes=f"status {r['status']}")
cc9 = pd.read_csv(E9 / "tables/complete_case_analysis.csv")
for _, r in cc9.iterrows():
    sub = "complete" if r["subset"].startswith("complete") else "incomplete"
    for cfg, col in ((f"H{r['window']}", "strict_nll_H_w"), (f"H{r['window']}+S-GEO", "strict_nll_H_w+S-GEO")):
        add(source_experiment="Exp 9", source_file=str((E9 / "tables/complete_case_analysis.csv").relative_to(ROOT)),
            source_label=f"complete_case|{r['variant']}|{cfg}|{sub}", variant={"LSTM": "LSTM-fusion"}.get(r["variant"], r["variant"]),
            configuration=cfg, protocol="primary predictions restricted to a row subset", n_rows=int(r["n_rows"]),
            strict_nll=r[col], population=f"canonical subset: {r['subset']} ({int(r['n_rows']):,} rows)",
            comparability_group="B: canonical task, row subset (not comparable with group A)",
            designation="exploratory (subset)", metrics_available="strict only")

# ------------------------------------------------------------------ experiment 10
m10 = pd.read_csv(E10 / "final/model_metrics.csv")
P10 = {"XGB": P9["XGB"], "MLR": P9["MLR"], "MLP": P9["MLP"], "LSTM": P9["LSTM"],
       "T-MARKOV": "Exp 10: SMARKOV estimator with temporal state, alpha nested, n_min = 20", "MARKOV": P9["MARKOV"]}
for _, r in m10.iterrows():
    fam, cfg, rep = r["family"], r["configuration"], int(r["replicate"])
    v = {"LSTM": "LSTM-fusion"}.get(fam, fam)
    temporal = "T" in cfg.replace("S-GEO", "").split("+") or "T-" in cfg or "T^" in cfg or fam == "T-MARKOV"
    if not temporal:
        des = "re-report of earlier experiment" if rep == 0 else "seed replicate (descriptive)"
    elif fam == "T-MARKOV":
        des = "exploratory"
    elif cfg in ("H5+T", "H5+S+T") and rep == 0:
        des = "primary (confirmatory C1/C2)"
    elif rep:
        des = "seed replicate (descriptive)"
    elif cfg in ("H5+S+T-CLOCK", "H5+S+T-GAP"):
        des = "descriptive (E3 ablation)"
    elif "T^(5)" in cfg:
        des = "descriptive (design C probe)"
    else:
        des = "descriptive (window w = 1, 2)"
    add(source_experiment="Exp 10", source_file=str((E10 / "final/model_metrics.csv").relative_to(ROOT)),
        source_label=f"{fam}|{cfg}|r{rep}", variant=v, configuration=cfg, replicate=rep, protocol=P10[fam],
        n_rows=int(r["n_rows"]), strict_nll=r["strict_nll"], n_true_class_zero=r["n_true_class_zero"],
        clipped_nll=r["clipped_nll"], brier=r["brier"], accuracy=r["accuracy"], macro_f1=r["macro_f1"],
        weighted_f1=r["weighted_f1"], shot_ap=r["shot_ap"], ece_top=r["ece_top"], designation=des)

# ------------------------------------------------------------------ historical experiments 1-4 (other tasks)
p1 = pd.read_csv(R / "markov_hmm_pilot/metrics_summary.csv")
for _, r in p1.iterrows():
    add(source_experiment="Exp 1", source_file="results/markov_hmm_pilot/metrics_summary.csv", source_label=r["model"],
        variant=r["model"], configuration=f"task {r['task']}", protocol=f"pilot; selected={r['selected_configuration']}",
        n_rows=int(r["n"]), strict_nll=r["log_loss"], brier=r["brier"], accuracy=r["accuracy"], macro_f1=r["macro_f1"],
        weighted_f1=r["weighted_f1"], population=f"Exp 1 task {r['task']} (Tier A, {int(r['n']):,} events)",
        comparability_group=f"H-Exp1: historical task {r['task']} (different taxonomy and rows)",
        designation="historical (different task)", family="historical")
for f, exp, extra in [("markov_hmm_cost_sensitive_v2/model_comparison.csv", "Exp 2", ["cost_scheme", "gamma", "cap"]),
                      ("context_aware_event_prediction_v3/model_comparison.csv", "Exp 3", ["decision_rule"])]:
    m = pd.read_csv(R / f)
    for _, r in m.iterrows():
        lab = r["model"] + "".join(f" [{c}={r[c]}]" for c in extra)
        add(source_experiment=exp, source_file="results/" + f, source_label=lab, variant=r["model"],
            configuration=f"task {r['task']}", protocol=lab, n_rows=int(r["n"]), strict_nll=r["log_loss"], brier=r["brier"],
            accuracy=r["accuracy"], macro_f1=r["macro_f1"], weighted_f1=r["weighted_f1"],
            shot_ap=r.get("shot_average_precision", np.nan),
            population=f"{exp} {r['tier']} task {r['task']} ({int(r['n']):,} events)",
            comparability_group=f"H-{exp.replace(' ', '')}: historical {r['tier']} task {r['task']}",
            designation="historical (different task)", family="historical")
f4 = pd.read_csv(R / "logistic_regression_f0_2026-11-17/model_comparison.csv")
for _, r in f4.iterrows():
    add(source_experiment="Exp 4", source_file="results/logistic_regression_f0_2026-11-17/model_comparison.csv",
        source_label=r["model"], variant=r["model"], configuration="F0 (task scenarioD15, Protocol A)", protocol=r["role"],
        n_rows=int(r["n"]), strict_nll=r["log_loss"], brier=r["brier"], accuracy=r["accuracy"], macro_f1=r["macro_f1"],
        weighted_f1=r["weighted_f1"], shot_ap=r["shot_average_precision"], ece_top=r["top_label_ece"],
        population=f"Exp 4 scenarioD15 Protocol A ({int(r['n']):,} rows)",
        comparability_group="H-Exp4: historical task scenarioD15, Protocol A (all transitions)",
        designation="historical (different task)", family="historical")

# ------------------------------------------------------------------ assemble, flag duplicates
df = pd.DataFrame(rows)
df["family"] = [FAMILY_OF.get(v, f) if f != "historical" else "historical (see variant)" for v, f in zip(df["variant"], df["family"])]
df["exp_order"] = df["source_experiment"].map(ORDER)
df["history_window"] = [window_of(c) if g.startswith(("A", "B")) else "" for c, g in zip(df["configuration"], df["comparability_group"])]
# spatial block present iff a token of the "+"-separated configuration is "S" (abbreviation of S-GEO, as in
# H5+S+T) or starts with "S-" (named group). v1.0 tested only the substring "S-" and missed "+S+" (audit 2026-12-17).
_SPATIAL_TOKEN = r"(?:^|\+)S(?:$|\+|-)"
df["has_spatial"] = df["configuration"].str.contains(_SPATIAL_TOKEN, regex=True) & df["comparability_group"].str.startswith(("A", "B"))
df["has_temporal"] = df["configuration"].str.contains(r"\+T") & df["comparability_group"].str.startswith(("A", "B"))
df["strict_is_infinite"] = np.isinf(df["strict_nll"].astype(float))
# ECE_top binning convention of the evaluator that produced the stored value (verified by recomputation from stored
# unified predictions, audit 2026-12-17). Values from different conventions are NOT comparable.
ECE_CONV = {
    "canonical baselines": "10 equal-width bins, [a,b) (src/sequence_models/evaluation_v2.py)",
    "Exp 4": "10 equal-width bins, [a,b) (src/sequence_models/evaluation_v2.py)",
    "Exp 5": "10 equal-width bins, [a,b) (src/sequence_models/evaluation_v2.py)",
    "Exp 5B": "10 equal-width bins, [a,b) (src/sequence_models/evaluation_v2.py)",
    "Exp 6A": "10 equal-width bins, [a,b) (src/sequence_models/evaluation_v2.py)",
    "Exp 6B": "10 equal-width bins, [a,b) (src/sequence_models/evaluation_v2.py)",
    "Exp 6C": "10 equal-width bins, [a,b) (src/sequence_models/evaluation_v2.py)",
    "Exp 7": "10 equal-width bins, [a,b) (src/sequence_models/evaluation_v2.py)",
    "Unified history-only benchmark": "15 equal-width bins, [a,b) via floor(15 conf) (scripts/unified_benchmark/calibration_summary.py)",
    "Exp 8": "15 equal-width bins, (a,b] via np.digitize(right=True) (scripts/spatial_experiment8/evaluate.py)",
    "Exp 9": "15 equal-width bins, (a,b] via np.digitize(right=True) (scripts/spatial_experiment8/evaluate.py)",
    "Exp 10": "15 equal-width bins, (a,b] via np.digitize(right=True) (scripts/spatial_experiment8/evaluate.py)",
}
df["ece_convention"] = np.where(df["ece_top"].notna(), df["source_experiment"].map(ECE_CONV).fillna("unknown"), "")
df["n_metrics"] = df[METRICS].notna().sum(axis=1)
df["metrics_available"] = np.where(df["metrics_available"] == "", np.where(df["n_metrics"] >= 7, "all", "partial"),
                                   df["metrics_available"])
df = df.sort_values(["exp_order"], kind="stable").reset_index(drop=True)
df.insert(0, "record_id", [f"R{i + 1:04d}" for i in range(len(df))])
df["duplicate_of"] = ""


def same(a, b):
    if np.isinf(a["strict_nll"]) and np.isinf(b["strict_nll"]):
        return pd.notna(a["clipped_nll"]) and pd.notna(b["clipped_nll"]) and abs(a["clipped_nll"] - b["clipped_nll"]) < 1e-9
    return abs(a["strict_nll"] - b["strict_nll"]) < 1e-9


keycols = ["variant", "configuration", "replicate", "population"]
for _, grp in df.groupby(keycols, sort=False):
    idx = list(grp.index)
    clusters: list[list[int]] = []
    for i in idx:
        for c in clusters:
            if same(df.loc[i], df.loc[c[0]]):
                c.append(i)
                break
        else:
            clusters.append([i])
    for c in clusters:
        if len(c) == 1:
            continue
        rep = sorted(c, key=lambda i: (-df.loc[i, "n_metrics"], df.loc[i, "exp_order"]))[0]
        for i in c:
            if i != rep:
                df.loc[i, "duplicate_of"] = df.loc[rep, "record_id"]
df["is_unique_result"] = df["duplicate_of"] == ""
df["evaluation_status"] = np.select(
    [df["strict_is_infinite"], df["metrics_available"] == "strict only"],
    ["completed; strict log loss = +inf (exact zero probability on a true class)", "completed; strict log loss only reported"],
    "completed")
cols = ["record_id", "comparability_group", "population", "source_experiment", "source_file", "source_label", "family",
        "variant", "configuration", "history_window", "has_spatial", "has_temporal", "replicate", "designation", "protocol",
        "n_rows", *METRICS, "ece_convention", "n_true_class_zero", "strict_is_infinite", "evaluation_status", "metrics_available",
        "is_unique_result", "duplicate_of", "notes"]
df = df[cols]
# notation standard: a chain conditioning on H_w has order w (never "order-(w-1)"); source labels are quoted
df["protocol"] = df["protocol"].str.replace("unified refit, order-4 back-off",
                                            "unified refit, back-off chain of maximum order 5 (historical label: order-4)",
                                            regex=False)
df.to_csv(OUT / "master_results_all_models_all_variants.csv", index=False)

# ------------------------------------------------------------------ helper tables
TAB.mkdir(parents=True, exist_ok=True)
A = df[df.comparability_group.str.startswith("A")]
Au = A[A.is_unique_result]
summary = {
    "rows_total": int(len(df)), "rows_unique_results": int(df.is_unique_result.sum()),
    "rows_group_A": int(len(A)), "rows_group_A_unique": int(len(Au)),
    "rows_group_B_subset": int(df.comparability_group.str.startswith("B").sum()),
    "rows_historical": int(df.comparability_group.str.startswith("H").sum()),
    "families_group_A": sorted(Au.family.unique().tolist()), "n_families_group_A": int(Au.family.nunique()),
    "variants_group_A": sorted(Au.variant.unique().tolist()), "n_variants_group_A": int(Au.variant.nunique()),
    "n_configurations_group_A": int(Au.configuration.nunique()),
    "n_variant_configuration_pairs_group_A": int(A.groupby(["variant", "configuration"]).ngroups),
    "dedup_rule": ("records are duplicates iff same variant, configuration, replicate and population and strict NLL equal "
                   "within 1e-9 (clipped NLL if both strict values are infinite); representative = most reported "
                   "metrics, then earliest experiment; other metrics (e.g. ECE under a different binning) may differ"),
    "n_duplicate_records_with_different_ece": int(sum(
        1 for _, r in df[df.duplicate_of != ""].iterrows()
        if pd.notna(r.ece_top) and pd.notna(df.set_index("record_id").at[r.duplicate_of, "ece_top"])
        and abs(r.ece_top - df.set_index("record_id").at[r.duplicate_of, "ece_top"]) > 1e-9)),
    "configurations_group_A": sorted(Au.configuration.unique().tolist()),
    "n_infinite_strict_group_A_unique": int(Au.strict_is_infinite.sum()),
}
(TAB / "master_summary.json").write_text(json.dumps(summary, indent=1))

# compact unified comparison: matched protocol (Exp 8/9/10), replicate 0, primary-population
MATCH = A[(A.replicate == 0) & A.source_experiment.isin(["Exp 8", "Exp 9", "Exp 10"])
          & ~A.designation.str.contains("tuning|sensitivity|ablation|polished|historical|re-report of earlier experiment", regex=True)
          | (A.source_experiment.isin(["Exp 9"]) & A.designation.eq("re-report of earlier experiment") & A.variant.isin(["FREQ", "MARKOV", "NB"]))]
COLS = ["none", "H1", "H2", "H5", "H5+S-GEO", "H5+S-GEO+S-VIS", "H5+T", "H5+S+T", "H1+S-GEO", "H2+S-GEO", "H1+T", "H2+T",
        "H1+S+T", "H2+S+T", "S-GEO", "H5+S-DISC-ZONE", "H5+S-DISC-ZP"]
VARS = ["FREQ", "MARKOV", "SMARKOV", "T-MARKOV", "HMM", "NB", "HNB-hist", "HNB-hist-T", "HNB-gauss", "HNB-gauss-T", "MLR",
        "RF-orig", "RF-mix", "XGB", "MLP", "LSTM-fusion", "FusionHead"]
allA = A[A.replicate == 0]
umc = []
for v in VARS:
    rec = {"variant": v, "family": FAMILY_OF[v]}
    for c in COLS:
        sel = allA[(allA.variant == v) & (allA.configuration == c) & allA.source_experiment.isin(["Exp 8", "Exp 9", "Exp 10"])
                   & ~allA.designation.str.contains("tuning|sensitivity|ablation|polished", regex=True)
                   & ~allA.protocol.str.contains("historical tuned", regex=False)]
        if v in ("FREQ", "MARKOV", "NB"):
            sel = allA[(allA.variant == v) & (allA.configuration == c) & (allA.source_experiment == "Unified history-only benchmark")]
        if v == "SMARKOV" and c == "H5+T":
            sel = sel.iloc[0:0]
        rec[c] = sel["strict_nll"].iloc[0] if len(sel) else np.nan
    umc.append(rec)
umc = pd.DataFrame(umc)
umc.to_csv(OUT / "unified_main_comparison.csv", index=False)

# historical-protocol history-only values (unified benchmark) for the window question
hist_only = Au[(Au.source_experiment.isin(["Unified history-only benchmark", "Exp 5", "Exp 5B", "Exp 6A", "Exp 6B", "Exp 6C", "Exp 7", "canonical baselines"]))
               & Au.designation.eq("primary")][["variant", "configuration", "source_experiment", "protocol"] + METRICS]
hist_only.to_csv(TAB / "history_only_tuned_protocol.csv", index=False)

# coverage matrix: variant x configuration (group A, primary-type records)
cfgs = sorted(A.configuration.unique(), key=lambda c: (window_of(c), c))
cov = []
for v in sorted(A.variant.unique()):
    rec = {"variant": v, "family": FAMILY_OF.get(v, "")}
    for c in cfgs:
        sel = A[(A.variant == v) & (A.configuration == c)]
        if not len(sel):
            rec[c] = "not evaluated"
            continue
        des = " / ".join(sorted(set(sel.designation)))
        inf = sel.strict_is_infinite.any()
        if any(k in des for k in ("primary",)):
            s = "evaluated (primary)"
        elif "exploratory" in des or "adapted" in des:
            s = "evaluated (exploratory/adapted)"
        elif "descriptive" in des:
            s = "evaluated (descriptive)"
        else:
            s = "evaluated (" + des.split(" / ")[0] + ")"
        rec[c] = s + ("; strict LL = +inf" if inf and sel.strict_is_infinite.all() else ("; +inf in some records" if inf else ""))
    cov.append(rec)
cov = pd.DataFrame(cov)
# not-applicable annotations from experiment 9's registered compatibility rules
na = pd.read_csv(E9 / "tables/coverage_matrix_final.csv")
na = na[na.status == "not_applicable"][["variant", "feature_configuration", "reason_not_applicable"]]
for _, r in na.iterrows():
    v = {"LSTM": "LSTM-fusion"}.get(r["variant"], r["variant"])
    if v in set(cov.variant) and r["feature_configuration"] in cov.columns:
        i = cov.index[cov.variant == v][0]
        if cov.loc[i, r["feature_configuration"]] == "not evaluated":
            cov.loc[i, r["feature_configuration"]] = "not applicable: " + str(r["reason_not_applicable"])
cov.to_csv(OUT / "model_feature_coverage_matrix.csv", index=False)

print(json.dumps({k: v for k, v in summary.items() if not isinstance(v, list)}, indent=1))
print("families:", summary["families_group_A"])
print("variants:", summary["variants_group_A"])
pd.set_option("display.width", 300)
pd.set_option("display.max_columns", 30)
print(umc.round(4).to_string())
