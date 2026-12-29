r"""Experiment-9 benchmark registry: feature configurations x model families/variants (single source of truth).

Two independent dimensions:

* **Feature configuration** (what the model sees): a history window H_w (w in {1, 2, 5}; w = 0 means no
  history) plus a set of spatial representations of the current snapshot s_t. Continuous groups come from the
  audited experiment-8 registry (S-ACTOR, S-LOCAL, S-DIRECTIONAL, S-SHAPE, S-VIS; S-GEO = the first four).
  Discrete representations (S-DISC-*) are separately named functions q(s_t) for count-based families.
  Temporal representations are an empty dimension today (``temporal``); future experiments add entries.

* **Model family / variant** (how the model maps inputs to P(e_{t+1} = k | ...)). Every variant declares
  which representation kinds it can consume. ``compatibility(variant, feature)`` decides mathematically
  whether a cell exists and returns the reason when it does not; the coverage matrix is generated from it,
  so a newly registered feature configuration automatically appears for every compatible variant.

Notation: H1 = (e_t), H2 = (e_{t-1}, e_t), H5 = (e_{t-4}, ..., e_t); <START> pads before the sequence start.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product

import yaml

from src.spatial_experiment8.registry import ALL_GROUPS, GEO_GROUPS, columns_of
from src.utils.paths import PROJECT_ROOT

CONFIG_PATH = PROJECT_ROOT / "configs/unified_spatial_benchmark_experiment9_v1.yaml"
TASK_VERSION = "actions15_360current_v1"
DATASET_VERSION = "actions15_360current_v1 / Tier B 304 matches / 690,147 rows"
FOLD_ASSIGNMENT = "experiment 2 scenarioD15 5 match-grouped folds (unified benchmark manifest)"


def load_config() -> dict:
    return yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))


# ============================================================================ feature configurations
@dataclass(frozen=True)
class FeatureConfig:
    name: str
    window: int                          # 0 = no history
    spatial: tuple[str, ...] = ()        # continuous groups (experiment-8 registry)
    discrete: str | None = None          # S-DISC-* representation (count-based families only)
    temporal: tuple[str, ...] = ()       # reserved for future temporal feature sets (empty in experiment 9)
    kind: str = "primary"                # primary | discrete | exploratory

    @property
    def has_history(self) -> bool:
        return self.window > 0

    @property
    def has_continuous_spatial(self) -> bool:
        return bool(self.spatial)

    @property
    def spatial_columns(self) -> list[str]:
        return columns_of(list(self.spatial)) if self.spatial else []

    @property
    def category(self) -> str:
        if self.name == "none":
            return "no input"
        if self.discrete:
            return "history + discrete spatial" if self.window else "discrete spatial only"
        if not self.spatial:
            return "history only"
        if not self.window:
            return "spatial only"
        return "history + complete spatial" if "S-GEO" in self.spatial else "history + single group"


def _name(window: int, groups: tuple[str, ...]) -> str:
    parts = ([f"H{window}"] if window else []) + list(groups)
    return "+".join(parts)


def feature_configurations(cfg: dict | None = None) -> dict[str, FeatureConfig]:
    """The registered 31-cell continuous matrix (generated, never hand-listed)."""
    cfg = cfg or load_config()
    fm = cfg["feature_matrix"]
    out: dict[str, FeatureConfig] = {}
    for w in fm["windows"]:
        out[_name(w, ())] = FeatureConfig(_name(w, ()), w)
    for groups in fm["spatial_only"]:
        g = tuple(groups)
        out[_name(0, g)] = FeatureConfig(_name(0, g), 0, g)
    for w, g in product(fm["windows"], fm["single_groups"]):
        out[_name(w, (g,))] = FeatureConfig(_name(w, (g,)), w, (g,))
    for w, groups in product(fm["windows"], fm["complete_sets"]):
        g = tuple(groups)
        out[_name(w, g)] = FeatureConfig(_name(w, g), w, g)
    for fc in out.values():
        unknown = set(fc.spatial) - set(ALL_GROUPS) - {"S-GEO"}
        if unknown:
            raise KeyError(f"{fc.name}: unknown groups {unknown}")
    return out


def discrete_configurations(cfg: dict | None = None) -> dict[str, FeatureConfig]:
    """S-DISC configurations of the count-based families: q alone and H_w + q (w = 1, 2, 5)."""
    cfg = cfg or load_config()
    out = {}
    for q in cfg["discrete_spatial"]:
        for w in [0] + list(cfg["feature_matrix"]["windows"]):
            n = _name(w, (q,))
            out[n] = FeatureConfig(n, w, (), q, kind="discrete")
    return out


def logo_configurations(base: str = "H5+S-GEO+S-VIS") -> dict[str, FeatureConfig]:
    """Leave-one-group-out of the full configuration (exploratory)."""
    w = int(base.split("+")[0][1:])
    out = {}
    for g in ALL_GROUPS:
        keep = tuple(x for x in ALL_GROUPS if x != g)
        n = f"{base}-minus-{g}"
        out[n] = FeatureConfig(n, w, keep, kind="exploratory")
    return out


# ============================================================================ families and variants
@dataclass(frozen=True)
class Variant:
    code: str                    # identifier used in file names, e.g. "RF-mix"
    family: str                  # model family, e.g. "Random Forest"
    family_code: str
    description: str
    history: bool                # can consume H_w
    continuous_spatial: bool     # can consume continuous s_t
    discrete_spatial: bool       # can consume q(s_t)
    needs_history: bool = False  # e.g. Markov / LSTM sequence branch
    status: str = "canonical"    # canonical | adapted | exploratory_adapted | historical
    spatial_only_comparator: str | None = None
    notes: str = ""
    reuse: tuple[str, ...] = field(default_factory=tuple)


VARIANTS: dict[str, Variant] = {v.code: v for v in [
    Variant("FREQ", "Empirical Frequency", "FREQ", "unconditional class frequency p_k = (N_k + 1)/(N + K)",
            False, False, False, notes="unconditional by definition: no history and no spatial cell exists"),
    Variant("MARKOV", "Markov Chain", "MARKOV", "back-off Markov chain of maximum order w on H_w (unified benchmark)",
            True, False, False, needs_history=True, reuse=("unified_benchmark",),
            notes="a count model over discrete contexts; continuous s_t has no count representation -> SMARKOV"),
    Variant("SMARKOV", "Markov Chain", "MARKOV", "spatially conditioned back-off Markov chain P(e_{t+1} | H_w, q(s_t))",
            True, False, True, status="adapted",
            notes="uses discrete q(s_t) (S-DISC), not the continuous S-GEO representation"),
    Variant("MLR", "Multinomial Logistic Regression", "MLR", "softmax regression on [one-hot(H_w); phi(s_t)]",
            True, True, False, reuse=("experiment8",)),
    Variant("XGB", "XGBoost", "XGB", "multi:softprob gradient-boosted trees on [one-hot(H_w); s_t]",
            True, True, False, reuse=("experiment8",)),
    Variant("MLP", "Multilayer Perceptron", "MLP", "MLP [128, 64] on [one-hot(H_w); phi(s_t)]", True, True, False),
    Variant("LSTM", "Long Short-Term Memory", "LSTM",
            "late fusion: u_t = [LSTM(H_w); phi(s_t)] -> 64 ReLU -> 15 logits", True, True, False, needs_history=True,
            spatial_only_comparator="FusionHead",
            notes="without a sequence input there is no LSTM; spatial-only cells use FusionHead"),
    Variant("FusionHead", "Long Short-Term Memory", "LSTM",
            "the LSTM-fusion classification head on phi(s_t) alone (no sequence branch; NOT an LSTM)",
            False, True, False, status="adapted"),
    Variant("RF-orig", "Random Forest", "RF", "200-tree random forest, unsmoothed leaf-frequency probabilities",
            True, True, False),
    Variant("RF-mix", "Random Forest", "RF", "same forest, p = (1 - lambda) p_RF + lambda pi (lambda by OOB, training only)",
            True, True, False),
    Variant("NB", "Naive Bayes", "NB", "categorical naive Bayes on H_w (unified benchmark)", True, False, False,
            needs_history=True, reuse=("unified_benchmark",),
            notes="categorical likelihoods only; continuous s_t requires the hybrid model -> HNB-hist / HNB-gauss"),
    Variant("HNB-hist", "Naive Bayes", "NB", "hybrid NB: categorical history + histogram / categorical spatial likelihoods",
            True, True, False, status="adapted"),
    Variant("HNB-gauss", "Naive Bayes", "NB", "hybrid NB with Gaussian continuous likelihoods (sensitivity variant)",
            True, True, False, status="adapted"),
    Variant("HNB-hist-T", "Naive Bayes", "NB", "HNB-hist with temperature scaling p ~ exp(z / T); T fitted on the "
            "inner-CV out-of-fold predictions (training only). Registered after the fold-0 smoke run showed severe "
            "over-confidence (calibration variant)", True, True, False, status="adapted"),
    Variant("HNB-gauss-T", "Naive Bayes", "NB", "HNB-gauss with the same inner-CV temperature scaling", True, True, False,
            status="adapted"),
    Variant("HMM", "Hidden Markov Model", "HMM",
            "categorical HMM (8 states), windowed forward filtering over H_w; optional zone emission (S-DISC-ZONE)",
            True, False, True, needs_history=True, status="exploratory_adapted",
            notes="historical HMMs (pilot / v2) used another taxonomy and population and are never imported"),
]}


def compatibility(variant: Variant, fc: FeatureConfig) -> tuple[bool, str]:
    """(applicable, reason). Pure function of the declared capabilities."""
    if fc.name == "none":
        return (True, "") if variant.code == "FREQ" else (False, "empty input (only the unconditional frequency has no input)")
    if variant.code == "FREQ":
        return False, "unconditional frequency uses no inputs by definition (a spatial version would not be unconditional)"
    if fc.temporal:
        return False, "temporal representations are not registered for any family in experiment 9"
    if fc.discrete:
        if not variant.discrete_spatial:
            return False, "discrete S-DISC representations are registered only for the count-based adapted families"
        if variant.code == "HMM" and fc.discrete != "S-DISC-ZONE":
            return False, "the HMM zone emission is registered for S-DISC-ZONE only"
        if variant.needs_history and not fc.has_history:
            return False, "the model needs an event sequence (no history in this configuration)"
        return True, ""
    if fc.has_continuous_spatial and not variant.continuous_spatial:
        alt = {"MARKOV": "SMARKOV with S-DISC", "NB": "HNB-hist / HNB-gauss", "HMM": "HMM + S-DISC-ZONE",
               "SMARKOV": "S-DISC configurations"}.get(variant.code, "-")
        return False, f"count model over discrete states; continuous s_t has no exact discrete equivalent (adapted model: {alt})"
    if fc.has_history and not variant.history:
        return False, "variant has no history input (spatial-only comparator)"
    if not fc.has_history and variant.needs_history:
        comp = variant.spatial_only_comparator
        return False, "no event sequence in a spatial-only configuration" + (f" (comparator: {comp})" if comp else "")
    if not fc.has_history and not fc.has_continuous_spatial:
        return False, "empty input"
    if variant.code == "SMARKOV" and not fc.discrete:
        return False, "SMARKOV without q(s_t) is the original Markov chain (cell = MARKOV)"
    if variant.code == "HMM" and fc.discrete is None and fc.has_continuous_spatial:
        return False, "continuous Gaussian HMM emissions failed historically (experiment 1); only S-DISC-ZONE"
    return True, ""


def all_configurations(cfg: dict | None = None) -> dict[str, FeatureConfig]:
    cfg = cfg or load_config()
    return {"none": FeatureConfig("none", 0, kind="baseline"), **feature_configurations(cfg), **discrete_configurations(cfg)}


def coverage_cells(cfg: dict | None = None):
    """Every (variant, feature configuration) cell with applicability and reason."""
    cfg = cfg or load_config()
    rows = []
    for v in VARIANTS.values():
        for fc in all_configurations(cfg).values():
            ok, why = compatibility(v, fc)
            rows.append({"variant": v.code, "family": v.family, "feature_configuration": fc.name,
                         "feature_category": fc.category, "window": fc.window, "spatial": "+".join(fc.spatial),
                         "discrete": fc.discrete or "", "temporal": "+".join(fc.temporal), "applicable": ok,
                         "reason_not_applicable": why, "variant_status": v.status,
                         "matrix": "S-DISC" if fc.discrete else "continuous"})
    return rows


def cell_id(variant: str, feature: str) -> str:
    return f"{variant}|{feature}"


__all__ = ["FeatureConfig", "Variant", "VARIANTS", "feature_configurations", "discrete_configurations",
           "logo_configurations", "compatibility", "coverage_cells", "all_configurations", "cell_id", "load_config",
           "GEO_GROUPS", "ALL_GROUPS", "TASK_VERSION", "DATASET_VERSION", "FOLD_ASSIGNMENT"]
