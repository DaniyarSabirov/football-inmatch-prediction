r"""Central registry: classes, feature configurations, model families, historical names.

Notation. :math:`e_t` is the current canonical event (position ``seq_pos`` = t in its
(match, period) sequence), :math:`e_{t+1}` the target, :math:`K = 15`. A feature
configuration ``H<w>`` is the *window* of the :math:`w` most recent canonical events up to and
including the current one,

.. math:: x_t^{(w)} = (e_{t-w+1}, \dots, e_{t-1}, e_t),

where positions before the start of the sequence hold the padding symbol ``<START>`` (id 15).
So H1 uses the current event only, H2 adds one previous event and H5 four previous events.
Only event TYPES (class ids) enter; no time, space, team, player or outcome information.

The window is built by ``src.sequence_models.event_history.history_ids`` (experiment 5's
builder, imported unchanged): all historical H5 models (XGB/MLR/MLP/LSTM/RF) used it, so a
common builder guarantees the same observed events for every model family.

Representation per model family (information-equivalent, see ``feature_definitions.md``):
- one-hot blocks (``event_history.encode``): e_t over 15 classes, each lag over 16 symbols;
  H1 = 15 columns, H2 = 31, H5 = 79 (XGBoost, MLR, MLP, RF);
- categorical integer tuple (Markov chain, Naive Bayes);
- (w, 16) one-hot sequence, oldest first (LSTM).
"""

from __future__ import annotations

from dataclasses import dataclass

from src.sequence_models.canonical_task import CLASSES, K
from src.sequence_models.event_history import N_CATEGORIES, PAD

SHOT = CLASSES.index("Shot")


@dataclass(frozen=True)
class FeatureConfig:
    name: str            # standardized name
    window: int          # number of observed events incl. the current one
    description: str

    @property
    def n_previous(self) -> int:
        return self.window - 1

    @property
    def one_hot_width(self) -> int:
        return K + N_CATEGORIES * self.n_previous


FEATURES: dict[str, FeatureConfig] = {
    "H1": FeatureConfig("H1", 1, "current event type only: x_t = (e_t)"),
    "H2": FeatureConfig("H2", 2, "current and previous event type: x_t = (e_{t-1}, e_t)"),
    "H5": FeatureConfig("H5", 5, "current and four previous event types: x_t = (e_{t-4}, ..., e_t)"),
}

# Model families (standardized names) -> short code used in file / column names.
FAMILIES = {
    "Empirical Frequency": "FREQ",
    "Markov Chain": "MARKOV",
    "Multinomial Logistic Regression": "MLR",
    "XGBoost": "XGB",
    "Multilayer Perceptron": "MLP",
    "Long Short-Term Memory": "LSTM",
    "Random Forest": "RF",
    "Naive Bayes": "NB",
}
FAMILY_OF_CODE = {v: k for k, v in FAMILIES.items()}

# Historical label -> (family code, feature configuration, source)
HISTORICAL_NAMES = {
    "frequency": ("FREQ", "none", "canonical baselines 2026-11-19 / exp. 5 file"),
    "markov1": ("MARKOV", "H1", "canonical baselines 2026-11-19 / exp. 5 file"),
    "markov2": ("MARKOV", "H2", "canonical baselines 2026-11-19 / exp. 5 file"),
    "logistic_F0": ("MLR", "H1", "canonical baselines 2026-11-19 / exp. 5 file"),
    "XGB-F0": ("XGB", "H1", "experiment 5"),
    "XGB-H2": ("XGB", "H2", "experiment 5B"),
    "XGB-H5": ("XGB", "H5", "experiment 5"),
    "MLR-H5": ("MLR", "H5", "experiment 6A"),
    "MLP-H5": ("MLP", "H5", "experiment 6B"),
    "LSTM-H5": ("LSTM", "H5", "experiment 6C"),
    "RF-H5": ("RF", "H5", "experiment 7"),
}


def config_name(family_code: str, feature: str) -> str:
    """Identifier of one model-feature combination, e.g. ``XGB|H2`` (never a family name)."""
    return f"{family_code}|{feature}"


__all__ = ["CLASSES", "K", "PAD", "N_CATEGORIES", "SHOT", "FeatureConfig", "FEATURES", "FAMILIES", "FAMILY_OF_CODE",
           "HISTORICAL_NAMES", "config_name"]
