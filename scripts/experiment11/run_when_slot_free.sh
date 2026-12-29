#!/bin/zsh
# Run a command only when fewer than MAX (default 3) heavy experiment-11 workers are running (memory cap).
cd "$(dirname "$0")/../.."
MAX=${MAX:-3}
sleep 60
while [ $(pgrep -f "Python scripts/experiment11/(f1_inner_oof|f2_rf_temporal|f3_markov_smoothing|f4_nb_dedup|calibration_deep|f1_decision_layer|evaluate_phase2)" | wc -l) -ge $MAX ]; do sleep 60; done
"$@"
