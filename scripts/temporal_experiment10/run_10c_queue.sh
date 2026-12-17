#!/bin/sh
# Experiment 10C queue runner (approved 2026-12-16). Two queues, one family per process, at most 2 workers.
#   queue A: MLR (long, L-BFGS)                       queue B: MLP, LSTM, XGB, T-MARKOV
# Confirmatory cells first. Every task is resumable (completed checkpoints are skipped by the worker).
# Pressure guard: before each task, wait while swap use exceeds SWAP_LIMIT_MB AND the other queue is busy
# (effectively serialises the two workers under memory pressure). A failed task is logged and the queue moves on.
# Usage: sh scripts/temporal_experiment10/run_10c_queue.sh A|B
set -u
cd "$(dirname "$0")/../.." || exit 1
Q="$1"
LOGD=results/temporal_features_experiment10_2026-12-15/logs/10c
mkdir -p "$LOGD"
SWAP_LIMIT_MB=6500
echo $$ > "$LOGD/queue_$Q.pid"
other() { [ "$Q" = A ] && echo B || echo A; }

swap_mb() { sysctl -n vm.swapusage | sed -E 's/.*used = ([0-9.]+)M.*/\1/' | cut -d. -f1; }
other_busy() { p=$(cat "$LOGD/queue_$(other).busy" 2>/dev/null); [ -n "$p" ] && kill -0 "$p" 2>/dev/null; }

guard() {
  n=0
  while [ "$(swap_mb)" -gt "$SWAP_LIMIT_MB" ] && other_busy; do
    [ $((n % 10)) -eq 0 ] && echo "[$(date '+%F %T')] queue $Q: swap $(swap_mb) MB > $SWAP_LIMIT_MB and queue $(other) busy; waiting" >> "$LOGD/queue_$Q.log"
    n=$((n + 1)); sleep 60
  done
}

run() {   # run <label> <env...> -- <worker args...>
  label="$1"; shift
  envs=""
  while [ "$1" != "--" ]; do envs="$envs $1"; shift; done; shift
  guard
  echo "[$(date '+%F %T')] queue $Q: start $label" >> "$LOGD/queue_$Q.log"
  env $envs .venv/bin/python -u scripts/temporal_experiment10/run_worker.py "$@" >> "$LOGD/$label.out" 2>&1 &
  wp=$!
  echo "$wp" > "$LOGD/queue_$Q.busy"
  wait "$wp"; rc=$?
  : > "$LOGD/queue_$Q.busy"
  echo "[$(date '+%F %T')] queue $Q: end $label exit $rc" >> "$LOGD/queue_$Q.log"
}

F="--folds 0 1 2 3 4"
if [ "$Q" = A ]; then
  run MLR_H5_S_T     VECLIB_MAXIMUM_THREADS=4 -- --family MLR --arm primary --configs H5+S+T $F
  run MLR_H1_T       VECLIB_MAXIMUM_THREADS=4 -- --family MLR --arm primary --configs H1+T $F
  run MLR_H2_T       VECLIB_MAXIMUM_THREADS=4 -- --family MLR --arm primary --configs H2+T $F
  run MLR_H1_S_T     VECLIB_MAXIMUM_THREADS=4 -- --family MLR --arm primary --configs H1+S+T $F
  run MLR_H2_S_T     VECLIB_MAXIMUM_THREADS=4 -- --family MLR --arm primary --configs H2+S+T $F
else
  # confirmatory neural cells (replicate 0)
  run MLP_H5         E9_TORCH_THREADS=1 -- --family MLP --arm primary --configs H5+T H5+S+T $F
  run LSTM_H5        E9_TORCH_THREADS=2 -- --family LSTM --arm primary --configs H5+T H5+S+T $F
  # remaining XGB cells: core, E3, design C
  run XGB_core       -- --family XGB --arm primary --configs H1+T H2+T H1+S+T H2+S+T $F
  run XGB_E3         -- --family XGB --arm primary --configs H5+S+T-CLOCK H5+S+T-GAP $F
  run XGB_designC    -- --family XGB --arm primary --configs "H1+T^(5)" "H2+T^(5)" $F
  # remaining neural core cells
  run MLP_H1H2       E9_TORCH_THREADS=1 -- --family MLP --arm primary --configs H1+T H2+T H1+S+T H2+S+T $F
  run LSTM_H1H2      E9_TORCH_THREADS=2 -- --family LSTM --arm primary --configs H1+T H2+T H1+S+T H2+S+T $F
  # neural seed replicates (descriptive)
  run MLP_seed1      E9_TORCH_THREADS=1 -- --family MLP --arm primary --configs H5+T H5+S+T $F --replicate 1
  run MLP_seed2      E9_TORCH_THREADS=1 -- --family MLP --arm primary --configs H5+T H5+S+T $F --replicate 2
  run LSTM_seed1     E9_TORCH_THREADS=2 -- --family LSTM --arm primary --configs H5+T H5+S+T $F --replicate 1
  run LSTM_seed2     E9_TORCH_THREADS=2 -- --family LSTM --arm primary --configs H5+T H5+S+T $F --replicate 2
  # exploratory T-MARKOV
  run TMARKOV        -- --family T-MARKOV --arm primary --configs H1+T H2+T H5+T $F
fi
echo "[$(date '+%F %T')] queue $Q: finished" >> "$LOGD/queue_$Q.log"
: > "$LOGD/queue_$Q.busy"
