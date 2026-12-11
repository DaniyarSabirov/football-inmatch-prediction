#!/bin/sh
# Run experiment-9 worker invocations SEQUENTIALLY (one family per process), detached from the terminal.
# Usage: run_queue.sh <queue-name> "<worker args 1>" "<worker args 2>" ...
# Each argument string is passed to run_worker.py. Completed (config, fold) checkpoints are skipped by the
# worker, so re-running a queue resumes it. Environment (e.g. VECLIB_MAXIMUM_THREADS) is inherited.
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT" || exit 1
NAME="$1"; shift
LOGDIR="results/unified_spatial_benchmark_experiment9_2026-12-09/logs"
mkdir -p "$LOGDIR"
echo "$(date '+%F %T') queue $NAME pid $$ start" >> "$LOGDIR/queue_$NAME.out"
for ARGS in "$@"; do
  echo "$(date '+%F %T') queue $NAME: run_worker.py $ARGS" >> "$LOGDIR/queue_$NAME.out"
  # shellcheck disable=SC2086
  .venv/bin/python -u scripts/unified_spatial_experiment9/run_worker.py $ARGS >> "$LOGDIR/queue_$NAME.out" 2>&1
  echo "$(date '+%F %T') queue $NAME: exit $? ($ARGS)" >> "$LOGDIR/queue_$NAME.out"
done
echo "$(date '+%F %T') queue $NAME finished" >> "$LOGDIR/queue_$NAME.out"
