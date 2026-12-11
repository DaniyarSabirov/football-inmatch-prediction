#!/bin/sh
# Experiment-9 slot scheduler: chains queues so that at most two heavy workers plus one light/medium worker run
# at once (8 GB machine). Each slot waits for the previous queue's pid, then starts the next queue. All queues
# resume from verified per-fold checkpoints, so re-running this script never duplicates finished work.
# Usage: run_schedule.sh A <wait-pid> | B <wait-pid> | C <wait-pid>   (wait-pid may be 0)
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT" || exit 1
Q=scripts/unified_spatial_experiment9/run_queue.sh
LOG=results/unified_spatial_benchmark_experiment9_2026-12-09/logs/schedule.out
SLOT="$1"; WAIT="$2"
say() { echo "$(date '+%F %T') slot $SLOT: $*" >> "$LOG"; }
waitpid() { while [ "$1" != 0 ] && kill -0 "$1" 2>/dev/null; do sleep 60; done; }
say "start (waiting for pid $WAIT)"
waitpid "$WAIT"
case "$SLOT" in
  A)  # non-torch heavy: resume the paused MLR worker, then RF
      MLRQ="$3"; MLRW="$4"
      if [ -n "$MLRW" ] && kill -0 "$MLRW" 2>/dev/null; then say "resume MLR worker $MLRW"; kill -CONT "$MLRW"; fi
      waitpid "${MLRQ:-0}"
      say "RF queue"
      sh $Q rf "--family RF" "--family RF --arm exploratory" "--family RF --arm rf_lambda_inner_cv --configs H5 H5+S-GEO"
      ;;
  B)  # torch heavy: LSTM sensitivity arms after the primary LSTM queue
      say "LSTM sensitivity queue"
      sh $Q lstm_sens "--family LSTM --arm tuning_sensitivity --candidate 0 --configs H5 H5+S-GEO" \
        "--family LSTM --arm tuning_sensitivity --candidate 2 --configs H5 H5+S-GEO" \
        "--family LSTM --arm seed_sensitivity --replicate 1 --configs H5 H5+S-GEO" \
        "--family LSTM --arm seed_sensitivity --replicate 2 --configs H5 H5+S-GEO" \
        "--family LSTM --arm exploratory --configs H5+S-GEO+S-VIS-minus-S-ACTOR H5+S-GEO+S-VIS-minus-S-LOCAL H5+S-GEO+S-VIS-minus-S-DIRECTIONAL H5+S-GEO+S-VIS-minus-S-SHAPE H5+S-GEO+S-VIS-minus-S-VIS"
      ;;
  C)  # light/medium: HNB, then MLP (torch, ~1 GB) and its arms
      say "HNB + MLP queue"
      sh $Q hnb "--family HNB" "--family HNB --arm exploratory"
      sh $Q mlp "--family MLP" \
        "--family MLP --arm tuning_sensitivity --candidate 0 --configs H5 H5+S-GEO" \
        "--family MLP --arm tuning_sensitivity --candidate 2 --configs H5 H5+S-GEO" \
        "--family MLP --arm seed_sensitivity --replicate 1 --configs H5 H5+S-GEO" \
        "--family MLP --arm seed_sensitivity --replicate 2 --configs H5 H5+S-GEO" \
        "--family MLP --arm exploratory"
      ;;
esac
say "finished"
