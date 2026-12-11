#!/bin/sh
# Slot D (added 2026-12-09 18:40 to balance wall-clock): LSTM sensitivity arms start when slot C (HNB, MLP) has
# finished, in parallel with the LSTM primary queue. Never runs a cell that slot B runs (slot B now = LSTM primary only).
# Usage: run_schedule_d.sh <slot-C scheduler pid>
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT" || exit 1
LOG=results/unified_spatial_benchmark_experiment9_2026-12-09/logs/schedule.out
echo "$(date '+%F %T') slot D: start (waiting for pid $1)" >> "$LOG"
while kill -0 "$1" 2>/dev/null; do sleep 60; done
echo "$(date '+%F %T') slot D: LSTM sensitivity queue" >> "$LOG"
L='H5+S-GEO+S-VIS-minus-S-ACTOR H5+S-GEO+S-VIS-minus-S-LOCAL H5+S-GEO+S-VIS-minus-S-DIRECTIONAL H5+S-GEO+S-VIS-minus-S-SHAPE H5+S-GEO+S-VIS-minus-S-VIS'
sh scripts/unified_spatial_experiment9/run_queue.sh lstm_sens \
  "--family LSTM --arm tuning_sensitivity --candidate 0 --configs H5 H5+S-GEO" \
  "--family LSTM --arm tuning_sensitivity --candidate 2 --configs H5 H5+S-GEO" \
  "--family LSTM --arm seed_sensitivity --replicate 1 --configs H5 H5+S-GEO" \
  "--family LSTM --arm seed_sensitivity --replicate 2 --configs H5 H5+S-GEO" \
  "--family LSTM --arm exploratory --configs $L"
echo "$(date '+%F %T') slot D: finished" >> "$LOG"
