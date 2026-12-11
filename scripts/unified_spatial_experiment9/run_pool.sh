#!/bin/sh
# Pool of N lock-aware workers sharing ONE queue (performance amendment 2026-12-09): each member runs the same
# sequence of worker invocations; fold claims (common.claim) guarantee that no fold is trained twice and members
# skip folds that are claimed or finished. Results do not depend on which member trains a fold.
# Usage: run_pool.sh <name> <n_members> "<worker args 1>" ["<worker args 2>" ...]   (env e.g. E9_TORCH_THREADS=1)
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT" || exit 1
NAME="$1"; N="$2"; shift 2
i=1
while [ "$i" -le "$N" ]; do
  sh scripts/unified_spatial_experiment9/run_queue.sh "${NAME}_$i" "$@" &
  sleep 20                                   # stagger: members claim different folds
  i=$((i + 1))
done
wait
