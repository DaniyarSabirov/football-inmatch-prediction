#!/bin/zsh
# Sequential phase runner for experiment 8 (keeps at most 3 training processes on the 8 GB machine).
# Usage: run_chain.sh <pid-to-wait-for> <log-name> <run_training.py args...>
# Waits until the given process has exited, then runs one training worker (resumable; skips verified checkpoints).
cd "$(dirname "$0")/../.."
WAIT=$1; NAME=$2; shift 2
while kill -0 "$WAIT" 2>/dev/null; do sleep 60; done
exec .venv/bin/python -u scripts/spatial_experiment8/run_training.py "$@" > "results/spatial_features_experiment8_2026-12-08/logs/$NAME.out" 2>&1
