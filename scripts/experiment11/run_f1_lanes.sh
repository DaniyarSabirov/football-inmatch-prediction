#!/bin/zsh
# Experiment 11 F1 / F5: inner-OOF lanes (approved 2026-12-28). Logs in results/.../logs/f1_lane_*.out
cd "$(dirname "$0")/../.."
PY=.venv/bin/python; W=scripts/experiment11/f1_inner_oof.py; L=results/experiment11_audit_behaviour_imbalance_2026-12-28/logs
( export VECLIB_MAXIMUM_THREADS=2 OMP_NUM_THREADS=2; $PY $W --family MARKOV --configs H1 H5 && $PY $W --family MLR --configs H1 H5 ) > $L/f1_lane_count.out 2>&1 &
( $PY $W --family XGB --configs H1 H5 H5+S-GEO H5+S+T ) > $L/f1_lane_xgb.out 2>&1 &
( export E9_TORCH_THREADS=1 OMP_NUM_THREADS=1; $PY $W --family MLP --configs H5+S+T H1 ) > $L/f1_lane_mlp_a.out 2>&1 &
( export E9_TORCH_THREADS=1 OMP_NUM_THREADS=1; $PY $W --family MLP --configs H5+S-GEO H5 ) > $L/f1_lane_mlp_b.out 2>&1 &
( export E9_TORCH_THREADS=1 OMP_NUM_THREADS=1; $PY $W --family MLP --configs H5+S+T --replicate 1 && $PY $W --family MLP --configs H5+S+T --replicate 2 ) > $L/f1_lane_mlp_seeds.out 2>&1 &
wait
echo "F1 lanes finished"
