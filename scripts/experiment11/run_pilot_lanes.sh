#!/bin/zsh
# Experiment 11 pilot: three single-thread MLP lanes (registered plan: configs/experiment11_pilot_v1.yaml).
cd "$(dirname "$0")/../.."
export E9_TORCH_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
PY=.venv/bin/python
W=scripts/experiment11/run_pilot_mlp.py
L=results/experiment11_audit_behaviour_imbalance_2026-12-28/logs
( for a in w0.5 w1.0; do $PY $W --arm $a --configs H5+S+T H5 H1; done ) > $L/lane_A.out 2>&1 &
( for a in us0.5 focal2 wd0 wd1e-3; do $PY $W --arm $a --configs H5+S+T; done
  for a in frac0.25 frac0.5; do $PY $W --arm $a --configs H5+S+T H5; done ) > $L/lane_B.out 2>&1 &
( $PY $W --arm base --configs FLAT:H5+S+T FLAT:H5+S+T-noCur FLAT:H5 FLAT:H5-noCur FLAT:S+T5 FLAT:T5
  $PY $W --arm base --configs PROXY:lags1-4 PROXY:S PROXY:T5 PROXY:S+T5 PROXY:lags+S+T5 ) > $L/lane_C.out 2>&1 &
wait
echo "all lanes finished"
