#!/bin/zsh
# Experiment 11 phase 2 queue (after the memory/swap incident of 2026-12-28 ~21:40): at most 3 heavy processes.
# Lane Q1 waits for the count/MLR F1 lane, then F3 -> F4 -> F2 (RF). Lane Q2 waits for MLP lane a, then the remaining
# MLP inner-OOF configurations and the F5 seeds. All workers are resumable and never overwrite completed outputs.
cd "$(dirname "$0")/../.."
PY=.venv/bin/python; L=results/experiment11_audit_behaviour_imbalance_2026-12-28/logs
( while kill -0 $1 2>/dev/null; do sleep 30; done
  export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
  $PY scripts/experiment11/f3_markov_smoothing.py >> $L/f3_markov.out 2>&1
  $PY scripts/experiment11/f4_nb_dedup.py >> $L/f4_nb.out 2>&1
  E9_RF_NJOBS=3 $PY scripts/experiment11/f2_rf_temporal.py >> $L/f2_rf.out 2>&1 ) &
( while kill -0 $2 2>/dev/null; do sleep 30; done
  export E9_TORCH_THREADS=1 OMP_NUM_THREADS=1
  $PY scripts/experiment11/f1_inner_oof.py --family MLP --configs H5+S-GEO H5 >> $L/f1_lane_mlp_b.out 2>&1
  $PY scripts/experiment11/f1_inner_oof.py --family MLP --configs H5+S+T --replicate 1 >> $L/f1_lane_mlp_seeds.out 2>&1
  $PY scripts/experiment11/f1_inner_oof.py --family MLP --configs H5+S+T --replicate 2 >> $L/f1_lane_mlp_seeds.out 2>&1 ) &
wait
echo "phase 2 queue finished"
