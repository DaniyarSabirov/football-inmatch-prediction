#!/bin/zsh
# Experiment 11 master queue for the approved F1-F5 runs (relaunched 2026-12-28 ~21:45 after the swap/disk incident).
# Three lanes, at most three heavy processes. Every worker resumes and never overwrites completed outputs.
cd "$(dirname "$0")/../.."
PY=.venv/bin/python; L=results/experiment11_audit_behaviour_imbalance_2026-12-28/logs
( $PY scripts/experiment11/f1_inner_oof.py --family XGB --configs H1 H5 H5+S-GEO H5+S+T >> $L/f1_lane_xgb.out 2>&1 ) &
( export E9_TORCH_THREADS=1 OMP_NUM_THREADS=1
  $PY scripts/experiment11/f1_inner_oof.py --family MLP --configs H5+S+T H1 H5+S-GEO H5 >> $L/f1_lane_mlp_a.out 2>&1
  $PY scripts/experiment11/f1_inner_oof.py --family MLP --configs H5+S+T --replicate 1 >> $L/f1_lane_mlp_seeds.out 2>&1
  $PY scripts/experiment11/f1_inner_oof.py --family MLP --configs H5+S+T --replicate 2 >> $L/f1_lane_mlp_seeds.out 2>&1 ) &
( export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=2
  $PY scripts/experiment11/f1_inner_oof.py --family MLR --configs H5 >> $L/f1_lane_count.out 2>&1
  $PY scripts/experiment11/f3_markov_smoothing.py >> $L/f3_markov.out 2>&1
  $PY scripts/experiment11/f4_nb_dedup.py >> $L/f4_nb.out 2>&1
  E9_RF_NJOBS=3 $PY scripts/experiment11/f2_rf_temporal.py >> $L/f2_rf.out 2>&1 ) &
wait
echo "master queue finished $(date)" >> $L/master_queue.done
