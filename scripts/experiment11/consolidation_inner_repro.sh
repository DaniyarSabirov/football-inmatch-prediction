#!/bin/zsh
# Consolidation check (2026-12-29): re-train the complete inner OOF of outer fold 0 for three families into a scratch
# root and compare bitwise with the stored F1 inner OOF (shows every inner model used exactly the stated protocol / data).
cd "$(dirname "$0")/../.."
export E11_F1_OUT=$1
.venv/bin/python scripts/experiment11/f1_inner_oof.py --family MARKOV --configs H5 --outer 0
.venv/bin/python scripts/experiment11/f1_inner_oof.py --family XGB --configs H5 --outer 0
E9_TORCH_THREADS=1 .venv/bin/python scripts/experiment11/f1_inner_oof.py --family MLP --configs H1 --outer 0
for c in MARKOV/H5 XGB/H5 MLP/H1; do
  .venv/bin/python -c "import numpy as np,sys; a=np.load('$1/$c/outer0/proba.npy'); b=np.load('data/interim/experiment11/f1_inner/$c/outer0/proba.npy'); r1=np.load('$1/$c/outer0/row_id.npy'); r2=np.load('data/interim/experiment11/f1_inner/$c/outer0/row_id.npy'); print('$c', 'bitwise', a.dtype==b.dtype and np.array_equal(a,b) and np.array_equal(r1,r2), 'max|d|', float(np.abs(a.astype(float)-b.astype(float)).max()))"
done
