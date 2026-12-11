# Runtime incident 2026-12-08 16:28 — Python SIGSEGV in libomp (duplicate OpenMP runtimes)

## What crashed
- **macOS report:** `~/Library/Logs/DiagnosticReports/Python-2026-12-08-162830.ips`
  - Python 3.11.1 (ARM64), PID 38494, parent `zsh`;
  - `EXC_BAD_ACCESS (SIGSEGV)`, `KERN_INVALID_ADDRESS at 0x10`.
  - The faulting thread is an OpenMP worker: `__kmp_launch_worker → __kmp_fork_barrier →
    __kmp_hyper_barrier_release → kmp_flag_64::wait → __kmp_suspend_64` in `libomp.dylib`.
- **Process:** an ad hoc *timing benchmark* that I (the assistant) ran at 16:28 from the shell. It
  was not part of the experiment pipeline. It imported `src/spatial_experiment8/models.py`, which at
  that time imported xgboost and scikit-learn at module level. It then ran a torch CPU
  `cross_entropy(...).backward()` loop. The torch line of that benchmark never printed. That is
  the crash.
- **Three different OpenMP runtimes** were loaded in that process (`usedImages` of the report):
  - `sklearn/.dylibs/libomp.dylib`: scikit-learn's bundled copy;
  - `/opt/homebrew/opt/libomp/lib/libomp.dylib` (23.1.6): linked by `libxgboost.dylib` through `@rpath`;
  - `torch/lib/libomp.dylib`: torch's bundled copy, linked by `libtorch_cpu.dylib` through `@loader_path`.

## Was the experiment affected?
- **No training had started.** No checkpoint or prediction file existed.
- **Spatial feature table:** `data/interim/spatial_features_experiment8/spatial_features.parquet`.
  - It was written at 16:13 by `scripts/spatial_experiment8/build_features.py`. That process
    imports neither torch nor xgboost.
  - Its SHA-256 `d6224a9a11df…f0e798` still equals the value recorded in
    `tables/feature_table_manifest.json` (re-checked after the incident).
- **The crashed process wrote no file.**
- **Other benchmark:** a parallel MLR timing benchmark (no torch) completed normally.
- **Resume point:** the verified resume point is the completed feature table.

## Reproduction

The minimal isolated test is `omp_repro.py` (scratchpad, not part of the repository).
- **Workload:** synthetic data only, 200,000 × 64, 15 classes.
- **Isolation:** each case ran in a fresh `python -I` subprocess with a 90 s timeout.

| Libraries exercised in one process | Threads | Result |
|---|---|---|
| torch only | default / `OMP_NUM_THREADS=4` | 6/6 OK |
| xgboost + sklearn | default / 4 (`OMP`, `OPENBLAS`, `VECLIB`) | 6/6 OK |
| xgboost → sklearn → torch | default | 3/3 **hang** (deadlock in libomp fork barrier) |
| torch → xgboost → sklearn | default | 3/3 **hang** |
| xgboost → sklearn → torch | `OMP_NUM_THREADS=1` | 3/3 **SIGSEGV (−11)**, the reported crash |

A `sample` of a hung process shows two libomp instances at different load addresses
(0x1337…, 0x134b…). Their worker threads are parked in the same
`__kmp_fork_barrier`/`__kmp_suspend_64` frames as the crash.

## Root cause
- **Cause:** two independent LLVM OpenMP runtimes, torch's bundled libomp and the Homebrew libomp
  that xgboost uses, coexist in one process. The runtimes keep separate global thread-pool state.
- **Effect:** once both have created worker teams, the process deadlocks, or (with a 1-thread
  limit) dereferences invalid barrier state and segfaults.
- **Not a thread-count problem:** limiting threads does not help. `OMP_NUM_THREADS=1` turns the
  hang into the crash.
- **The sklearn + Homebrew pair (two runtimes)** did not fail in any test.
  - It is the configuration in which experiment 5, the unified benchmark and the test suite already
    ran.
  - It is kept, with the guard below.

## Correction
1. **No torch in experiment 8.**
   - The exploratory MPS/torch MLR solver was removed before any use. It had also failed separately
     with a macOS GPU watchdog error, `kIOGPUCommandBufferCallbackErrorImpactingInteractivity`.
   - MLR is fitted by `LBFGSMLR`, which uses numpy/scipy only (Accelerate BLAS, no OpenMP).
2. **Lazy xgboost import.**
   - `models.py` imports xgboost only inside the XGBoost functions.
   - The MLR worker therefore never loads Homebrew libomp. It loads exactly one runtime
     (sklearn's, through the unified loader's imports), as verified with threadpoolctl.
3. **Process isolation per model family.** XGBoost and MLR run in separate subprocesses
   (`run_training.py --family XGB|MLR`).
4. **Run-time guard.**
   - `models.assert_runtime_isolation(family)` is called by each training worker before any fit.
   - It refuses to train if torch is loaded, if a torch OpenMP runtime is present, or if the MLR
     worker has loaded xgboost.
   - Its record (the loaded runtimes) is written into every checkpoint.
5. **Explicit thread settings.**
   - XGBoost runs with `nthread` fixed in the configuration. CPU hist is deterministic for a fixed
     thread count.
   - The MLR worker runs with `VECLIB_MAXIMUM_THREADS` set, so concurrent workers do not
     over-subscribe the 8 cores.
6. **Not used:** `KMP_DUPLICATE_LIB_OK=TRUE`. No package was reinstalled, and the global
   environment was not changed.

## Verification
- **Regression tests (`tests/test_spatial_experiment8_models.py`):**
  - experiment modules import neither torch nor xgboost eagerly (fresh subprocess, threadpoolctl);
  - no `import torch` in any experiment-8 source;
  - the guard refuses torch, and refuses xgboost in the MLR worker.
- **Mathematical equivalence of the replacement solver:**
  - analytic gradient vs finite differences;
  - fitted probabilities equal scikit-learn's multinomial `LogisticRegression` (lbfgs, tol 1e-12)
    within 2×10⁻⁶ for C ∈ {0.01, 1, 100};
  - warm starts reach the same optimum;
  - probabilities are valid, and a missing class is refused.
- **Full test suite:** see `test_results.txt`.

## Integrity checks
- **Not done:** no file was committed, and no historical result was touched.
- **Final test:** the final-test matches were never loaded.
- **Feature table:** its hash was re-verified after the incident.

## Verification results (2026-12-08 17:12)
- **Targeted tests:** `tests/test_spatial_experiment8_models.py` and
  `tests/test_spatial_experiment8_geometry.py`: 43 passed.
- **Complete suite:** `pytest tests/` gives **779 passed, 0 failed** (7 min 40 s);
  log `logs/full_test_suite_20261208_170200.log`.
  - The historical suite contains torch tests (MLP/LSTM) and xgboost tests in one pytest process
    and passes. Its workloads are tiny and do not keep both runtimes' worker teams alive at the
    same time.
  - Passing tests therefore do not show that mixing the runtimes is safe. The isolation above
    is the actual fix.
- **Smoke test of both isolated workers** (development rows only, `checkpoints/smoke/`, not
  evidence):
  - **XGB worker:** before importing xgboost it has loaded only sklearn's runtime.
  - **MLR worker:** it never loads xgboost or torch, and every fit met the float64 gradient
    criterion (≤ 2.5×10⁻⁷).
- **Resumed** from the verified feature table at 17:13.
