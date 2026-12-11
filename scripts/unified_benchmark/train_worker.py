"""One training job = (family, feature configuration, outer fold). Resumes from checkpoints.

python -u scripts/unified_benchmark/train_worker.py MLP H1 0
"""

from __future__ import annotations

import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.unified_benchmark.data import ART_DIR, load_inputs  # noqa: E402
from src.unified_benchmark.trainers import run_fold  # noqa: E402


def main() -> int:
    family, feature, fold = sys.argv[1], sys.argv[2], int(sys.argv[3])
    t0 = time.time()

    def log(msg: str) -> None:
        print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} [{family}-{feature} f{fold} +{time.time() - t0:.0f}s] {msg}", flush=True)

    try:
        inp = load_inputs()
        log(f"inputs loaded: {len(inp.rows.y)} rows, final-test matches loaded: 0")
        run_fold(family, feature, fold, inp.ids(feature), inp.rows.match_id, inp.rows.y, inp.folds, ART_DIR, log)
        return 0
    except Exception:
        log("FAILED\n" + traceback.format_exc())
        return 1


if __name__ == "__main__":
    sys.exit(main())
