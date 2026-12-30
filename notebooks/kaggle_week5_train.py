"""Kaggle script runner for Week 5 (Dual T4, 12-h cap, 29 GB RAM).

Attach the cubes as a Kaggle Dataset (e.g. /kaggle/input/typhoon-cubes with
<split>/inventory.csv + cube_*.zarr), then run one (model, seed) pair per
session to stay inside the weekly quota:

    # in a Kaggle notebook cell:
    !python /kaggle/usr/lib/typhoon/kaggle_week5_train.py \
        --model arunet --seed 1 --epochs 2 --devices t4x2 \
        --data-root /kaggle/input/typhoon-cubes \
        --out-dir /kaggle/working --allow-synthetic

Environment knobs: KAGGLE_MODEL (default arunet), KAGGLE_SEED (default 1),
KAGGLE_DATA_ROOT, KAGGLE_SPLITS (default test,ops). Artifacts (checkpoints,
week5_results.json) land in /kaggle/working and become session output.

Non-default packages: lightgbm is pip-installed if missing; torch is
preinstalled on Kaggle images (CUDA build).
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

if importlib.util.find_spec("lightgbm") is None:
    subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "lightgbm"], check=True)

REPO_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_DIR))

from src.train.train_cubes import main as train_main  # noqa: E402


def cli() -> int:
    import os

    data_root = os.environ.get("KAGGLE_DATA_ROOT", "/kaggle/input/typhoon-cubes")
    if not Path(data_root).exists():  # local fallback for dry verification
        data_root = str(REPO_DIR / "data" / "cubes")
    out_dir = "/kaggle/working" if Path("/kaggle/working").exists() \
        else str(REPO_DIR / "data" / "runs")
    argv = [
        "--config", str(REPO_DIR / "config.yaml"),
        "--data-root", data_root,
        "--splits", os.environ.get("KAGGLE_SPLITS", "test,ops"),
        "--models", os.environ.get("KAGGLE_MODEL", "arunet"),
        "--seeds", os.environ.get("KAGGLE_SEEDS", "1"),
        "--seed-start", os.environ.get("KAGGLE_SEED", "1"),
        "--epochs", os.environ.get("KAGGLE_EPOCHS", "2"),
        "--devices", os.environ.get("KAGGLE_DEVICES", "t4x2"),
        "--max-runtime-minutes", os.environ.get("KAGGLE_MAX_RUNTIME_MIN", "600"),
        "--out-dir", out_dir,
    ]
    if os.environ.get("KAGGLE_ALLOW_SYNTHETIC", "1") == "1":
        argv.append("--allow-synthetic")
    return train_main(argv)


if __name__ == "__main__":
    sys.exit(cli())
