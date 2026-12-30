# Kaggle Week 5 runner

`kaggle_week5_train.py` is the script entrypoint for Kaggle dual-T4 sessions.

## Setup

1. Package the cubes for upload (local machine):
   ```bash
   python -m src.extract.publish_manifest --config config.yaml
   # zip each split's zarr cubes (data/cubes/<split>/cube_*.zarr) per the
   # generated data/publish/publish_manifests.json and upload as one Kaggle
   # Dataset (limit 200 GB total; our full corpus is ~6-9 GB)
   ```
2. On Kaggle: attach that dataset, enable GPU T4 x2, then run one
   (model, seed) pair per session to respect the 12-h wall and weekly quota:
   ```bash
   !python kaggle_week5_train.py --model arunet --seed 1 --epochs 2 \
       --devices t4x2 --data-root /kaggle/input/typhoon-cubes \
       --out-dir /kaggle/working --allow-synthetic
   ```
   Env knobs: `KAGGLE_MODEL`, `KAGGLE_SEED`, `KAGGLE_SPLITS`, `KAGGLE_DEVICES`,
   `KAGGLE_EPOCHS`, `KAGGLE_MAX_RUNTIME_MIN` (default 600 min < 12 h),
   `KAGGLE_ALLOW_SYNTHETIC` (default 1; set 0 once real GSMaP is staged).
3. Artifacts: checkpoints (`ckpt_<model>_seed<seed>.pt`), `week5_results.json`,
   DDP histories in `/kaggle/working` -> save as session output, then chain
   sessions with `--resume-ckpt /kaggle/input/<prev-output>/ckpt_*.pt`.

## Budget notes

- 2 × T4 (16 GB): ARUNet (base=8, fp16 autocast) fits whole-plane batches;
  DDP splits the batch across both GPUs (rank 0 writes checkpoints).
- 4 CPU cores: DataLoader `num_workers` clamp to 4; dataset supports
  in-RAM caching (~13 MB/cube) so 416 cubes ≈ 6-9 GB fit in 29 GB RAM.
- Provenance: `--allow-synthetic` is required while GSMaP/EE are blocked;
  final-thesis runs must set `KAGGLE_ALLOW_SYNTHETIC=0` after unblocking.
