# Week 5 Report — Cleanup, Codec Alignment, Baselines & Ensemble ARUNet

Date: 2026-12-30 · Baseline: `b2f4124` · Repo: `DLDRSB/typhoon-rain-pp` (public)

## 1. Cleanup & config alignment (Part 1)

- **Resume-state bloat fixed**: `state.json` now stores `completed_count` +
  `completed_sha1` fingerprint instead of multi-thousand-line triple lists;
  the two existing states were rewritten (2,200 → ~2–3 KB each). A missing
  `hashlib` import caught by the first re-run was fixed.
- **Git untracking**: 86 files / −8,743 lines removed from history tracking
  (per-array `zarr.json` + 663-line cube metas). Kept: `inventory.csv`,
  `qa_summary.json`, `extract_manifest.json`, `missing_files.csv`, compact
  `_work/*/state.json`. `.gitignore` tightened accordingly.
- **zstd alignment**: `extract.compressor_level: 5` in `config.yaml`, applied
  in `build_storm_cubes.save_cube_zarr`, benchmark documented in-line
  (level 5: 1.06× ratio, 16.2 MB/s decode vs level 3: 10.9 MB/s on the noise sample).
- **Member-count sanity**: `preflight_check` now emits a `member_sanity`
  section (5-member reforecast list, 31-member ops list) before scaling runs.
- **Provenance guard**: `--require-real-targets` / `--allow-synthetic` enforced
  in the dataset layer (`ProvenanceError`); `gsmap_mode` + DEM mode surface in
  every sample's provenance dict, inventory, QA, and all run logs.

## 2. Week 5 deliverables

- `src/train/dataset.py` — per-(storm, lead) samples on the canonical 0.1°
  grid from `inventory.csv`; 35 channels (20 ensemble summaries + 6 static +
  8 storm-relative + 1 validity mask); wet AND dry windows both preserved
  (`is_wet` = plane-max 6-h accumulation ≥ 20 mm; wet-only subsets reported
  side by side); NaN outside-track planes → explicit validity mask + zero-fill;
  `CubeTorchDataset` with in-RAM caching, `num_workers` clamp ≤ 4, pin_memory.
- `src/train/models.py` — Standard U-Net (pads to /8) and **Ensemble ARUNet**
  (attention gates, residual correction on the ens_mean_apcp channel,
  compound loss = MSE + bias² + FSS(5×5) + delayed tail-loss @ q90).
- `src/train/train_cubes.py` — CLI `--config --data-root --splits --models
  --seeds --seed-start --devices auto|cpu|t4x2 --max-runtime-minutes
  --resume-ckpt --allow-synthetic --out-dir`; AMP fp16 + GradScaler on CUDA;
  DDP (nccl, one proc per T4) preferred for `--devices t4x2` with automatic
  single-GPU/CPU fallback; wall-clock guard checkpoints and exits gracefully;
  per-seed + aggregated metrics via the offline-safe tracking wrapper.
- `src/train/eval_ensemble_transfer.py` — member-count transfer check with
  provenance warnings (see §4).
- `notebooks/kaggle_week5_train.py` + `notebooks/README.md` — Kaggle script
  runner (one model/seed per session, dataset attach, env knobs, artifact paths).
- `tests/test_week5_training.py` — 11 offline tests. **Full suite: 95/95.**

## 3. Demo results (pipeline verification — SYNTHETIC targets, quarantined)

Data: 2 extracted cubes (BOLAVEN 2017 test-era, 4 members; DUJUAN 2021 ops,
4 members), T=20 @ 6-h, canonical 0.1° grid; fit on the test-era cube,
evaluated on the ops cube; 3 seeds; 1 epoch (CPU, bounded).

| Model | MSE (↓) | Bias | FSS 5×5 |
|---|---|---|---|
| raw GEFS (passthrough) | 57.53 | −2.51 | 0.793 |
| quantile mapping | 612.75 | +11.79 | 1.000 |
| LightGBM | 47.54 ± 2.03 | +0.63 | 1.000 |
| U-Net | **45.16 ± 4.90** | −2.34 | 0.996 |
| Ensemble ARUNet | 55.55 ± 1.46 | −1.78 | 0.989 |

Interpretation caveats (all mandatory):
- **Targets are the synthetic fixture** (`gsmap_mode: synthetic`) — these
  numbers verify the pipeline, NOT model skill; quarantined from thesis claims
  until real GSMaP v8 + EE terrain are unblocked.
- Fit/eval are single storms (bulk batches pending) — QM/LightGBM/U-Net
  overfit the smooth synthetic field (FSS ≈ 1.0).
- Wet/dry parity verified mechanically: fit split 3 wet / 17 dry planes,
  ops 9 wet / 11 dry — full-window and wet-only metrics are computed and
  logged for every seed.

## 4. Member-count transfer check

`data/runs/ensemble_transfer.{json,md}` — ops cubes observed with **4-member**
ensembles vs the 5-member reforecast training set; 2 provenance warnings
recorded: (a) synthetic targets, (b) member-count mismatch. True 5-of-31
subsampling requires member-level arrays (summary-only cubes cannot be
decomposed) — the exact re-extraction command is embedded in the warning text.

## 5. Kaggle dual-T4 budget

- ARUNet base=8 fp16 fits 16 GB whole-plane; DDP splits batches across both
  T4s (rank 0 checkpoints); 4 CPU cores → `num_workers ≤ 4`; in-RAM cube
  caching ≈ 13 MB/cube → all 416 cubes ≈ 6–9 GB fit in 29 GB RAM.
- `--max-runtime-minutes 600` (< 12-h wall) checkpoints + exits gracefully;
  one (model, seed) per session via env knobs keeps weekly GPU quota sane.

## 6. Week 6–8 verification commands

```bash
# after bulk batches complete + real GSMaP/EE unblocked:
python -m src.extract.preflight_check --config config.yaml --benchmark-zstd
python -m src.train.train_cubes --config config.yaml --splits train,val \
    --models raw,qm,lgbm,unet,arunet --seeds 3 --devices t4x2 \
    --require-real-targets --epochs 20 --max-runtime-minutes 600 \
    --data-root /kaggle/input/typhoon-cubes --out-dir /kaggle/working
python -m src.train.eval_ensemble_transfer --config config.yaml \
    --ckpt /kaggle/working/ckpt_arunet_seed1.pt --splits ops --require-real-targets
python -m pytest -q   # 95 tests, offline
```
