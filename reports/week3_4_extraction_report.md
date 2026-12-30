# Weeks 3–4 Report — Bulk Extraction & Compression (disk-bounded)

Date: 2026-12-30 · Baseline: `d7b3daa` (public repo `DLDRSB/typhoon-rain-pp`)

## 1. Storm-count reconciliation

| Split | Week 1 report | Corrected (splits_summary.json = CSVs) |
|---|---|---|
| train (2000–2015) | 243 | **252** |
| val (2016–2017) | 39 | **39** |
| test (2018–2019) | 36 | **37** |
| ops (2021–2026, 00 UTC) | 86 | **88** |
| **Total** | 404 | **416** |

The Week 1 summary undercounted storms whose in-bbox points all carry
missing/`-999` winds (they never outranked `UNKNOWN` in the storm-max loop).
`build_summary` now registers every storm; CSVs were byte-identical, the
summary was regenerated, and `--validate-only` passes. This reconciliation is
recorded in `data/cubes/extract_manifest.json`.

## 2. Auth & network status (preflight, `reports/week3_4_preflight.md`)

- **Earth Engine**: `SYNTHETIC_FALLBACK` (earthengine-api not installed/authed)
  → DEM stays the synthetic fixture. Unblock: `pip install earthengine-api` →
  `earthengine authenticate` → `python -m src.terrain.build_dem_grid --config config.yaml --mode ee`
- **GSMaP v8 (JAX G-Portal)**: `SYNTHETIC_FALLBACK` (no granules/credentials)
  → rainfall windows are the deterministic fixture, flagged `gsmap_mode: synthetic`
  in every cube's metadata. Unblock: G-Portal registration → stage
  `data/raw/gsmap/v8/gsmap_gpv.YYYYMMDD.HHMM.v8.dat.gz` → verify with
  `python -m src.inventory.verify_gsmap --config config.yaml --manifest-or-dir data/raw/gsmap/v8/`
- **NOAA S3**: REACHABLE (direct opener; Windows proxy stall workaround active).

## 3. zstd benchmark (sample 20×181×151 float16 cube)

| level | compressed | ratio | decode |
|---|---|---|---|
| 3 | 1.034 MB | 1.06× | 10.9 MB/s |
| 5 | 1.034 MB | 1.06× | 16.2 MB/s |

The noise-dominated sample compresses poorly; real smoke cubes (smooth geophysical
fields) measured ~1.4×. Level 5 is the better default (faster here, equal ratio);
bulk cube codec is `bytes + zstd` (v3 default level), chunked (≤8 on leading dims).

## 4. Disk-bounded run (this session)

Bounded batch per the revised constraints: **1 test storm (BOLAVEN 2017,
5→4-member capped… actually `--max-members 4`: c00+p01+p02+p03) + 1 ops storm
(DUJUAN 2021, 4 members: gec00+gep01..03)**, leads 12–120 h @ 6-h (T=20), 5 vars.

- Extraction: **800/800 messages, 327.7 MB read, 0 missing** (449 s + 134 s at 8 workers)
- Cubes (canonical 0.1°, 181×151): test 7.89 MB, ops 4.64 MB on disk (39 arrays each);
  worst NaN rate 0.8/0.5 — **by design**: storm-relative channels are NaN outside
  the IBTrACS track span (no extrapolation) and QA surfaces this per array
- Temp GRIB deleted per-message inside workers (no cross-thread sweeps);
  transient `raw.npz` purged after Zarr readback + SHA-256 verification
  (`raw_purged: true` in state.json)
- Disk floor: 20 GB; free space 215.6 GB pre/post (peak usage this batch ≈ 0.4 GB) —
  **far below the 100 GB ceiling**

## 5. Completed vs. remaining

| | storms | messages (est.) | download (est.) |
|---|---|---|---|
| Completed this session | 2 | 800 | 327.7 MB |
| Remaining (full coverage) | 414 | ~436,000 | ~375 GB |

Per-storm message counts: reforecast 5 members × 20 leads × 5 vars = 500 msgs
(~800 MB); ops 31 members × 20 × 5 = 3,100 msgs (~1.4 GB). Full-coverage wall
time at the measured 8-worker throughput ≈ 1.8–3.5 msg/s → **35–70 h**; run as
resumable batches (`--batch-size 25`, `--resume`) on a machine with a fat pipe.
Published cubes after batching: **~6–9 GB** (float16+zstd, canonical grid).

## 6. Deliverables

- `src/extract/preflight_check.py` (auth/codec/disk gate → `reports/week3_4_preflight.md`)
- `src/extract/extract_gefsv12_bulk.py` (resumable, batched, disk-floor guarded)
- `src/extract/build_storm_cubes.py` (regrid 0.25°/0.5° → 0.1°, ensemble summaries,
  static + storm-relative channels, GSMaP completeness masks, QA + inventories + SHA-256)
- `src/extract/publish_manifest.py` (dataset card, upload commands, `CITATION.cff`, `zenodo.json`)
- `tests/test_weeks3_4_cubes.py` — **16 tests; full suite 84/84 passing**
- `.gitignore`: Zarr/NC/NPZ excluded; manifests/inventories/QA/missing log committed

## 7. Exact Week 5 launch commands

```bash
# continue bulk extraction in resumable batches (repeat until 416 storms complete)
python -m src.extract.extract_gefsv12_bulk --config config.yaml --resume --workers 8 --batch-size 25

# build cubes for newly extracted batches (raw.npz auto-purged after verification)
python -m src.extract.build_storm_cubes --config config.yaml --purge-raw

# offload published splits to reclaim local disk (see UPLOAD_COMMANDS.md)
python -m src.extract.publish_manifest --config config.yaml

# Week 5 training entry point (to be built on data/cubes/<split>/inventory.csv)
#   python -m src.train.train_cubes --config config.yaml --splits train,val --tracking wandb
```
