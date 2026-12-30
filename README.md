# Zero-WRF Typhoon Rainfall Post-Processing — Week 1

Research repository for typhoon rainfall post-processing over the full
Philippine domain (**4–22°N, 115–130°E**, `anchor_filter: null` — deliberately
no Eastern Visayas or other sub-region anchor), built on:

- **NOAA GEFSv12** reforecasts (2000–2019) + operational archive (2021+),
- **GSMaP v8** precipitation,
- **IBTrACS v04r01** best tracks.

Week 1 scope: lock the repo, build the fixed year-blocked splits, and verify
inventory/alignment metadata. **No bulk multi-storm GRIB2/Zarr downloads.**

## Layout

```
config.yaml                     # single source of truth (loaded by every script)
src/common/config.py            # config loader (PyYAML or built-in mini-parser) + guards
src/common/tracking.py          # offline-safe W&B/MLflow wrapper (never raises)
src/splits/fetch_ibtracs.py     # IBTrACS fetch: mirrors, cache, atomic writes, manifest
src/splits/build_ibtracs_splits.py  # domain filter, wind conversion, PAGASA, split CSVs
src/inventory/probe_gefsv12.py  # GEFSv12 inventory probe (Herbie + direct-S3 fallback)
src/inventory/verify_gsmap.py   # GSMaP timestamp/crop/aggregation verification
data/raw/ibtracs/               # raw download (gitignored; manifest/checksums committed)
data/splits/                    # train/val/test/ops CSVs + splits_summary.json
reports/week1_inventory/        # GEFSv12 + GSMaP reports (committed)
tests/                          # offline pytest suite (47 tests, no network)
```

## Quickstart

```bash
# 1. Fetch IBTrACS (WP preferred, mirrors as fallback; cached by checksum)
python -m src.splits.fetch_ibtracs --config config.yaml

# 2. Build the year-blocked splits
python -m src.splits.build_ibtracs_splits --config config.yaml \
    --input-csv data/raw/ibtracs/ibtracs.WP.list.v04r01.csv

# 3. Re-validate existing splits without writing
python -m src.splits.build_ibtracs_splits --config config.yaml --validate-only

# 4. GEFSv12 inventory probe (idx metadata only, no bulk GRIB)
python -m src.inventory.probe_gefsv12 --config config.yaml \
    --reforecast-date 2013-11-06 --ops-date 2025-09-01
# offline/CI variant:
python -m src.inventory.probe_gefsv12 --config config.yaml \
    --mock-inventory tests/fixtures/mock_gefsv12_inventory.json

# 5. GSMaP alignment verification (synthetic, offline)
python -m src.inventory.verify_gsmap --config config.yaml --synthetic-check

# 6. Tests
python -m pytest
```

Use the conda interpreter if `python` is not on PATH
(e.g. `C:\Users\Rhyme\miniconda3\python.exe`).

## Key conventions (see `config.yaml`)

- **Wind conversion**: 10-min wind [km/h] = `USA_WIND` [kt] × 1.852 × **0.88**
  (1-min → 10-min factor for the western North Pacific, Harper et al. 2010).
- **Intensity ceiling**: values ≥ **300 km/h** are capped at 300.0.
  Clipping at 185 km/h is **forbidden** (`clip_185_kmh: false`; the loader
  raises if flipped, and `apply_intensity_ceiling(..., clip_185=True)` raises).
- **PAGASA categories** (10-min winds): TD ≤ 60, TS 61–88, STS 89–117,
  TY 118–170, STY > 170 km/h.
- **Splits** (fixed, by storm season): train 2000–2015, val 2016–2017,
  test 2018–2019, ops 2021–2026 (00 UTC cycles; nothing before the GEFSv11
  cutoff 2020-09-23 may appear in ops). Season 2020 is intentionally unassigned.
- **Tracking**: `tracking.provider` (wandb | mlflow | none), env-gated via
  `TYPHOON_TRACKING_PROVIDER` / `TYPHOON_TRACKING_ENABLED`; W&B defaults to
  offline mode, MLflow to a local `mlruns/` store. Missing packages or
  credentials degrade to a no-op run — never an error.

## Week 2 — 3-storm end-to-end smoke test

```bash
# static terrain (Earth Engine when authed; synthetic fixture otherwise)
python -m src.terrain.build_dem_grid --config config.yaml --mode auto

# 3-storm smoke cubes (byte-range GEFSv12 + GSMaP windows -> data/smoke/)
python -m src.smoke.run_3storm_smoke --config config.yaml            # real
python -m src.smoke.run_3storm_smoke --config config.yaml --dry-run  # plan only

# minimal train/val pass over the cubes (NumPy MLP + tracking wrapper)
python -m src.smoke.train_val_smoke --config config.yaml --epochs 2
```

Design notes:
- **No Herbie dependency** — the assembler talks to the NOAA buckets directly
  (idx parse → HTTP byte-range → `eccodes` decode → crop). Per-message temp
  files are deleted immediately after decode; nothing global persists.
- **Grid confirmation (wgrib2-equivalent)**: single-message GRIB reads show the
  reforecast grid is **0.25° (1440×721)** — not the 0.5° commonly documented —
  while the operational `pgrb2ap5` product is 0.5°. Logged per storm in
  `data/smoke/smoke_manifest.json` and `reports/week2_smoke_report.md`.
- **CAPE normalization**: reforecast `CAPE:surface` vs operational
  `CAPE:180-0 mb above ground` are mapped explicitly
  (`src/smoke/run_3storm_smoke.py::CAPE_NORMALIZATION`).
- **Windows proxy pitfall**: per-call proxy auto-detection adds ~45 s to the
  first byte of every S3 request; the smoke module builds one direct opener
  (set `TYPHOON_S3_USE_PROXY=1` on proxy-requiring networks).

## Weeks 3–4 — bulk extraction, alignment & publishing (disk-bounded)

```bash
# 0. preflight: auth gate, S3 reachability, zstd benchmark, disk floor
python -m src.extract.preflight_check --config config.yaml --benchmark-zstd

# 1. bulk GEFSv12 extraction (resumable, batched, disk-floor guarded)
python -m src.extract.extract_gefsv12_bulk --config config.yaml --dry-run
python -m src.extract.extract_gefsv12_bulk --config config.yaml --splits test,ops \
    --batch-size 25 --workers 8 --resume

# 2. canonical 0.1-deg storm cubes (regrid + terrain + storm-relative + GSMaP)
python -m src.extract.build_storm_cubes --config config.yaml --purge-raw

# 3. dataset card, CITATION.cff / zenodo.json, upload commands
python -m src.extract.publish_manifest --config config.yaml --dry-run
```

Storage rules: peak scratch stays far below 100 GB (per-message temp GRIB is
deleted inside each worker; transient `raw.npz` is purged after Zarr readback +
SHA-256 verification; `--min-free-gb` fails fast between batches). Git carries
only code/config/manifests/inventories/QA — Zarr/NC/NPZ are externalized via
the generated HF/Kaggle/Zenodo manifests.

## Verification status (2026-12-30)

### Verified locally (this machine, network available)

- **pytest**: 47/47 passed (`python -m pytest`, fully offline).
- **IBTrACS fetch**: `ibtracs.WP.list.v04r01.csv`, 114,745,451 bytes,
  SHA-256 `39ab172f…841571` from the NCEI primary URL, manifest + checksums
  written atomically. Note: NCEI renamed basin files to uppercase
  (`ibtracs.wp.list…` → 404; `ibtracs.WP.list…` → 200).
- **Splits built from real data** — see `reports/week1_signoff.md` for the
  per-split PAGASA counts; all three hard checks pass.
- **GEFSv12 inventory (live)**: `reports/week1_inventory/gefsv12_inventory.md`
  — reforecast 2013-11-06 & ops 2025-09-01 00 UTC probed; 15/16 channel checks
  FOUND, 1 AMBIGUOUS (ops CAPE naming), see sign-off.
- **GSMaP synthetic check**: `reports/week1_inventory/gsmap_alignment.md`.

### Blocked / caveats

- **Herbie**: `herbie 2026.11.0` `gefs_reforecast` template raises an upstream
  `AttributeError: 'Herbie' object has no attribute 'variable_level'`
  (recorded verbatim in the report). The probe falls back to reading the NOAA
  buckets directly over HTTPS (LIST + `.grib2.idx` text only — no bulk GRIB).
- **Reforecast grid resolution**: bucket filenames carry no grid token
  (AMBIGUOUS in the report; NOAA documents the reforecast grid as 0.5°) —
  confirm with a single-GRIB `wgrib2` read before bulk ingestion.
- **GSMaP real granules**: not downloaded (out of Week 1 scope); the
  timestamp/crop/aggregation logic is verified on the synthetic suite.
  Run `python -m src.inventory.verify_gsmap --config config.yaml --manifest-or-dir <dir>`
  on the target machine once a sample day exists.

## Reports

- `reports/week1_signoff.md` — Week 1 sign-off: fetch status, per-split counts,
  inventory mismatches, and next commands.
- `reports/week1_inventory/` — probe outputs (live + mock + GSMaP).
