# Week 2 Report — 3-Storm End-to-End Smoke Test (Zero-WRF GEFSv12 Pipeline)

Date: 2026-12-30 · Baseline: Week 1 commit `b32cb54` (repo now at `DLDRSB/typhoon-rain-pp`, public)

## 1. Scope

Minimal, reproducible end-to-end pass — **no bulk multi-year downloads**:

1. static terrain (Copernicus DEM GLO-30 → 0.1° Philippine grid),
2. 3 storms × GEFSv12 Days 1–5 via **direct-S3 byte-range subsetting**
   (idx → HTTP `Range` → `eccodes` decode → crop),
3. GSMaP v8 window alignment/cropping (synthetic fixture; real-data blocker documented),
4. per-storm float16 cubes + ensemble summaries,
5. 1–2 epoch train/val smoke pass with NaN/Inf contracts and offline-safe tracking.

## 2. Grid confirmation (wgrib2-equivalent, single-message GRIB reads)

| Product | Grid (from decoded GRIB2 grid section) | Resolution | Status |
|---|---|---|---|
| Reforecast (`noaa-gefs-retrospective`, Days:1-10 files, 2013/2019 inits) | `regular_ll`, Ni=1440 × Nj=721, Di=Dj=0.25°, first=(90, 0), last=(−90, 359.75) | **0.25°** | **CONFIRMED — resolves Week 1's AMBIGUOUS flag.** Widely documented as 0.5°; the actual archive is 0.25° |
| Operational (`noaa-gefs-pds`, `pgrb2ap5`, 2021-04-16 00 UTC) | 0.5° (`0p50` filename token + decoded grid) | 0.5° | CONFIRMED |

Tool note: `wgrib2` is not installed on this machine; the equivalent read was done
with `eccodes` (`Ni`, `Nj`, `DiInDegrees`, `DjInDegrees`, `latitude/longitudeOfFirst/LastGridPoint`)
on messages extracted by HTTP byte-range only. Reproducer:
`python -m src.smoke.run_3storm_smoke --config config.yaml` (logs per-storm grid
metadata into `data/smoke/cube_*_meta.json`).

**Consequence for the pipeline:** reforecast-era cubes are 73×61 (0.25° crop of
4–22°N/115–130°E); operational-era cubes are 37×31 (0.5°). Downstream model code
must be grid-agnostic or resample to a common grid (the Week 2 train/val pass is
per-cell and grid-agnostic by construction).

## 3. CAPE normalization (explicit, per contract)

| Source | GRIB level string in archive | Canonical handling |
|---|---|---|
| Reforecast | `CAPE:surface` | channel `cape`, level note `cape_surface (reforecast naming)` |
| Operational | `CAPE:180-0 mb above ground` | channel `cape`, level note `cape_180_0_above_ground (operational naming)` |

Implemented in `src/smoke/run_3storm_smoke.py` (`CAPE_NORMALIZATION`,
`select_ops_message` accepts both namings). The per-storm cube metadata records
which level string each member actually provided
(`cape_normalization` key in `cube_*_meta.json`), so Week 3 cube-building can
join reforecast + operational eras without silent level mismatches.

## 4. Storm selection (deterministic, from the committed Week 1 splits)

| Storm | Split / era | Season | Peak 10-min wind (in-bbox) | PAGASA | GEFS init (peak − 24 h → 00 UTC) |
|---|---|---|---|---|---|
| HAIYAN (Yolanda) `2013306N07162` | train / reforecast | 2013 | 277 km/h | STY | 2013-11-06 |
| KALMAEGI `2019314N14136` | test / reforecast | 2019 | 147 km/h | TY | 2019-11-18 |
| SURIGAE `2021102N06144` | ops / operational | 2021 | 277 km/h | STY | 2021-04-16 |

Selection policy: strongest train storm (reforecast era), strongest **TY-peak**
test storm (intensity diversity vs. the STY picks), strongest ops storm. In-bbox
points only, no anchor filter. `--storms SID,SID,SID` overrides the policy.

## 5. Byte-range subsetting results

- Settings: 2 members (reforecast `c00`+`p01`; ops `gec00`+`gep01`), leads
  12–120 h at 12-h steps (10 leads), variables `u10, v10, tmp2m, cape, apcp`
  (APCP = 6-h accumulation window ending at the lead, 3-h fallback).
- Final run: **300/300 byte-range reads, 143.8 MB, 0 missing entries, 0 NaN
  cells in all cubes** (876 s wall; ~45 s of the earlier per-request stall and
  a threading race were found and fixed en route — see §7). Cubes written as
  compressed **Zarr / float16** under `data/smoke/`; the staged per-message
  temp GRIB is deleted immediately after decode (nothing global persists;
  `data/smoke/_tmp` verified empty at teardown).
- Ensemble summaries per variable: member `mean`, `std` (spread), `p90`, `max`.

## 6. GSMaP v8 alignment — blocker

Real GSMaP v8 granules were **not** downloaded (auth-gated; bulk ingestion out
of smoke scope). The alignment/cropping machinery from Week 1 was reused:
hourly UTC naming, strict 3-h/6-h windows (missing hours → NaN, never 0),
0.1° crop to 4–22°N/115–130°E. The smoke cubes carry **synthetic** hourly rain
+ 3-h/6-h accumulations aligned to the GEFS leads, clearly labelled
(`mode: synthetic` in cube metadata).

**Exact commands to unblock real GSMaP on the target machine:**

```bash
# Option A - JAX G-Portal (GSMaP v8 reanalysis/NRT): register at
#   https://www.gportal.jp/ -> download hourly v8 GPV files for the storm windows
#   then stage them under data/raw/gsmap/v8/ as gsmap_gpv.YYYYMMDD.HHMM.v8.dat.gz
python -m src.inventory.verify_gsmap --config config.yaml --manifest-or-dir data/raw/gsmap/v8/

# Option B - NASA GPM API (IMERG as cross-check; not GSMaP):
pip install gpm-api
gpmapi login            # Earthdata credentials
# then fetch GPM IMERG HH buckets for the storm windows and document the
# product-swap decision in reports/ before mixing with GSMaP v8
```

## 7. Bugs found and fixed during the smoke run

1. **Windows proxy auto-detection stall** — every `urllib` S3 request paid
   ~45 s to first byte (measured: 48.2 s default vs **3.5 s** with a direct
   opener). Fix: one shared `ProxyHandler({})` opener; escape hatch
   `TYPHOON_S3_USE_PROXY=1` for proxy-requiring networks.
2. **Windows file-lock race under threading** (7/300 messages failed with
   `WinError 32/5` in the first threaded run). Two contributors: AV/indexer
   locks on freshly-written temp files, and — the real culprit — a defensive
   `cleanup_check()` glob-sweep after *each* message deleting *other threads'*
   in-flight temp files. Fix: decode from in-memory bytes, uniquely-named temp
   files, retry-on-unlink, sweep only at startup/close. Final run: 300/300.
3. **Herbie**: still using the direct-S3 path (Week 1 finding stands —
   `gefs_reforecast` template broken in herbie-data 2026.11.0).
4. `read_split_csv` was extended (wind/lat/lon/name columns) to support the
   Week 2 selector; Week 1 `--validate-only` still passes.

## 8. Train/val smoke pass

`python -m src.smoke.train_val_smoke --config config.yaml --epochs 2`

- NumPy 2-layer MLP (64→32, ReLU, SGD+momentum) on per-cell features
  (ensemble mean/std/p90 of u10/v10/tmp2m/cape/apcp + static elevation +
  distance-to-coast) → next 6-h accumulation window.
- Grid-agnostic: targets and terrain are nearest-neighbour remapped onto each
  storm's native GEFS grid (0.25° reforecast / 0.5° ops).
- Contracts verified per run: finite inputs (non-finite rows dropped + counted),
  finite losses/weights every step, float32 dtypes, tracking wrapper logs,
  clean teardown (temp dirs empty, metrics JSON written).

Results (final cubes, 2026-12-30): matrix **90,477 samples × 9 features**
(float32; 0 non-finite rows dropped), 2 epochs — train MSE 690.8 → 678.2,
val MSE 422.4 → **402.6** vs persistence baseline 407.0, weights/grads finite
at every step (contract-checked), tracking wrapper logged all metrics (no-op
provider on this machine), clean teardown (temp dirs empty, weights finite,
`data/smoke/train_val_metrics.json` written).

## 9. Tests

`tests/test_week2_smoke.py` — 21 offline tests: terrain derived-channel math
(slope/aspect on analytic ramps, roughness, BFS distance-to-coast), CAPE
normalization map, idx parsing + APCP 6-h-window preference, missing_files.csv
schema, cube save/load round-trip + dtype contracts, ensemble stats with NaN
members, deterministic storm selection on the real committed splits, and
bucket key-layout contracts. Full suite: **68/68 passing** (47 Week 1 + 21 Week 2).

## 10. Exact next commands for Weeks 3–4

```bash
# widen the smoke to full settings (5 reforecast members, 6-h leads, real GSMaP)
python -m src.smoke.run_3storm_smoke --config config.yaml --n-members 5 --lead-step 6

# Earth Engine real DEM (after `pip install earthengine-api` + `earthengine authenticate`)
python -m src.terrain.build_dem_grid --config config.yaml --mode ee

# stage real GSMaP v8 for the 3 storm windows (see §6), then:
python -m src.inventory.verify_gsmap --config config.yaml --manifest-or-dir data/raw/gsmap/v8/
python -m src.smoke.run_3storm_smoke --config config.yaml --gsmap-mode real

# Week 3 planning inputs
# - widen storms: policy selection over all splits (train 243 / val 39 / test 36 / ops 86)
# - cube schema: keep (members, leads, lat, lon) float16 + ens summaries; add terrain channels
# - CAPE: join eras via CAPE_NORMALIZATION before stacking reforecast + ops samples
```
