# Week 1 Sign-off — Zero-WRF GEFSv12 Pipeline (repo lock, splits, inventory)

Date: 2026-12-30 · Machine: Windows, Python 3.12.4 · Repo: `C:\project\typhoon-rain-pp`

## 1. IBTrACS fetch status / mirrors

| # | URL | Result |
|---|-----|--------|
| 1 (primary) | `https://www.ncei.noaa.gov/data/international-best-track-archive-for-climate-stewardship-ibtracs/v04r01/access/csv/ibtracs.WP.list.v04r01.csv` | **OK — 114,745,451 bytes, HTTP 200** |
| 2 (fallback) | `…/ibtracs.ALL.list.v04r01.csv` | not needed (primary succeeded) |
| 3 (fallback) | `https://noaa-ibtracs-pds.s3.amazonaws.com/v04r01/access/csv/ibtracs.WP.list.v04r01.csv` | not needed |
| 4 (fallback) | `https://www.unidata.ucar.edu/data/ibtracs/v04r01/access/csv/ibtracs.wp.list.v04r01.csv` | not needed |

- SHA-256: `39ab172fed56358977e8c41dcdaf15496a1941efb6c41c11064ecae9a8841571`
  (recorded in `data/raw/ibtracs/manifest.json` + `checksums.txt`, both committed).
- **Mirror note:** NCEI renamed basin list files to uppercase in v04r01 access
  paths. The original lowercase URLs (`ibtracs.wp.list…`, including the AWS and
  Unidata fallbacks) returned **HTTP 404** on first attempt (4/4 candidates);
  config was updated to the uppercase names and the primary then succeeded.
- Cache verified: a second run skips download via checksum match; `--force`
  re-fetches. Writes are atomic (`.part` → rename); no temp leftovers.
- The WP list spans seasons **1884–2026**; seasons outside the split ranges
  (incl. all of 2020) are recorded as *unassigned* (3,460 storms) and excluded.

## 2. PAGASA counts per split (from `data/splits/splits_summary.json`)

Domain: 4–22°N, 115–130°E, `anchor_filter: null` · winds: USA_WIND(1-min kt) × 1.852 × 0.88 → 10-min km/h, ceiling 300 km/h (no 185 clip).

| Split | Years | Storms | Track points | In-bbox points | TD | TS | STS | TY | STY | UNKNOWN |
|---|---|---|---|---|---|---|---|---|---|---|
| train | 2000–2015 | 243 | 16,506 | 5,985 | 2,453 | 869 | 763 | 810 | 595 | 495 |
| val   | 2016–2017 | 39 | 2,133 | 774 | 331 | 165 | 61 | 72 | 63 | 82 |
| test  | 2018–2019 | 36 | 2,779 | 745 | 346 | 129 | 83 | 76 | 56 | 55 |
| ops   | 2021–2026 | 86 | 5,805 | 1,896 | 629 | 290 | 249 | 269 | 316 | 143 |

Histograms count **in-bbox track points** per PAGASA category (10-min winds).
Storm-level max-category counts: train {STY 71, TY 50, TD 50, TS 40, STS 32},
val {STY 10, TY 9, TD 7, TS 8, STS 5}, test {STY 9, TD 8, STS 7, TS 7, TY 5},
ops {STY 26, TD 18, TS 16, TY 16, STS 10}. UNKNOWN = track points with
missing/`-999` `USA_WIND` (kept, never treated as 0 wind).

**Hard checks (all pass):** zero SID overlap across splits · strict year
membership per split · ops split contains nothing before the GEFSv11 cutoff
2020-09-23 (ops seasons present: 2021–2026; `ops_cycle_utc: 0`).

## 3. GEFSv12 inventory (Herbie) — findings and mismatches

Probed live: reforecast init **2013-11-06 00 UTC (member p01, Days:1-10)** and
operational **2025-09-01 00 UTC (gep01, pgrb2ap5)**. Full details:
`reports/week1_inventory/gefsv12_inventory.{md,json}` (live) and
`reports/week1_inventory/mock_check/` (offline CI schema check).

### Reforecast bucket (`noaa-gefs-retrospective`, GEFSv12/reforecast/…)

- All target channels **FOUND**: `UGRD`/`VGRD` at *10 m above ground* (files
  named `ugrd_hgt`/`vgrd_hgt`), `TMP` at 2 m, `UGRD`/`VGRD`/`TMP` on pressure
  levels (1000–800 mb set in Days:1-10), `CAPE:surface`, `APCP:surface`.
- **APCP accumulation:** 3-h windows (0-3, 6-9, 12-15, …) **plus** native 6-h
  windows (0-6, 6-12, …) → **reset interval 3 h**; derive 6-h sums from
  consecutive 3-h windows or use the native 6-h window.
- **Lead times:** 3-hourly, f003–f240 (no f000 analysis lead in this product)
  → covers the 5-day (120 h) requirement.
- **Grid: AMBIGUOUS (mismatch #1)** — filenames carry no 0p25/0p50 token.
  NOAA documents the reforecast grid as 0.5°; confirm with one `wgrib2` read
  before bulk ingestion. *Reproducer:* `aws s3 ls "s3://noaa-gefs-retrospective/GEFSv12/reforecast/2013/2013110600/p01/Days:1-10/" --no-sign-request`

### Operational bucket (`noaa-gefs-pds`, gefs.YYYYMMDD/HH/atmos/pgrb2ap5/)

- 10 m winds, `TMP:2 m`, pressure-level U/V/T (full 10–1000 mb set),
  `APCP:surface` **FOUND**; grid **0.5° confirmed** (`0p50` filename token;
  a `pgrb2sp25` 0.25° product directory also exists).
- **CAPE: AMBIGUOUS (mismatch #2)** — in the ops pgrb2a product CAPE is at
  `180-0 mb above ground`, **not** `surface` as in the reforecast set. The
  pipeline's channel mapping must handle both namings (or read CAPE from
  `pgrb2b`), decided before cube extraction.
- APCP at f024 arrives as an 18–24 h 6-h window; 3-h windows appear at every
  3-h lead in ops (sampled f000/f024 only — full step scan is a Week 2 item).

### Tooling note (Herbie)

`herbie 2026.11.0` `gefs_reforecast` template raises an **upstream**
`AttributeError: 'Herbie' object has no attribute 'variable_level'`
(`herbie/models/gefs.py` line 161) — recorded verbatim in the report.
`src/inventory/probe_gefsv12.py` therefore falls back to reading the buckets
directly over HTTPS (S3 LIST + `.grib2.idx` text files only; **no bulk GRIB2
downloads**, per Week 1 scope). Exact attempted Herbie calls are preserved in
the report for reproduction on fixed Herbie releases.

## 4. GSMaP v8 alignment

Verified on the offline synthetic suite
(`reports/week1_inventory/gsmap_alignment.md`): hourly on-the-hour UTC naming
(`gsmap_gpv.YYYYMMDD.HHMM.v8[.dat].gz`), gap detection (injected 05:00Z gap
caught), off-hour file rejection, true-zero vs NaN vs missing-file policy, and
strict 3-h/6-h completeness (window missing > `max_missing` hours → **NaN**,
never a silent partial sum; tolerance knob demonstrated at 1 h). Domain crop
4–22°N / 115–130°E verified as a 181×151 (0.1°) grid with edges on the bounds.
**Real-granule verification is blocked until a sample day is staged** (bulk
downloads out of Week 1 scope): `python -m src.inventory.verify_gsmap --config config.yaml --manifest-or-dir <sample_dir>`.

## 5. Verified vs. blocked summary

**Verified locally:** 47/47 pytest (offline) · real IBTrACS fetch + manifest ·
real split build + all hard assertions + `--validate-only` · live GEFSv12
inventory probe (reforecast + ops) via direct S3 · GSMaP synthetic suite ·
offline-safe tracking wrapper (W&B/MLflow/no-op) · mock probe CI path.

**Blocked / deferred:** Herbie `gefs_reforecast` upstream bug (workaround in
place) · reforecast grid resolution confirmation (needs one GRIB read) · ops
CAPE level-name reconciliation · GSMaP real-granule verification (needs a
staged sample day) · bulk multi-storm GRIB2/Zarr downloads (explicitly out of
Week 1 scope).

## 6. Commands for the next machine / next session

```bash
python -m pytest
python -m src.splits.fetch_ibtracs --config config.yaml            # cached
python -m src.splits.build_ibtracs_splits --config config.yaml --validate-only
python -m src.inventory.probe_gefsv12 --config config.yaml --reforecast-date 2013-11-06 --ops-date 2025-09-01
python -m src.inventory.verify_gsmap --config config.yaml --synthetic-check
aws s3 ls "s3://noaa-gefs-retrospective/GEFSv12/reforecast/2013/2013110600/p01/Days:1-10/" --no-sign-request
aws s3 ls "s3://noaa-gefs-pds/gefs.20250901/00/atmos/pgrb2ap5/" --no-sign-request
```
