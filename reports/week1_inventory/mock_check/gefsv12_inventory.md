# GEFSv12 Inventory Probe (Week 1)

- Generated: 2026-12-30T05:51:27Z
- Mode: **mock** (mock fixture: `tests/fixtures/mock_gefsv12_inventory.json`)
- Channel flags: FOUND 8 | MISSING 0 | AMBIGUOUS 0
- Note: mock inventory snapshot: validates schema-checking logic offline; not evidence about the real archive

## Reforecast (GEFSv12, sample init)

- Status: **ok** | messages parsed: 78

| channel | expected | status | detail |
|---|---|---|---|
| ugrd_10m | UGRD:10 m above ground | **FOUND** | 9 message(s) at level '10 m above ground'; leads(h): [0, 3, 6, 12, 24, 48, 72, 96, 120] |
| vgrd_10m | VGRD:10 m above ground | **FOUND** | 9 message(s) at level '10 m above ground'; leads(h): [0, 3, 6, 12, 24, 48, 72, 96, 120] |
| tmp_2m | TMP:2 m above ground | **FOUND** | 9 message(s) at level '2 m above ground'; leads(h): [0, 3, 6, 12, 24, 48, 72, 96, 120] |
| ugrd_pres | UGRD on pressure levels | **FOUND** | pressure levels present: 850 mb |
| vgrd_pres | VGRD on pressure levels | **FOUND** | pressure levels present: 850 mb |
| tmp_pres | TMP on pressure levels | **FOUND** | pressure levels present: 500 mb |
| cape_sfc | CAPE:surface | **FOUND** | 9 message(s) at level 'surface'; leads(h): [0, 3, 6, 12, 24, 48, 72, 96, 120] |
| apcp_sfc | APCP:surface (accum precip) | **FOUND** | 15 message(s) at level 'surface'; leads(h): [3, 6, 12, 24, 48, 72, 96, 120] |

### Explicit flags

- (none)

### Grid resolution

- status: **FOUND** | grid appears to be 0.5 degree (from filenames)
- evidence: filename token '0p50'

### Lead times

- status: **FOUND** | observed leads (h): [0, 3, 6, 12, 24, 48, 72, 96, 120]
- inferred step: 3h | covers 5-day requirement: True
- max observed lead 120h vs required 120h (5 days); inferred step 3h (sample probe: set --lead-hours 0,3,6,...,120 for the full step)

### APCP accumulation

- status: **FOUND** | windows: [[0, 3], [0, 6], [3, 6], [6, 12], [9, 12], [18, 24], [21, 24], [42, 48], [45, 48], [66, 72], [69, 72], [90, 96], [93, 96], [114, 120], [117, 120]] | reset interval: 3h
- 3-h accumulation windows present alongside 6-h windows: derive 6-h sums from consecutive 3-h windows (e.g. 0-3 + 3-6) or use the native 0-6 window; watch for accumulation resets at window boundaries

### Herbie attempts / errors

- (no live Herbie attempts were made)

## Operational 00 UTC (stress test)

Not requested (pass `--ops-date YYYY-MM-DD`).

## Reproducer commands (network-enabled target machine)

    python -m src.inventory.probe_gefsv12 --config config.yaml --reforecast-date 2013-11-06 --lead-hours 0,24
    python -m src.inventory.probe_gefsv12 --config config.yaml --reforecast-date 2013-11-06 --ops-date <YYYY-MM-DD> --lead-hours 0,24
    # retrospective bucket discovery (read-only; expected s3://noaa-gefs-retrospective/):
    aws s3 ls "s3://noaa-gefs-retrospective/GEFSv12/reforecast/<YYYY>/<YYYYMMDDHH>/p01/Days:1-10/" --no-sign-request
    # operational archive discovery (pgrb2ap5 = 0.5 deg):
    aws s3 ls "s3://noaa-gefs-pds/gefs.<YYYYMMDD>/<HH>/atmos/pgrb2ap5/" --no-sign-request
    # docs: https://herbie.readthedocs.io (adjust Herbie kwargs to your version)
