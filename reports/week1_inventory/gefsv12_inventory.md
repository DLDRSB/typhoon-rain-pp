# GEFSv12 Inventory Probe (Week 1)

- Generated: 2026-12-30T05:50:04Z
- Mode: **s3-direct**
- Channel flags: FOUND 15 | MISSING 0 | AMBIGUOUS 1
- Note: Herbie path failed (see attempts; e.g. upstream template bug in some herbie releases) -- inventory metadata was read directly from the NOAA S3 buckets over HTTPS (bucket LIST + .grib2.idx text only, no bulk GRIB2 downloads).

## Reforecast (GEFSv12, sample init)

- Status: **ok** | messages parsed: 2240

| channel | expected | status | detail |
|---|---|---|---|
| ugrd_10m | UGRD:10 m above ground | **FOUND** | 80 message(s) at level '10 m above ground'; leads(h): [3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 36, 39, 42, 45, 48, 51, 54, 57, 60, 63, 66, 69, 72, 75, 78, 81, 84, 87, 90, 93, 96, 99, 102, 105, 108, 111, 114, 117, 120, 123, 126, 129, 132, 135, 138, 141, 144, 147, 150, 153, 156, 159, 162, 165, 168, 171, 174, 177, 180, 183, 186, 189, 192, 195, 198, 201, 204, 207, 210, 213, 216, 219, 222, 225, 228, 231, 234, 237, 240] |
| vgrd_10m | VGRD:10 m above ground | **FOUND** | 80 message(s) at level '10 m above ground'; leads(h): [3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 36, 39, 42, 45, 48, 51, 54, 57, 60, 63, 66, 69, 72, 75, 78, 81, 84, 87, 90, 93, 96, 99, 102, 105, 108, 111, 114, 117, 120, 123, 126, 129, 132, 135, 138, 141, 144, 147, 150, 153, 156, 159, 162, 165, 168, 171, 174, 177, 180, 183, 186, 189, 192, 195, 198, 201, 204, 207, 210, 213, 216, 219, 222, 225, 228, 231, 234, 237, 240] |
| tmp_2m | TMP:2 m above ground | **FOUND** | 80 message(s) at level '2 m above ground'; leads(h): [3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 36, 39, 42, 45, 48, 51, 54, 57, 60, 63, 66, 69, 72, 75, 78, 81, 84, 87, 90, 93, 96, 99, 102, 105, 108, 111, 114, 117, 120, 123, 126, 129, 132, 135, 138, 141, 144, 147, 150, 153, 156, 159, 162, 165, 168, 171, 174, 177, 180, 183, 186, 189, 192, 195, 198, 201, 204, 207, 210, 213, 216, 219, 222, 225, 228, 231, 234, 237, 240] |
| ugrd_pres | UGRD on pressure levels | **FOUND** | pressure levels present: 1000 mb, 800 mb, 850 mb, 900 mb, 925 mb, 950 mb, 975 mb |
| vgrd_pres | VGRD on pressure levels | **FOUND** | pressure levels present: 1000 mb, 800 mb, 850 mb, 900 mb, 925 mb, 950 mb, 975 mb |
| tmp_pres | TMP on pressure levels | **FOUND** | pressure levels present: 1000 mb, 800 mb, 850 mb, 900 mb, 925 mb, 950 mb, 975 mb |
| cape_sfc | CAPE:surface | **FOUND** | 80 message(s) at level 'surface'; leads(h): [3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 36, 39, 42, 45, 48, 51, 54, 57, 60, 63, 66, 69, 72, 75, 78, 81, 84, 87, 90, 93, 96, 99, 102, 105, 108, 111, 114, 117, 120, 123, 126, 129, 132, 135, 138, 141, 144, 147, 150, 153, 156, 159, 162, 165, 168, 171, 174, 177, 180, 183, 186, 189, 192, 195, 198, 201, 204, 207, 210, 213, 216, 219, 222, 225, 228, 231, 234, 237, 240] |
| apcp_sfc | APCP:surface (accum precip) | **FOUND** | 80 message(s) at level 'surface'; leads(h): [3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 36, 39, 42, 45, 48, 51, 54, 57, 60, 63, 66, 69, 72, 75, 78, 81, 84, 87, 90, 93, 96, 99, 102, 105, 108, 111, 114, 117, 120, 123, 126, 129, 132, 135, 138, 141, 144, 147, 150, 153, 156, 159, 162, 165, 168, 171, 174, 177, 180, 183, 186, 189, 192, 195, 198, 201, 204, 207, 210, 213, 216, 219, 222, 225, 228, 231, 234, 237, 240] |

### Explicit flags

- (none)

### Grid resolution

- status: **AMBIGUOUS** | no 0p25/0p50 token found in filenames; inspect the bucket layout manually

### Lead times

- status: **FOUND** | observed leads (h): [3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 36, 39, 42, 45, 48, 51, 54, 57, 60, 63, 66, 69, 72, 75, 78, 81, 84, 87, 90, 93, 96, 99, 102, 105, 108, 111, 114, 117, 120, 123, 126, 129, 132, 135, 138, 141, 144, 147, 150, 153, 156, 159, 162, 165, 168, 171, 174, 177, 180, 183, 186, 189, 192, 195, 198, 201, 204, 207, 210, 213, 216, 219, 222, 225, 228, 231, 234, 237, 240]
- inferred step: 3h | covers 5-day requirement: True
- max observed lead 240h vs required 120h (5 days); inferred step 3h (sample probe: set --lead-hours 0,3,6,...,120 for the full step)

### APCP accumulation

- status: **FOUND** | windows: [[0, 3], [0, 6], [6, 9], [6, 12], [12, 15], [12, 18], [18, 21], [18, 24], [24, 27], [24, 30], [30, 33], [30, 36], [36, 39], [36, 42], [42, 45], [42, 48], [48, 51], [48, 54], [54, 57], [54, 60], [60, 63], [60, 66], [66, 69], [66, 72], [72, 75], [72, 78], [78, 81], [78, 84], [84, 87], [84, 90], [90, 93], [90, 96], [96, 99], [96, 102], [102, 105], [102, 108], [108, 111], [108, 114], [114, 117], [114, 120], [120, 123], [120, 126], [126, 129], [126, 132], [132, 135], [132, 138], [138, 141], [138, 144], [144, 147], [144, 150], [150, 153], [150, 156], [156, 159], [156, 162], [162, 165], [162, 168], [168, 171], [168, 174], [174, 177], [174, 180], [180, 183], [180, 186], [186, 189], [186, 192], [192, 195], [192, 198], [198, 201], [198, 204], [204, 207], [204, 210], [210, 213], [210, 216], [216, 219], [216, 222], [222, 225], [222, 228], [228, 231], [228, 234], [234, 237], [234, 240]] | reset interval: 3h
- 3-h accumulation windows present alongside 6-h windows: derive 6-h sums from consecutive 3-h windows (e.g. 0-3 + 3-6) or use the native 0-6 window; watch for accumulation resets at window boundaries

### Herbie attempts / errors

- `Herbie(date='2013-11-06', model='gefs_reforecast', member=1, lead_time='0h')` -> failed: AttributeError: 'Herbie' object has no attribute 'variable_level'
- `Herbie(date='2013-11-06', model='gefsreforecast', member=1, lead_time='0h')` -> failed: AttributeError: module 'herbie.models' has no attribute 'gefsreforecast'
- `probe-reforecast` -> herbie blocked: Herbie(date='2013-11-06', model='gefs_reforecast', member=1, lead_time='0h') -> AttributeError: 'Herbie' object has no attribute 'variable_level'; Herbie(date='2013-11-06', model='gefsreforecast', member=1, lead_time='0h') -> AttributeError: module 'herbie.models' has no attribute 'gefsreforecast'
- `S3 list https://noaa-gefs-retrospective.s3.amazonaws.com/?prefix=GEFSv12/reforecast/2013/2013110600/p01/Days:1-10/` -> ok (122 keys)
- `S3 GET GEFSv12/reforecast/2013/2013110600/p01/Days:1-10/apcp_sfc_2013110600_p01.grib2.idx` -> ok (80 messages)
- `S3 GET GEFSv12/reforecast/2013/2013110600/p01/Days:1-10/cape_sfc_2013110600_p01.grib2.idx` -> ok (80 messages)
- `S3 GET GEFSv12/reforecast/2013/2013110600/p01/Days:1-10/tmp_2m_2013110600_p01.grib2.idx` -> ok (80 messages)
- `S3 GET GEFSv12/reforecast/2013/2013110600/p01/Days:1-10/tmp_pres_2013110600_p01.grib2.idx` -> ok (560 messages)
- `S3 GET GEFSv12/reforecast/2013/2013110600/p01/Days:1-10/ugrd_hgt_2013110600_p01.grib2.idx` -> ok (160 messages)
- `S3 GET GEFSv12/reforecast/2013/2013110600/p01/Days:1-10/ugrd_pres_2013110600_p01.grib2.idx` -> ok (560 messages)
- `S3 GET GEFSv12/reforecast/2013/2013110600/p01/Days:1-10/vgrd_hgt_2013110600_p01.grib2.idx` -> ok (160 messages)
- `S3 GET GEFSv12/reforecast/2013/2013110600/p01/Days:1-10/vgrd_pres_2013110600_p01.grib2.idx` -> ok (560 messages)

### Bucket discovery (direct S3 probe)

- bucket: `https://noaa-gefs-retrospective.s3.amazonaws.com`
- prefix: `GEFSv12/reforecast/2013/2013110600/p01/Days:1-10/`
- member probed: p01 (reforecast set is c00 + p01..p04 = 5 members)
- available variable_level files (61): acpcp_sfc, apcp_sfc, cape_sfc, cin_sfc, dlwrf_sfc, dswrf_sfc, gflux_sfc, gust_sfc, hgt_ceiling, hgt_hybr, hgt_pres, hgt_pres_abv700mb, hgt_sfc, hlcy_hgt, lhtfl_sfc, ncpcp_sfc, pbl_hgt, pres_hybr, pres_msl, pres_mslet, pres_pvor, pres_sfc, pvort_isen, pwat_eatm, rh_hybr, sfcr_sfc, shtfl_sfc, soilw_bgrnd, spfh_2m, spfh_pres, spfh_pres_abv700mb, tcdc_eatm, tmax_2m, tmin_2m, tmp_2m, tmp_hybr, tmp_pres, tmp_pres_abv700mb, tmp_pvor, tmp_sfc, tozne_eatm, tsoil_bgrnd, uflx_sfc, ugrd_hgt, ugrd_hybr, ugrd_pres, ugrd_pres_abv700mb, ugrd_pvor, ulwrf_sfc, ulwrf_tatm, uswrf_sfc, vflx_sfc, vgrd_hgt, vgrd_hybr, vgrd_pres, vgrd_pres_abv700mb, vgrd_pvor, vvel_pres, vvel_pres_abv700mb, watr_sfc, weasd_sfc
- .idx files probed: apcp_sfc, cape_sfc, tmp_2m, tmp_pres, ugrd_hgt, ugrd_pres, vgrd_hgt, vgrd_pres

## Operational 00 UTC (stress test)

- Status: **ok** | messages parsed: 156

| channel | expected | status | detail |
|---|---|---|---|
| ugrd_10m | UGRD:10 m above ground | **FOUND** | 2 message(s) at level '10 m above ground'; leads(h): [24] |
| vgrd_10m | VGRD:10 m above ground | **FOUND** | 2 message(s) at level '10 m above ground'; leads(h): [24] |
| tmp_2m | TMP:2 m above ground | **FOUND** | 2 message(s) at level '2 m above ground'; leads(h): [24] |
| ugrd_pres | UGRD on pressure levels | **FOUND** | pressure levels present: 10 mb, 100 mb, 1000 mb, 200 mb, 250 mb, 300 mb, 400 mb, 50 mb, 500 mb, 700 mb, 850 mb, 925 mb |
| vgrd_pres | VGRD on pressure levels | **FOUND** | pressure levels present: 10 mb, 100 mb, 1000 mb, 200 mb, 250 mb, 300 mb, 400 mb, 50 mb, 500 mb, 700 mb, 850 mb, 925 mb |
| tmp_pres | TMP on pressure levels | **FOUND** | pressure levels present: 10 mb, 100 mb, 1000 mb, 200 mb, 250 mb, 50 mb, 500 mb, 700 mb, 850 mb, 925 mb |
| cape_sfc | CAPE:surface | **AMBIGUOUS** | CAPE present at levels ['180-0 mb above ground'] but not 'surface' |
| apcp_sfc | APCP:surface (accum precip) | **FOUND** | 1 message(s) at level 'surface'; leads(h): [24] |

### Explicit flags

- [AMBIGUOUS] cape_sfc: CAPE present at levels ['180-0 mb above ground'] but not 'surface'

### Grid resolution

- status: **FOUND** | grid appears to be 0.5 degree (from filenames)
- evidence: filename token '0p50'

### Lead times

- status: **FOUND** | observed leads (h): [24]
- inferred step: Noneh | covers 5-day requirement: False
- max observed lead 24h vs required 120h (5 days); inferred step Noneh (sample probe: set --lead-hours 0,3,6,...,120 for the full step)

### APCP accumulation

- status: **FOUND** | windows: [[18, 24]] | reset interval: 6h
- 6-h accumulation windows only; no 3-h resets visible in the sample

### Herbie attempts / errors

- `Herbie(date='2025-09-01 00:00', model='gefs', member=1, lead_time='0h')` -> failed: UnicodeEncodeError: 'charmap' codec can't encode character '\u2705' in position 0: character maps to <undefined>
- `Herbie(date='2025-09-01 00:00', model='gefs', member=1, fxx=0)` -> failed: UnicodeEncodeError: 'charmap' codec can't encode character '\u2705' in position 0: character maps to <undefined>
- `probe-ops` -> herbie blocked: Herbie(date='2025-09-01 00:00', model='gefs', member=1, lead_time='0h') -> UnicodeEncodeError: 'charmap' codec can't encode character '\u2705' in position 0: character maps to <undefined>; Herbie(date='2025-09-01 00:00', model='gefs', member=1, fxx=0) -> UnicodeEncodeError: 'charmap' codec can't encode character '\u2705' in position 0: character maps to <undefined>
- `S3 list https://noaa-gefs-pds.s3.amazonaws.com/?prefix=gefs.20250901/00/atmos/pgrb2ap5/gep01.t00z.pgrb2a.0p50.` -> ok (362 keys)
- `S3 GET gefs.20250901/00/atmos/pgrb2ap5/gep01.t00z.pgrb2a.0p50.f000.idx` -> ok (71 messages)
- `S3 GET gefs.20250901/00/atmos/pgrb2ap5/gep01.t00z.pgrb2a.0p50.f024.idx` -> ok (85 messages)

### Bucket discovery (direct S3 probe)

- bucket: `https://noaa-gefs-pds.s3.amazonaws.com`
- prefix: `gefs.20250901/00/atmos/pgrb2ap5/`
- member probed: gep01 (ops set is gec00 + gep01..gep30 + geavg/geens = 31 members)
- product: pgrb2ap5 (0.5 deg); a pgrb2sp25 (0.25 deg) product directory also exists
- .idx files probed: gefs.20250901/00/atmos/pgrb2ap5/gep01.t00z.pgrb2a.0p50.f000.idx, gefs.20250901/00/atmos/pgrb2ap5/gep01.t00z.pgrb2a.0p50.f024.idx

## Reproducer commands (network-enabled target machine)

    python -m src.inventory.probe_gefsv12 --config config.yaml --reforecast-date 2013-11-06 --lead-hours 0,24
    python -m src.inventory.probe_gefsv12 --config config.yaml --reforecast-date 2013-11-06 --ops-date 2025-09-01 --lead-hours 0,24
    # retrospective bucket discovery (read-only; expected s3://noaa-gefs-retrospective/):
    aws s3 ls "s3://noaa-gefs-retrospective/GEFSv12/reforecast/2013/2013110600/p01/Days:1-10/" --no-sign-request
    # operational archive discovery (pgrb2ap5 = 0.5 deg):
    aws s3 ls "s3://noaa-gefs-pds/gefs.20250901/00/atmos/pgrb2ap5/" --no-sign-request
    # docs: https://herbie.readthedocs.io (adjust Herbie kwargs to your version)
