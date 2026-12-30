# GSMaP v8 Alignment Check (Week 1)

- Generated: 2026-12-30T05:50:05Z
- Mode: **synthetic** (synthetic day 2018-09-13)

## 1. Timestamp & gap conventions

- Convention: hourly, on the hour, UTC; naming gsmap_gpv.<YYYYMMDD>.<HHMM>.v8[.dat].gz
- Status: **AMBIGUOUS** | files: 24 | parsed: 24
- Span: 2018-09-13T00:00:00+00:00 .. 2018-09-13T23:00:00+00:00
- Gaps: ['2018-09-13T05:00:00+00:00']
- Off-hour files: ['2018-09-13T05:30:00+00:00']
- Unparseable names: none

## 2. Domain cropping (4-22N, 115-130E)

- Status: **FOUND** | step: 0.1 deg | grid: 181 lats x 151 lons
- Extents: lat [4.0, 22.0], lon [115.0, 130.0]
- Rule: keep 4.0 <= lat <= 22.0 and 115.0 <= lon <= 130.0 (anchor_filter=None: no sub-region)
- crop edges land exactly on the domain bounds

## 3. 3-h / 6-h accumulation rules

Strict completeness by default: a window missing more than `max_missing` hours (default 0) is emitted as **NaN**, never as 0 and never as a silent partial sum. The tolerance is a knob, not a default.

- 00:00 +3h: strict -> ok (total=9.9, missing=0, nan_pixels=False); tolerant -> ok (total=9.9, missing=0)
- 03:00 +3h: strict -> incomplete->nan (total=None, missing=1, nan_pixels=False); tolerant -> ok (total=15.3, missing=1)
- 00:00 +6h: strict -> incomplete->nan (total=None, missing=1, nan_pixels=False); tolerant -> ok (total=25.2, missing=1)
- 03:00 +6h: strict -> incomplete->nan (total=None, missing=1, nan_pixels=False); tolerant -> ok (total=42.9, missing=1)

## 4. True zeros vs NaN vs missing files

- file present, pixel value 0.0 -> TRUE ZERO rain (valid; contributes 0 to sums)
- file present, pixel NaN/None -> missing pixel: excluded from the sum; window completeness unaffected
- file absent -> missing granule: with max_missing=0 the whole 3-h/6-h window becomes NaN
- sentinel values (e.g. -999.9 in some GSMaP binary products) are mapped to NaN at ingestion and never counted as rain

## 5. Flags

- [GAP_DETECTED] missing granule at 2018-09-13T05:00Z (intentional); strict rule turns any window covering it into NaN
- [OFF_HOUR_FILE_REJECTED] gsmap_gpv.20180913.0530.v8.dat.gz parses but is not on the hour -> flagged
- [TRUE_ZERO_OK] 02:00Z granule with all-zero values is valid rain-free data, not missing
- [NAN_PIXELS_TRACKED] 07:00Z granule NaN pixels are excluded, never counted as 0 rain

## 6. Real-data verification & next commands (target machine)

- Status: **blocked** | no real GSMaP v8 granules were supplied (--manifest-or-dir); bulk ingestion is explicitly out of Week 1 scope

    python -m src.inventory.verify_gsmap --config config.yaml --manifest-or-dir data/raw/gsmap/v8/sample_day/
