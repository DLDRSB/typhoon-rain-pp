# Weeks 3-4 Preflight & Auth Gate

Generated: 2026-12-30T09:24:28Z

## Earth Engine (Copernicus DEM GLO-30)

- Status: **SYNTHETIC_FALLBACK** | earthengine-api not importable: ModuleNotFoundError("No module named 'ee'")
- Note: DEM remains SYNTHETIC (mode from dem_0p1deg_ph_metadata.json) until EE auth; bulk cubes must not be treated as real-terrain products.
- Unblock commands:
    pip install earthengine-api
    earthengine authenticate
    python -m src.terrain.build_dem_grid --config config.yaml --mode ee

## GSMaP v8 (JAX G-Portal)

- Status: **SYNTHETIC_FALLBACK** | no granules under C:\project\typhoon-rain-pp\data\raw\gsmap\v8; auth env: False
- Note: GSMaP windows in cubes are the deterministic synthetic fixture.
- Unblock commands:
    register at https://www.gportal.jp/ (GSMaP v8, hourly GPV)
    stage files as data/raw/gsmap/v8/gsmap_gpv.YYYYMMDD.HHMM.v8.dat.gz
    python -m src.inventory.verify_gsmap --config config.yaml --manifest-or-dir data/raw/gsmap/v8/

## NOAA S3 reachability

- Status: **REACHABLE** | listing status 200

## Disk headroom

- {"scratch": "C:\\project\\typhoon-rain-pp\\data\\cubes\\_scratch", "free_gb": 215.6, "min_free_gb": 20.0, "floor_ok": true}

