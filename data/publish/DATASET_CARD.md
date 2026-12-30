# zero-wrf-typhoon-rain: Zero-WRF typhoon rainfall storm cubes

GEFSv12 (5-member reforecasts 2000-2019; operational 00 UTC 2021-2026) +
GSMaP v8-aligned rainfall windows + Copernicus DEM GLO-30 static terrain,
regridded to a canonical 0.1-degree Philippine grid (4-22N, 115-130E,
anchor_filter=null), stored as float16 Zarr with zstd compression.

- 2 storm cubes, 0.01 GB on disk
- Splits: ops (1 storms), test (1 storms)
- Channels: ensemble mean/std/p90/max of u10, v10, tmp2m, cape, apcp;
  static elevation/slope/aspect/roughness/dist-to-coast/land-mask;
  storm-relative lead_time_hours, radial_distance_km, sin_theta/cos_theta,
  center_dist2land_km, landfall_flag, is_land/is_ocean;
  gsmap_accum3/6 + completeness masks
- Provenance: direct-S3 byte-range reads of NOAA GEFSv12 (no Herbie);
  CAPE levels normalized (cape_surface vs cape_180_0_above_ground);
  grids regridded from confirmed 0.25-deg (reforecast) / 0.5-deg (ops)
- CAVEAT: check cube metadata 'gsmap_mode' -- synthetic fixture until real
  GSMaP v8 granules are staged (see reports/week3_4_preflight.md)

## Citation

See CITATION.cff / zenodo.json at the repository root.
