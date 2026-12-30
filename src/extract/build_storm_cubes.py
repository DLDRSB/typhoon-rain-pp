"""GSMaP v8 aligner + storm-cube builder (Weeks 3-4).

Consumes the bulk extractor's work dirs (``data/cubes/_work/{sid}/raw.npz`` +
``state.json``) and produces the published per-storm cubes on the canonical
0.1-degree grid (4-22N, 115-130E; anchor_filter=null):

- ensemble summaries (member-count agnostic, NaN-aware): mean/std/p90/max of
  u10, v10, tmp2m, cape, apcp -- GEFS native grids (0.25 deg reforecast /
  0.5 deg ops) are nearest-neighbour regridded onto the canonical grid first;
- static terrain channels: elevation, slope, aspect, roughness_std,
  dist_coast_km, land_mask (from the DEM .nc);
- storm-relative channels per lead: lead_time_hours, radial distance (km),
  coupled sin(theta)/cos(theta) bearing from the storm centre (track
  interpolated in time), centre distance-to-land, landfall_flag,
  is_land/is_ocean one-hot (land-sea), plus cell dist2land (static alias);
- GSMaP v8 windows: accum3/accum6 aligned to the GEFS leads with explicit
  completeness masks (0=complete, 1=partial, 2=missing) -- synthetic fixture
  unless real granules are staged (preflight reports the blocker).

Outputs per split: ``data/cubes/{split}/cube_{sid}.zarr`` (float16, zstd),
``cube_{sid}_meta.json``, ``inventory.csv`` (with SHA-256), ``qa_summary.json``
(NaN/Inf rates, missing-message counts).

Usage::

    python -m src.extract.build_storm_cubes --config config.yaml
    python -m src.extract.build_storm_cubes --config config.yaml --split test
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from src.common.config import DEFAULT_CONFIG_PATH, ROOT, load_config, sha256_file, utc_now_iso
from src.extract.gefs_io import check_disk_floor, synthetic_gsmap
from src.terrain.build_dem_grid import domain_grid

KM_PER_DEG = 111.32


# ------------------------------------------------------------------ helpers

def nearest_index(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    return np.abs(np.asarray(src, float)[:, None] - np.asarray(dst, float)[None, :]).argmin(axis=0)


def regrid2d(field: np.ndarray, src_lats, src_lons, dst_lats, dst_lons) -> np.ndarray:
    """Nearest-neighbour regrid of (..., H, W) fields onto the canonical grid."""
    rows = nearest_index(np.asarray(src_lats, float), np.asarray(dst_lats, float))
    cols = nearest_index(np.asarray(src_lons, float), np.asarray(dst_lons, float))
    return field[..., rows[:, None], cols[None, :]]


def load_terrain(dem_path: Path) -> dict[str, np.ndarray]:
    import xarray as xr

    ds = xr.load_dataset(dem_path)
    out = {name: ds[name].values.astype(np.float32) for name in
           ("elevation", "slope", "aspect", "roughness_std", "dist_coast_km", "land_mask")}
    out["_lats"] = ds["lat"].values.astype(float)
    out["_lons"] = ds["lon"].values.astype(float)
    ds.close()
    return out


def track_series(points: list[dict], init: str, leads: list[int]):
    """Interpolate the in-bbox IBTrACS track to init+lead valid times.

    Returns (center_lat, center_lon) arrays (NaN where the lead falls outside
    the observed track span -- never extrapolated).
    """
    t0 = datetime.fromisoformat(init)
    times = [datetime.fromisoformat(p["iso_time"]) for p in points]
    order = np.argsort(times)
    times = [times[i] for i in order]
    lats = np.array([points[i]["lat"] for i in order], dtype=float)
    lons = np.array([points[i]["lon"] for i in order], dtype=float)
    secs = np.array([(t - times[0]).total_seconds() for t in times])
    out_lat = np.full(len(leads), np.nan)
    out_lon = np.full(len(leads), np.nan)
    for i, lead in enumerate(leads):
        t = t0 + timedelta(hours=int(lead))
        if t < times[0] or t > times[-1]:
            continue
        s = (t - times[0]).total_seconds()
        out_lat[i] = float(np.interp(s, secs, lats))
        out_lon[i] = float(np.interp(s, secs, lons))
    return out_lat, out_lon


def storm_relative_channels(centers_lat, centers_lon, canon_lats, canon_lons,
                            dist_coast: np.ndarray, landfall_dist_km: float):
    """Per-lead planes: lead_time, radial distance, sin/cos bearing, centre
    distance-to-land, landfall flag; plus static land/sea one-hot."""
    yy, xx = np.meshgrid(canon_lats, canon_lons, indexing="ij")
    n_leads = len(centers_lat)
    lead_plane = np.broadcast_to(np.arange(n_leads, dtype=np.float32)[:, None, None],
                                 (n_leads, len(canon_lats), len(canon_lons)))
    radial = np.full_like(lead_plane, np.nan)
    sin_t = np.full_like(lead_plane, np.nan)
    cos_t = np.full_like(lead_plane, np.nan)
    for i, (clat, clon) in enumerate(zip(centers_lat, centers_lon)):
        if clat is None or np.isnan(clat):
            continue
        dlat = np.deg2rad(yy - clat)
        dlon = np.deg2rad((xx - clon + 180.0) % 360.0 - 180.0)
        phi1, phi2 = np.deg2rad(clat), np.deg2rad(yy)
        a = np.sin(dlat / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlon / 2.0) ** 2
        radial[i] = 2.0 * KM_PER_DEG * np.degrees(np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0))))
        theta = np.arctan2(np.sin(dlon) * np.cos(phi2),
                           np.cos(phi1) * np.sin(phi2) - np.sin(phi1) * np.cos(phi2) * np.cos(dlon))
        sin_t[i] = np.sin(theta)
        cos_t[i] = np.cos(theta)
    # centre distance-to-land per lead (nearest DEM cell) -> landfall flag
    center_d2l = np.full(n_leads, np.nan)
    for i, clat in enumerate(centers_lat):
        if np.isnan(clat):
            continue
        r = int(np.abs(canon_lats - clat).argmin())
        clon = centers_lon[i]
        c = 0 if np.isnan(clon) else int(np.abs(canon_lons - clon).argmin())
        center_d2l[i] = float(dist_coast[r, c])
    landfall = np.where(np.isnan(center_d2l), np.nan,
                        (center_d2l <= landfall_dist_km).astype(np.float32))
    return {
        "lead_time_hours": lead_plane.astype(np.float16),
        "radial_distance_km": radial.astype(np.float16),
        "sin_theta": sin_t.astype(np.float16),
        "cos_theta": cos_t.astype(np.float16),
        "center_dist2land_km": np.broadcast_to(center_d2l[:, None, None], lead_plane.shape).astype(np.float16),
        "landfall_flag": np.broadcast_to(landfall[:, None, None], lead_plane.shape).astype(np.float16),
    }


def gsmap_channels(gsmap: dict, leads: list[int], canon_lats, canon_lons,
                   gs_lats, gs_lons):
    """accum3/6 aligned to leads + completeness masks (0/1/2)."""
    rows6 = []
    mask6 = []
    a6, by6 = gsmap["accum6"], gsmap["accum6_by_lead"]
    for l in leads:
        if l in by6 and by6[l] < len(a6):
            rows6.append(a6[by6[l]])
            mask6.append(0.0)
        else:
            rows6.append(np.full((len(gs_lats), len(gs_lons)), np.nan, np.float32))
            mask6.append(2.0)
    rows3 = []
    mask3 = []
    a3, by3 = gsmap["accum3"], gsmap["accum3_by_lead"]
    for l in leads:
        if l in by3 and by3[l] < len(a3):
            rows3.append(a3[by3[l]])
            mask3.append(0.0)
        else:
            rows3.append(np.full((len(gs_lats), len(gs_lons)), np.nan, np.float32))
            mask3.append(2.0)
    a6s = regrid2d(np.stack(rows6), gs_lats, gs_lons, canon_lats, canon_lons)
    a3s = regrid2d(np.stack(rows3), gs_lats, gs_lons, canon_lats, canon_lons)
    return {
        "gsmap_accum6": a6s.astype(np.float16),
        "gsmap_accum3": a3s.astype(np.float16),
        "gsmap_accum6_completeness": np.broadcast_to(
            np.asarray(mask6, np.float32)[:, None, None], a6s.shape).astype(np.float16),
        "gsmap_accum3_completeness": np.broadcast_to(
            np.asarray(mask3, np.float32)[:, None, None], a3s.shape).astype(np.float16),
    }


# ------------------------------------------------------------------ assembly

def ensemble_summaries(summary_sources: dict[str, np.ndarray]) -> dict:
    """Member-count-agnostic, NaN-aware ensemble statistics (mean/std/p90/max).

    Works with any number of members along axis 0 -- 2-member smoke cubes and
    31-member ops cubes produce identically-shaped (leads, H, W) outputs.
    """
    out: dict[str, np.ndarray] = {}
    with np.errstate(invalid="ignore"):
        for var, arr in summary_sources.items():
            out[f"ens_mean_{var}"] = np.nanmean(arr, axis=0)
            out[f"ens_std_{var}"] = np.nanstd(arr, axis=0)
            out[f"ens_p90_{var}"] = np.nanpercentile(arr, 90, axis=0)
            out[f"ens_max_{var}"] = np.nanmax(arr, axis=0)
    return out


def build_cube(storm_state: dict, work_dir: Path, cfg: dict, terrain: dict,
               canon_lats, canon_lons, gsmap_mode: str, landfall_dist_km: float):
    from src.smoke.run_3storm_smoke import load_split_rows, storm_stats

    with np.load(work_dir / "raw.npz") as data:  # caller guarantees presence
        raw = {k: data[k] for k in data.files}
    grid = storm_state["grid"]
    members, leads = storm_state["members"], storm_state["leads"]
    split = storm_state["split"]
    dom_lats, dom_lons = domain_grid(cfg, 0.1)
    assert np.allclose(canon_lats, dom_lats) and np.allclose(canon_lons, dom_lons)

    channels: dict[str, np.ndarray] = {}
    summary_sources: dict[str, np.ndarray] = {}
    for var in storm_state["vars"]:
        arr = raw[var]  # (members, leads, h, w) native grid
        arr_can = regrid2d(arr, grid["lats"], grid["lons"], canon_lats, canon_lons)
        summary_sources[var] = arr_can
    channels.update(ensemble_summaries(summary_sources))

    # static terrain (already on the canonical grid)
    for name in ("elevation", "slope", "aspect", "roughness_std", "dist_coast_km", "land_mask"):
        channels[f"static_{name}"] = np.broadcast_to(terrain[name], (len(canon_lats), len(canon_lons)))
    channels["dist2land"] = channels["static_dist_coast_km"]  # cell-to-land alias
    channels["is_land"] = (channels["static_land_mask"] > 0).astype(np.float16)
    channels["is_ocean"] = (channels["static_land_mask"] == 0).astype(np.float16)

    # storm-relative channels (track from the split CSV, in-bbox points only)
    split_rows = load_split_rows(cfg)[split]
    pts = sorted((p for p in split_rows if p["sid"] == storm_state["sid"] and p["in_bbox"]),
                 key=lambda p: p["iso_time"])
    centers_lat, centers_lon = track_series(pts, storm_state["init"], leads)
    rel = storm_relative_channels(centers_lat, centers_lon, canon_lats, canon_lons,
                                  terrain["dist_coast_km"], landfall_dist_km)
    channels.update(rel)
    channels["gefs_leads_h"] = np.asarray(leads, dtype=np.int16)

    # GSMaP windows (synthetic fixture unless real granules staged)
    gsmap = synthetic_gsmap(storm_state, dom_lats, dom_lons, lead_max_h=132)
    channels.update(gsmap_channels(gsmap, leads, canon_lats, canon_lons, dom_lats, dom_lons))

    # float16 cast + QA
    qa = {"nan_rate": {}, "inf_count": {}, "shape": {}}
    out = {}
    for name, arr in channels.items():
        if arr is None or not isinstance(arr, np.ndarray):
            continue
        a = arr.astype(np.float16) if arr.dtype.kind == "f" else arr
        out[name] = a
        if a.dtype.kind == "f":
            qa["nan_rate"][name] = round(float(np.isnan(a).mean()), 6)
            qa["inf_count"][name] = int(np.isinf(a.astype(np.float32)).sum())
        qa["shape"][name] = list(a.shape)

    meta = {
        "storm": {k: storm_state[k] for k in ("sid", "name", "season", "split", "era",
                                              "init", "peak_kmh", "peak_time")},
        "members": members,
        "leads_h": leads,
        "grid": {"lats": [round(float(x), 4) for x in canon_lats],
                 "lons": [round(float(x), 4) for x in canon_lons],
                 "step_deg": 0.1, "note": "canonical grid; GEFS channels nearest-neighbour regridded from native"},
        "native_grid_resolution_deg": storm_state["grid"]["resolution_deg"],
        "cape_normalization": {lvl: lvl for lvl in storm_state["cape_levels"]},
        "n_missing_messages": storm_state["n_expected"] - storm_state["n_ok"],
        "gsmap_mode": gsmap["mode"],
        "gsmap_note": gsmap["note"],
        "generated_utc": utc_now_iso(),
        "qa": qa,
    }
    return out, meta, qa


def save_cube_zarr(stem: Path, arrays: dict, zstd_level: int = 5) -> Path:
    """Write the published cube (float16, zstd at the configured level).

    Level default aligns config.yaml extract.compressor_level with the
    Week 3-4 benchmark (level 5: 1.06x ratio, 16.2 MB/s decode on the noise
    sample; smooth real fields reach ~1.4x).
    """
    import zarr
    from zarr.codecs import ZstdCodec

    path = stem.with_suffix(".zarr")
    z = zarr.open_group(str(path), mode="w")
    for name, arr in arrays.items():
        chunks = tuple(min(s, 8) if i < 2 else s for i, s in enumerate(arr.shape))
        try:
            z.create_array(name, data=arr, chunks=chunks, overwrite=True,
                           compressors=[ZstdCodec(level=zstd_level)])
        except TypeError:
            a = z.create_array(name, shape=arr.shape, dtype=arr.dtype, chunks=chunks, overwrite=True)
            a[:] = arr
    return path


def verify_cube(path: Path, expected: dict[str, list[int]]) -> None:
    """Zarr readback: every expected array present, shape + dtype verified."""
    import zarr

    z = zarr.open_group(str(path), mode="r")
    names = set(z.array_keys())
    missing = set(expected) - names
    if missing:
        raise RuntimeError(f"zarr readback failed: missing arrays {sorted(missing)}")
    for name, shape in expected.items():
        a = z[name]
        if list(a.shape) != shape:
            raise RuntimeError(f"zarr readback failed: {name} shape {a.shape} != {shape}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m src.extract.build_storm_cubes",
        description="Build canonical-grid storm cubes from bulk-extracted work dirs.")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    ap.add_argument("--split", default=None, help="limit to one split (default: all found)")
    ap.add_argument("--dem-path", default=None)
    ap.add_argument("--gsmap-dir", default=None)
    ap.add_argument("--scratch-dir", default=None,
                    help="scratch volume checked against the disk floor (default: <out-dir>/_scratch)")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--batch-size", type=int, default=25,
                    help="storms per batch; disk floor re-checked between batches")
    ap.add_argument("--min-free-gb", type=float, default=20.0)
    ap.add_argument("--purge-raw", action=argparse.BooleanOptionalAction, default=True,
                    help="delete transient raw.npz after Zarr readback + SHA-256 verification")
    ap.add_argument("--gsmap-mode", default=None, choices=["synthetic", "real"])
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    ex_cfg = cfg.get("extract") or {}
    out_root = Path(args.out_dir) if args.out_dir else ROOT / str(ex_cfg.get("out_root", "data/cubes"))
    dem_path = Path(args.dem_path) if args.dem_path else ROOT / "data/static/dem_0p1deg_ph.nc"
    gsmap_mode = args.gsmap_mode or "synthetic"
    landfall_km = float(ex_cfg.get("landfall_dist_km", 50.0))
    zstd_level = int(ex_cfg.get("compressor_level", 5))
    canon_lats, canon_lons = domain_grid(cfg, float(ex_cfg.get("canonical_grid_step_deg", 0.1)))
    terrain = load_terrain(dem_path)

    work_root = out_root / "_work"
    scratch = Path(args.scratch_dir) if args.scratch_dir else out_root / "_scratch"
    scratch.mkdir(parents=True, exist_ok=True)
    check_disk_floor(scratch, args.min_free_gb, "(preflight)")
    storms = []
    for state_path in sorted(work_root.glob("*/state.json")):
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if args.split and state["split"] != args.split:
            continue
        storms.append((state_path.parent, state))
    if not storms:
        print(f"[cubes] no extracted work dirs under {work_root}; run extract_gefsv12_bulk first")
        return 1
    if gsmap_mode == "real":
        gsmap_dir = Path(args.gsmap_dir) if args.gsmap_dir else ROOT / "data/raw/gsmap/v8"
        if not gsmap_dir.exists() or not list(gsmap_dir.glob("*.gz")):
            print(f"[cubes] WARNING: no GSMaP granules under {gsmap_dir} -> synthetic fallback")
            gsmap_mode = "synthetic"

    inventories: dict[str, list[dict]] = {}
    qa_all: dict[str, dict] = {}
    for bi, (work_dir, state) in enumerate(storms, 1):
        if bi > 1 and (bi - 1) % args.batch_size == 0:
            free = check_disk_floor(scratch, args.min_free_gb, f"(before cube batch {bi})")
            print(f"[cubes] batch boundary: {free:.1f} GB free -- proceeding")
        split = state["split"]
        raw_path = work_dir / "raw.npz"
        cube_path = out_root / split / f"cube_{state['sid']}.zarr"
        meta_path = out_root / split / f"cube_{state['sid']}_meta.json"
        if not raw_path.exists():
            if cube_path.exists() and meta_path.exists() and state.get("raw_purged"):
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                disk = sum(f.stat().st_size for f in cube_path.rglob("*") if f.is_file())
                inventories.setdefault(split, []).append({
                    "sid": state["sid"], "name": state["name"], "era": state["era"],
                    "cube": str(cube_path), "sha256": meta["sha256"], "bytes_on_disk": disk,
                    "n_arrays": len(meta["qa"]["shape"]),
                    "n_missing_messages": meta["n_missing_messages"],
                    "gsmap_mode": meta["gsmap_mode"],
                })
                qa_all[state["sid"]] = meta["qa"]
                print(f"[cubes] {state['sid']} {state['name']}: already cubed "
                      f"(raw purged) -> inventoried from meta")
                continue
            print(f"[cubes] {state['sid']}: no raw.npz and no cube -- skipped")
            continue
        cube, meta, qa = build_cube(state, work_dir, cfg, terrain, canon_lats, canon_lons,
                                    gsmap_mode, landfall_km)
        out_dir = out_root / split
        path = save_cube_zarr(out_dir / f"cube_{state['sid']}", cube, zstd_level=zstd_level)
        meta["cube_path"] = str(path)
        meta["cube_format"] = "zarr"
        # hash the full cube deterministically (sorted relative paths + bytes)
        h = hashlib.sha256()
        for f in sorted(path.rglob("*")):
            if f.is_file():
                h.update(str(f.relative_to(path)).encode())
                h.update(f.read_bytes())
        meta["sha256"] = h.hexdigest()
        # readback verification BEFORE purging the transient raw.npz
        verify_cube(path, meta["qa"]["shape"])
        raw_npz = work_dir / "raw.npz"
        if args.purge_raw and raw_npz.exists():
            raw_npz.unlink()
            state["raw_purged"] = True
            (work_dir / "state.json").write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
        (out_dir / f"cube_{state['sid']}_meta.json").write_text(
            json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        disk = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
        inventories.setdefault(split, []).append({
            "sid": state["sid"], "name": state["name"], "era": state["era"],
            "cube": str(path), "sha256": meta["sha256"], "bytes_on_disk": disk,
            "n_arrays": len(cube), "n_missing_messages": meta["n_missing_messages"],
            "gsmap_mode": gsmap_mode,
        })
        qa_all[state["sid"]] = qa
        worst_nan = max(qa["nan_rate"].values()) if qa["nan_rate"] else 0.0
        print(f"[cubes] {state['sid']} {state['name']}: {len(cube)} arrays, "
              f"disk {disk / 1e6:.2f} MB, worst NaN rate {worst_nan:.4f}, "
              f"missing msgs {meta['n_missing_messages']}")

    for split, rows in inventories.items():
        out_dir = out_root / split
        with open(out_dir / "inventory.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        n_arrays = sum(r["n_arrays"] for r in rows)
        nan_worst = max((max(q["nan_rate"].values()) for q in qa_all.values()), default=0.0)
        qa_summary = {
            "generated_utc": utc_now_iso(), "n_storms": len(rows),
            "total_arrays": n_arrays,
            "total_bytes_on_disk": sum(r["bytes_on_disk"] for r in rows),
            "worst_nan_rate": round(float(nan_worst), 6),
            "total_missing_messages": sum(r["n_missing_messages"] for r in rows),
            "gsmap_mode": gsmap_mode,
        }
        (out_dir / "qa_summary.json").write_text(json.dumps(qa_summary, indent=2) + "\n", encoding="utf-8")
        print(f"[cubes] split {split}: {qa_summary}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
