"""Build the static terrain grid for the Philippine domain (Week 2).

Pulls Copernicus DEM GLO-30 (``COPERNICUS/DEM/GLO30_2024_1``) via Google
Earth Engine when credentials are available, and always offers a synthetic
offline fixture mode so tests and CI never touch the network.

Earth Engine call order follows the Week 2 contract explicitly:
mosaic -> setDefaultProjection() -> ee.Terrain.slope()/aspect().

Outputs (``data/static/``):
- ``dem_0p1deg_ph.nc``  -- elevation, slope, aspect, roughness (std dev),
  land mask, distance to coast, aggregated to 0.1 deg over 4-22N, 115-130E
- ``dem_0p1deg_ph_metadata.json`` -- provenance + mode + notes

Usage::

    python -m src.terrain.build_dem_grid --config config.yaml --mode auto
    python -m src.terrain.build_dem_grid --config config.yaml --mode synthetic
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import deque
from pathlib import Path

import numpy as np

from src.common.config import DEFAULT_CONFIG_PATH, ROOT, load_config, utc_now_iso

LAND_ELEV_THRESHOLD_M = 0.5
KM_PER_DEG_LAT = 111.32


class TerrainBlocker(RuntimeError):
    """Raised when the real (Earth Engine) path is unavailable."""


# ------------------------------------------------------------------ helpers

def domain_grid(cfg: dict, step: float = 0.1):
    dom = cfg["domain"]
    n_lat = int(round((dom["lat_max"] - dom["lat_min"]) / step)) + 1
    n_lon = int(round((dom["lon_max"] - dom["lon_min"]) / step)) + 1
    lats = np.round(dom["lat_min"] + np.arange(n_lat) * step, 6)
    lons = np.round(dom["lon_min"] + np.arange(n_lon) * step, 6)
    return lats, lons


# -------------------------------------------------- synthetic fixture mode

def synthetic_elevation(lats: np.ndarray, lons: np.ndarray, seed: int = 20241101) -> np.ndarray:
    """Deterministic archipelago-like elevation field (METADATA FIXTURE ONLY).

    Gaussian island blobs on an ocean base. Positioned to resemble the
    Philippine archipelago (incl. an Eastern Visayas island) so downstream
    cropping/aggregation logic is exercised realistically, but these are NOT
    real Copernicus DEM values.
    """
    yy, xx = np.meshgrid(lats, lons, indexing="ij")
    elev = np.full(yy.shape, -50.0)
    islands = [
        (7.4, 125.4, 1.7, 1.1, 900.0, 2.0),    # Mindanao
        (10.9, 122.8, 1.2, 0.9, 1000.0, 2.2),  # Panay / Negros
        (11.6, 125.0, 1.1, 0.6, 700.0, 2.1),   # Samar / Leyte
        (15.2, 121.2, 1.6, 0.7, 1500.0, 2.3),  # Luzon / Cordillera
        (16.6, 121.1, 0.7, 0.4, 1900.0, 2.6),  # high peaks
        (13.2, 123.4, 0.8, 0.5, 800.0, 2.0),   # Bicol
        (9.9, 118.4, 1.1, 0.6, 700.0, 2.1),    # Palawan
        (14.6, 121.2, 0.5, 0.3, 700.0, 2.2),   # Manila side
    ]
    for clat, clon, sy, sx, amp, sharp in islands:
        d2 = ((yy - clat) / sy) ** 2 + ((xx - clon) / sx) ** 2
        blob = amp * np.exp(-sharp * d2)
        inside = d2 <= 1.0
        elev = np.where(inside, np.maximum(elev, blob), elev)
    rng = np.random.default_rng(seed)
    land = elev > LAND_ELEV_THRESHOLD_M
    elev = np.where(land, elev + rng.normal(0.0, 12.0, elev.shape), elev)
    return np.clip(elev, -110.0, 3000.0)


# --------------------------------------------------------- derived channels

def land_mask(elev: np.ndarray) -> np.ndarray:
    return elev > LAND_ELEV_THRESHOLD_M


def derive_slope_aspect(elev: np.ndarray, lats: np.ndarray, lons: np.ndarray,
                        step_deg: float = 0.1):
    """Slope (deg) and compass aspect (deg, 0=N, clockwise) from gradients.

    Gradients use metric cell sizes (dy = 111.32 km/deg; dx scaled by cos(lat)).
    Aspect is the direction the slope FACES (steepest descent): a west-facing
    slope (terrain rising eastward) has aspect 270 deg.
    """
    dlat = np.gradient(elev, axis=0) / (KM_PER_DEG_LAT * 1000.0 * step_deg)   # per m northward
    per_m_east = KM_PER_DEG_LAT * 1000.0 * np.cos(np.deg2rad(lats)) * step_deg
    dlon = np.gradient(elev, axis=1) / per_m_east[:, None]                    # per m eastward
    slope = np.degrees(np.arctan(np.sqrt(dlon ** 2 + dlat ** 2)))
    aspect = (np.degrees(np.arctan2(-dlon, -dlat))) % 360.0
    return slope, aspect


def derive_roughness(elev: np.ndarray) -> np.ndarray:
    """Local std dev of elevation in a 3x3 neighborhood (m)."""
    mean = np.ones((3, 3)) / 9.0
    m = _convolve2d(elev, mean)
    m2 = _convolve2d(elev ** 2, mean)
    return np.sqrt(np.maximum(m2 - m ** 2, 0.0))


def _convolve2d(a: np.ndarray, k: np.ndarray) -> np.ndarray:
    pad = k.shape[0] // 2
    ap = np.pad(a, pad, mode="edge")
    out = np.zeros_like(a, dtype=float)
    for i in range(k.shape[0]):
        for j in range(k.shape[1]):
            out += k[i, j] * ap[i:i + a.shape[0], j:j + a.shape[1]]
    return out


def derive_dist_to_coast(land: np.ndarray, cell_km: float = 11.1) -> np.ndarray:
    """Distance to the nearest land/sea boundary, in km (approximate).

    Multi-source BFS from coastline cells (unit cell cost; cell_km is the mean
    0.1-deg cell size -- documented approximation, anisotropy <= ~7% at 22N).
    Coastline cells themselves get distance 0.
    """
    nlat, nlon = land.shape
    pad = np.pad(land, 1, mode="constant", constant_values=False)
    coast = np.zeros_like(land)
    for di, dj in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        coast |= land != pad[1 + di:1 + di + nlat, 1 + dj:1 + dj + nlon]
    dist = np.full(land.shape, np.inf)
    dist[coast] = 0.0
    frontier = deque(zip(*np.where(coast)))
    while frontier:
        i, j = frontier.popleft()
        d = dist[i, j] + 1
        for di, dj in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            ni, nj = i + di, j + dj
            if 0 <= ni < nlat and 0 <= nj < nlon and dist[ni, nj] > d:
                dist[ni, nj] = d
                frontier.append((ni, nj))
    return dist * cell_km


# ------------------------------------------------------------ Earth Engine

def fetch_ee_dem(lats: np.ndarray, lons: np.ndarray, ee_dataset: str):
    """Real Copernicus DEM GLO-30 fetch via Earth Engine.

    Contract order: mosaic -> setDefaultProjection -> Terrain.slope/aspect.
    Raises TerrainBlocker when the API/auth is unavailable. Distance to coast
    is derived from the DEM land mask with fastDistanceTransform (pixels *
    cell size), then post-processed identically to the synthetic path.
    """
    try:
        import ee  # noqa
    except Exception as exc:
        raise TerrainBlocker(
            f"earthengine-api not importable ({exc!r}); "
            "install with `pip install earthengine-api` and run "
            "`earthengine authenticate` (and `ee.Initialize(project=<id>)`)") from exc
    try:
        try:
            ee.Initialize()
        except Exception as exc:
            raise TerrainBlocker(
                "Earth Engine init failed; run `earthengine authenticate` and "
                f"`ee.Initialize(project=<your-ee-project-id>)` ({exc!r})") from exc
        lon_min, lon_max = float(lons[0]), float(lons[-1])
        lat_min, lat_max = float(lats[0]), float(lats[-1])
        roi = ee.Geometry.Rectangle([lon_min, lat_min, lon_max, lat_max])
        # 1) mosaic (GLO30 ships as tiles)
        dem_img = (ee.ImageCollection(ee_dataset).select("DEM")
                   .filterBounds(roi).mosaic())
        # 2) setDefaultProjection BEFORE Terrain ops (contract)
        dem_img = dem_img.setDefaultProjection(crs="EPSG:4326", scale=111.32)
        # 3) terrain products
        slope_img = ee.Terrain.slope(dem_img)
        aspect_img = ee.Terrain.aspect(dem_img)
        land = dem_img.gt(LAND_ELEV_THRESHOLD_M)
        dist_img = (land.fastDistanceTransform().sqrt()
                    .multiply(111.32 * 0.1).rename("dist_coast_km"))
        scale = 111.32 * float(np.median(np.diff(lats)))
        out = {}
        for name, img in (("elevation", dem_img), ("slope", slope_img),
                          ("aspect", aspect_img), ("dist_coast_km", dist_img),
                          ("land_mask", land)):
            url = img.getDownloadURL({"scale": scale, "region": roi, "format": "NPY"})
            import io
            import urllib.request

            req = urllib.request.Request(url, headers={"User-Agent": "zero-wrf-typhoon-rain/week2"})
            with urllib.request.urlopen(req, timeout=300) as resp:
                arr = np.load(io.BytesIO(resp.read()), allow_pickle=False)
            fields = arr.dtype.names
            key = fields[-1] if fields else None
            out[name] = np.array(arr[key], dtype=float).reshape(len(lats), len(lons))
        return out
    except TerrainBlocker:
        raise
    except Exception as exc:
        raise TerrainBlocker(f"Earth Engine fetch failed: {type(exc).__name__}: {exc}") from exc


# ------------------------------------------------------------------ output

def build_channels(elev: np.ndarray, lats: np.ndarray, lons: np.ndarray,
                   step_deg: float) -> dict:
    land = land_mask(elev)
    slope, aspect = derive_slope_aspect(elev, lats, lons, step_deg)
    return {
        "elevation": elev.astype("float32"),
        "land_mask": land.astype("uint8"),
        "slope": slope.astype("float32"),
        "aspect": aspect.astype("float32"),
        "roughness_std": derive_roughness(elev).astype("float32"),
        "dist_coast_km": derive_dist_to_coast(land).astype("float32"),
    }


def write_outputs(channels: dict, lats: np.ndarray, lons: np.ndarray,
                  out_nc: Path, meta_path: Path, meta: dict) -> None:
    out_nc.parent.mkdir(parents=True, exist_ok=True)
    import xarray as xr

    data_vars = {}
    for name, arr in channels.items():
        data_vars[name] = (["lat", "lon"], arr)
    ds = xr.Dataset(data_vars, coords={"lat": lats, "lon": lons}, attrs={
        k: (v if isinstance(v, (int, float, str)) else json.dumps(v))
        for k, v in meta.items() if k != "channels"
    })
    encoding = {name: {"zlib": True, "complevel": 4} for name in data_vars}
    ds.to_netcdf(out_nc, encoding=encoding)
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m src.terrain.build_dem_grid",
        description="Build the 0.1-deg static terrain grid (Copernicus DEM GLO-30).")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    ap.add_argument("--mode", default=None, choices=["auto", "ee", "synthetic"],
                    help="override terrain.mode from config")
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    terrain_cfg = cfg.get("terrain") or {}
    mode = args.mode or terrain_cfg.get("mode", "auto")
    out_dir = Path(args.out_dir) if args.out_dir else ROOT / "data" / "static"
    step = float(terrain_cfg.get("aggregate_step_deg", 0.1))
    lats, lons = domain_grid(cfg, step)

    meta = {
        "generated_utc": utc_now_iso(),
        "ee_dataset": terrain_cfg.get("ee_dataset", "COPERNICUS/DEM/GLO30_2024_1"),
        "aggregate_step_deg": step,
        "domain": {k: cfg["domain"][k] for k in ("lat_min", "lat_max", "lon_min", "lon_max", "anchor_filter")},
        "grid_shape": [len(lats), len(lons)],
        "units": {"elevation": "m", "slope": "deg", "aspect": "deg (0=N, clockwise)",
                  "roughness_std": "m", "dist_coast_km": "km", "land_mask": "0/1"},
        "notes": [],
    }

    if mode in ("auto", "ee"):
        try:
            channels = fetch_ee_dem(lats, lons, meta["ee_dataset"])
            meta["mode"] = "earthengine"
        except TerrainBlocker as exc:
            meta["notes"].append(f"EE blocked: {exc}")
            if mode == "ee":
                print(f"ERROR: {exc}")
                return 1
            print(f"[terrain] Earth Engine unavailable -> synthetic fixture fallback "
                  f"({str(exc)[:120]}...)")
            channels = None
        except Exception as exc:  # noqa: BLE001
            meta["notes"].append(f"EE failed: {type(exc).__name__}: {exc}")
            if mode == "ee":
                print(f"ERROR: EE fetch failed: {exc}")
                return 1
            channels = None
            print(f"[terrain] Earth Engine failed -> synthetic fixture fallback")
    else:
        channels = None

    if channels is None:
        elev = synthetic_elevation(lats, lons)
        channels = build_channels(elev, lats, lons, step)
        meta["mode"] = "synthetic"
        meta["notes"].append(
            "SYNTHETIC FIXTURE: archipelago-like deterministic terrain, NOT real "
            "Copernicus DEM. For real data: pip install earthengine-api && "
            "earthengine authenticate && python -m src.terrain.build_dem_grid --mode ee")

    out_nc = out_dir / Path(terrain_cfg.get("out_nc", "data/static/dem_0p1deg_ph.nc")).name
    meta_path = out_nc.with_name(out_nc.stem + "_metadata.json")
    meta["out_nc"] = str(out_nc)
    write_outputs(channels, lats, lons, out_nc, meta_path, meta)
    print(f"[terrain] wrote {out_nc} (mode={meta['mode']}, "
          f"grid={meta['grid_shape'][0]}x{meta['grid_shape'][1]}, "
          f"land={int(channels['land_mask'].sum())} cells)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
