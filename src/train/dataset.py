"""Cube dataset & sampling layer (Week 5).

Loads published storm cubes (canonical 0.1-deg grid, 181x151, T=20 @ 6-h) from
``data/cubes/<split>/inventory.csv`` and yields per-(storm, lead) samples with:

- member-count-agnostic ensemble summaries (mean/std/p90/max of
  u10, v10, tmp2m, cape, apcp),
- normalized-CAPE provenance + static terrain channels,
- storm-relative channels (lead_time_hours, radial_distance_km,
  sin_theta/cos_theta, center_dist2land_km, landfall_flag, is_land/is_ocean),
- targets = gsmap_accum6 with **wet and dry windows both preserved**
  (``is_wet`` mask attached; never filtered at load time),
- provenance tags (``gsmap_mode`` synthetic vs real; DEM mode), and a
  provenance gate: ``require_real_targets`` rejects synthetic cubes unless
  ``allow_synthetic`` is explicitly set.

NaN storm-relative planes outside the IBTrACS track span are converted to an
explicit validity mask + zero-fill so no NaN reaches a model.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from src.common.config import ROOT

WET_THRESHOLD_MM = 20.0  # storm-core threshold: plane MAX 6-h accumulation >= 20 mm

SUMMARY_VARS = ("u10", "v10", "tmp2m", "cape", "apcp")
STATS = ("mean", "std", "p90", "max")
STATIC = ("static_elevation", "static_slope", "static_aspect", "static_roughness_std",
          "static_dist_coast_km", "static_land_mask")
STORM_REL = ("lead_time_hours", "radial_distance_km", "sin_theta", "cos_theta",
             "center_dist2land_km", "landfall_flag", "is_land", "is_ocean")
FEATURE_NAMES = [f"ens_{s}_{v}" for v in SUMMARY_VARS for s in STATS] \
    + list(STATIC) + list(STORM_REL) + ["validity_mask"]
APCP_MEAN_CHANNEL = FEATURE_NAMES.index("ens_mean_apcp")  # = 16; residual base


class ProvenanceError(RuntimeError):
    """Raised when synthetic cubes would silently feed final evaluation."""


def load_inventory(cubes_dir: Path, split: str) -> list[dict]:
    path = cubes_dir / split / "inventory.csv"
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _load_cube_meta(cube_path: Path) -> dict:
    meta_path = cube_path.with_name(cube_path.stem + "_meta.json")
    if meta_path.exists():
        return json.loads(meta_path.read_text(encoding="utf-8"))
    return {}  # untracked/absent -> provenance resolved from cube attrs below


def load_cube_arrays(cube_path: Path) -> dict[str, np.ndarray]:
    import zarr

    z = zarr.open_group(str(cube_path), mode="r")
    return {name: np.asarray(z[name]) for name in z.array_keys()}


def build_samples(cube_path: Path, meta: dict | None = None,
                  require_real_targets: bool = False,
                  allow_synthetic: bool = False, dem_mode: str = "synthetic") -> list[dict]:
    """Convert one cube into per-lead samples (wet + dry both preserved)."""
    meta = meta if meta is not None else _load_cube_meta(cube_path)
    arrays = load_cube_arrays(cube_path)
    gsmap_mode = meta.get("gsmap_mode", "synthetic")
    if require_real_targets and gsmap_mode != "real" and not allow_synthetic:
        raise ProvenanceError(
            f"{cube_path.name}: targets are {gsmap_mode!r} but --require-real-targets "
            "is set (pass --allow-synthetic only for pipeline-verification runs)")
    channel_names = ([f"ens_{s}_{v}" for v in SUMMARY_VARS for s in STATS]
                     + list(STATIC) + list(STORM_REL))
    target = arrays["gsmap_accum6"].astype(np.float32)
    is_wet = target > WET_THRESHOLD_MM
    leads = arrays["gefs_leads_h"].astype(int).tolist()
    samples = []
    for t, lead in enumerate(leads):
        feats = []
        for name in channel_names:
            arr = arrays.get(name)
            if arr is None:
                raise KeyError(f"{cube_path.name}: missing channel {name}")
            arr = arr.astype(np.float32)
            if arr.ndim == 3:  # lead-varying channel -> this lead's plane
                arr = arr[t]
            if arr.ndim != 2:  # static channels are (H, W)
                raise ValueError(f"{cube_path.name}: channel {name} has shape {arr.shape}")
            feats.append(arr)
        X = np.stack(feats, axis=0)  # (C, H, W) per-lead sample
        valid = np.isfinite(X).all(axis=0)  # outside-track / NaN -> invalid
        X = np.where(np.isfinite(X), X, 0.0).astype(np.float32)
        X = np.concatenate([X, (~valid)[None].astype(np.float32)], axis=0)
        samples.append({
            "cube": cube_path.name,
            "lead_h": int(lead),
            "X": X,
            "y": target[t],
            "is_wet": bool(target[t].max() >= WET_THRESHOLD_MM),  # storm core in window
            "wet_mask": is_wet[t],
            "validity_mask": (~valid).astype(np.float32),
            "provenance": {"gsmap_mode": gsmap_mode, "dem_mode": dem_mode,
                           "cape_normalization": meta.get("cape_normalization", {}),
                           "n_members": len(meta.get("members", [])),
                           "members": meta.get("members", [])},
        })
    return samples


def load_split_samples(cubes_dir: Path, split: str, require_real_targets: bool = False,
                       allow_synthetic: bool = False, max_storms: int | None = None,
                       dem_mode: str = "synthetic") -> list[dict]:
    rows = load_inventory(cubes_dir, split)
    if max_storms:
        rows = rows[:max_storms]
    samples: list[dict] = []
    for row in rows:
        cube_path = Path(row["cube"])
        if not cube_path.exists():
            cube_path = ROOT / row["cube"]
        samples.extend(build_samples(cube_path, require_real_targets=require_real_targets,
                                     allow_synthetic=allow_synthetic, dem_mode=dem_mode))
    return samples


def stack_eval(pred_fn, samples: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    preds = np.stack([pred_fn(s) for s in samples]).astype(np.float32)
    targets = np.stack([s["y"] for s in samples]).astype(np.float32)
    wets = np.stack([s["wet_mask"] for s in samples])
    return preds, targets, wets


class CubeTorchDataset:
    """Torch-map-style wrapper with in-RAM caching for small splits.

    Kaggle notes: cache_in_ram=True keeps decoded arrays in memory (fine for
    <50 cubes at ~13 MB each); clamp DataLoader num_workers to min(4, cores);
    pin_memory=True when the target device is CUDA.
    """

    def __init__(self, samples: list[dict], cache_in_ram: bool = True):
        self.samples = samples
        self._cache: dict[int, tuple] = {}
        self.cache_in_ram = cache_in_ram

    def __len__(self) -> int:
        return sum(s["X"].shape[0] for s in self.samples)

    def __getitem__(self, idx: int):
        if idx in self._cache:
            return self._cache[idx]
        acc = 0
        for s in self.samples:
            n = s["X"].shape[0]
            if idx < acc + n:
                item = (s["X"][idx - acc], s["y"][idx - acc],
                        s["wet_mask"][idx - acc], s["validity_mask"][idx - acc])
                if self.cache_in_ram:
                    self._cache[idx] = item
                return item
            acc += n
        raise IndexError(idx)


def count_wet_dry(samples: list[dict]) -> dict:
    wet = sum(1 for s in samples if s["is_wet"])
    return {"n": len(samples), "wet": wet, "dry": len(samples) - wet}
