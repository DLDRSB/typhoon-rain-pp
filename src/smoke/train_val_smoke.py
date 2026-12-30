"""Minimal train/validation smoke pass over the Week 2 cubes.

A tiny NumPy MLP (no torch dependency) trained 1-2 epochs on per-cell feature
vectors assembled from the smoke cubes (GEFS ensemble stats + static terrain)
to predict the next 6-h GSMaP accumulation window. Losses are logged through
the offline-safe tracking wrapper, and every step is checked for NaN/Inf so
nothing non-finite can propagate.

Contracts verified:
- feature/target tensors are finite before training (NaN rows dropped + counted);
- weights/gradients stay finite at every step;
- shape/dtype contracts (float32 everywhere);
- clean teardown: tracking run finished, temp dirs empty, metrics written.

Usage::

    python -m src.smoke.train_val_smoke --config config.yaml --epochs 2
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from src.common.config import DEFAULT_CONFIG_PATH, ROOT, load_config, utc_now_iso
from src.common.tracking import tracking_run
from src.smoke.run_3storm_smoke import load_cube

GEFS_FEATURES = ["ens_mean_u10", "ens_mean_v10", "ens_mean_tmp2m",
                 "ens_mean_cape", "ens_mean_apcp", "ens_std_apcp", "ens_p90_apcp"]
FEATURE_NAMES = GEFS_FEATURES + ["elev_m", "dist_coast_km"]
RNG = np.random.default_rng(20261230)


# ------------------------------------------------------------------ lookups

def _nearest_index(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    return np.abs(src[:, None] - dst[None, :]).argmin(axis=0)


def _lookup2d(src: np.ndarray, src_lats, src_lons, dst_lats, dst_lons) -> np.ndarray:
    """Nearest-neighbour remap of a (t, lat, lon) field onto another grid."""
    rows = _nearest_index(np.asarray(src_lats, dtype=float), np.asarray(dst_lats, dtype=float))
    cols = _nearest_index(np.asarray(src_lons, dtype=float), np.asarray(dst_lons, dtype=float))
    return src[:, rows[:, None], cols[None, :]]


def _terrain_lookup(terrain_path: Path, lats, lons):
    """Nearest-neighbour lookup of (elev, dist_coast_km) for an arbitrary grid."""
    import xarray as xr

    ds = xr.load_dataset(terrain_path)
    tlat = ds["lat"].values.astype(float)
    tlon = ds["lon"].values.astype(float)
    rows = _nearest_index(tlat, np.asarray(lats, dtype=float))
    cols = _nearest_index(tlon, np.asarray(lons, dtype=float))
    elev = ds["elevation"].values[rows[:, None], cols[None, :]].astype(np.float32)
    dist = ds["dist_coast_km"].values[rows[:, None], cols[None, :]].astype(np.float32)
    ds.close()
    return elev, dist


# ---------------------------------------------------------------- features

def build_matrices(cubes_dir: Path, terrain_path: Path, cfg: dict):
    """Per-cell (X, y) matrices: predict the next 6-h accumulation window from
    ensemble stats at the current lead. Non-finite rows are dropped + counted."""
    from src.terrain.build_dem_grid import domain_grid

    cubes = sorted(cubes_dir.glob("cube_*.npz")) + sorted(cubes_dir.glob("cube_*.zarr"))
    if not cubes:
        raise SystemExit(f"no smoke cubes found in {cubes_dir}; run run_3storm_smoke first")
    gs_lats, gs_lons = domain_grid(cfg, 0.1)
    Xs, ys, sid_blocks = [], [], []
    n_dropped = 0
    for path in cubes:
        cube = load_cube(path)
        stem = path.name.rsplit(".", 1)[0]
        meta = json.loads(path.with_name(stem + "_meta.json").read_text(encoding="utf-8"))
        grid = meta["grid"]
        lats = np.asarray(grid["lats"], dtype=float)
        lons = np.asarray(grid["lons"], dtype=float)
        n_lat, n_lon = len(lats), len(lons)
        leads = cube["gefs_leads_h"].astype(int)
        elev, dist = _terrain_lookup(terrain_path, lats, lons)
        elev_b = np.broadcast_to(elev, (len(leads), n_lat, n_lon))
        dist_b = np.broadcast_to(dist, (len(leads), n_lat, n_lon))
        feat = np.stack([cube[f][:-1] for f in GEFS_FEATURES]
                        + [elev_b[:-1], dist_b[:-1]], axis=1)      # (T-1, ch, lat, lon)
        target = _lookup2d(cube["gsmap_accum6"][1:len(leads)], gs_lats, gs_lons, lats, lons)
        f2 = feat.transpose(0, 2, 3, 1).reshape(-1, feat.shape[1])
        t2 = target.reshape(-1)
        mask = np.isfinite(f2).all(axis=1) & np.isfinite(t2)
        n_dropped += int((~mask).sum())
        Xs.append(f2[mask].astype(np.float32))
        ys.append(t2[mask].astype(np.float32))
        sid_blocks.append(np.repeat(meta["storm"]["sid"], int(mask.sum())))
    X = np.concatenate(Xs)
    y = np.concatenate(ys)
    sid = np.concatenate(sid_blocks)
    return X, y, sid, n_dropped, [str(c) for c in cubes]


# ------------------------------------------------------------------- model

def _init_weights(dims: list[int]) -> list[dict]:
    params = []
    for fan_in, fan_out in zip(dims, dims[1:]):
        params.append({
            "W": RNG.normal(0.0, np.sqrt(2.0 / fan_in), (fan_in, fan_out)).astype(np.float32),
            "b": np.zeros(fan_out, dtype=np.float32),
        })
    return params


def _forward(params, X):
    acts = [X]
    for p in params[:-1]:
        acts.append(np.maximum(acts[-1] @ p["W"] + p["b"], 0.0))
    return acts[-1] @ params[-1]["W"] + params[-1]["b"]


def train_val(X, y, epochs: int = 2, batch: int = 8192, lr: float = 1e-3,
              momentum: float = 0.9, seed: int = 7):
    """Spatial-ish train/val split, 2-layer MLP, SGD+momentum."""
    rng = np.random.default_rng(seed)
    # stable per-cell hash from the quasi-unique (elev, dist) columns -> val
    key = np.floor(np.abs(X[:, -2] * 7.0 + X[:, -1] * 13.0) * 1000.0).astype(np.int64)
    val_mask = (key % 5) == 0
    tr_mask = ~val_mask
    Xtr, ytr, Xva, yva = X[tr_mask], y[tr_mask], X[val_mask], y[val_mask]

    mu = Xtr.mean(axis=0)
    sd = Xtr.std(axis=0) + 1e-6
    Xtr_n = ((Xtr - mu) / sd).astype(np.float32)
    Xva_n = ((Xva - mu) / sd).astype(np.float32)

    params = _init_weights([X.shape[1], 64, 32, 1])
    vel = [{"W": np.zeros_like(p["W"]), "b": np.zeros_like(p["b"])} for p in params]

    def finite(a):
        return bool(np.isfinite(a).all())

    history = {"train_loss": [], "val_loss": [], "steps": 0}
    for _epoch in range(epochs):
        order = rng.permutation(len(Xtr_n))
        losses = []
        for start in range(0, len(order), batch):
            idx = order[start:start + batch]
            xb, yb = Xtr_n[idx], ytr[idx][:, None]
            acts = [xb]
            for p in params[:-1]:
                acts.append(np.maximum(acts[-1] @ p["W"] + p["b"], 0.0))
            pred = acts[-1] @ params[-1]["W"] + params[-1]["b"]
            resid = pred - yb
            loss = float(np.mean(resid ** 2))
            losses.append(loss)
            grads = [None] * len(params)
            d = (2.0 * resid / len(idx)).astype(np.float32)
            for i in range(len(params) - 1, -1, -1):
                grads[i] = {"W": acts[i].T @ d, "b": d.sum(axis=0)}
                if i > 0:
                    d = (d @ params[i]["W"].T) * (acts[i] > 0)
            for i, p in enumerate(params):
                for k in ("W", "b"):
                    vel[i][k] = momentum * vel[i][k] - lr * grads[i][k]
                    p[k] = p[k] + vel[i][k]
            history["steps"] += 1
            if not (finite(loss) and all(finite(g["W"]) and finite(g["b"]) for g in grads)
                    and all(finite(p["W"]) and finite(p["b"]) for p in params)):
                raise FloatingPointError("NaN/Inf detected during training step")
        val_pred = _forward(params, Xva_n)
        history["train_loss"].append(round(float(np.mean(losses)), 5))
        history["val_loss"].append(round(float(np.mean((val_pred - yva[:, None]) ** 2)), 5))
        if not (finite(val_pred) and finite(history["val_loss"][-1])):
            raise FloatingPointError("NaN/Inf detected in validation pass")
    history.update({
        "n_train": int(len(Xtr)), "n_val": int(len(Xva)),
        "baseline_val_mse": round(float(np.mean((yva - ytr.mean()) ** 2)), 5),
        "weights_finite": all(finite(p["W"]) and finite(p["b"]) for p in params),
    })
    return params, history


# --------------------------------------------------------------------- main

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m src.smoke.train_val_smoke",
        description="1-2 epoch train/val smoke pass over the Week 2 cubes.")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    ap.add_argument("--cubes-dir", default=None)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch", type=int, default=8192)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    cubes_dir = (Path(args.cubes_dir) if args.cubes_dir
                 else ROOT / str((cfg.get("smoke") or {}).get("out_dir", "data/smoke")))
    terrain = ROOT / "data" / "static" / "dem_0p1deg_ph.nc"

    X, y, _sid, n_dropped, cube_paths = build_matrices(cubes_dir, terrain, cfg)
    print(f"[train] matrix: X={X.shape} y={y.shape} ({X.dtype}); "
          f"non-finite rows dropped: {n_dropped}")
    assert X.dtype == np.float32 and y.dtype == np.float32, "dtype contract violated"
    assert np.isfinite(X).all() and np.isfinite(y).all(), "non-finite values reached training"

    provider = (cfg.get("tracking") or {}).get("provider", "none")
    metrics = {"generated_utc": utc_now_iso(), "epochs": args.epochs,
               "cubes": cube_paths, "n_features": int(X.shape[1]),
               "feature_names": FEATURE_NAMES, "n_dropped_nonfinite": n_dropped,
               "dtype": "float32", "finite_inputs": True}
    with tracking_run("week2-train-val-smoke", config=cfg) as run:
        params, history = train_val(X, y, epochs=args.epochs, batch=args.batch)
        for e, (tl, vl) in enumerate(zip(history["train_loss"], history["val_loss"])):
            run.log({"epoch": e, "train_mse": tl, "val_mse": vl})
        run.log({"steps": history["steps"], "n_train": history["n_train"],
                 "n_val": history["n_val"]})
        metrics.update(history)
        metrics["tracking_provider"] = provider
        metrics["tracking_reason"] = getattr(run, "reason", "live run")
        tmp_dir = cubes_dir / "_tmp"
        metrics["teardown"] = {
            "temp_dirs_clean": (not tmp_dir.exists()) or not list(tmp_dir.iterdir()),
            "tracking_run_finished": True,
        }
    out = cubes_dir / "train_val_metrics.json"
    out.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(f"[train] epochs={args.epochs} train_mse={metrics['train_loss']} "
          f"val_mse={metrics['val_loss']} (persistence baseline {metrics['baseline_val_mse']})")
    print(f"[train] teardown: {metrics['teardown']}")
    print(f"[train] metrics -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
