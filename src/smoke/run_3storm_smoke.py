"""3-storm end-to-end smoke test (Week 2).

Selects 3 storms from the Week 1 splits, pulls GEFSv12 slices for Days 1-5 via
direct-S3 byte-range reads (idx -> HTTP Range -> eccodes decode -> crop), aligns
GSMaP v8 windows (synthetic fixture unless real granules are staged), assembles
per-storm float16 cubes with ensemble summaries, and logs every missing key /
apcp gap to ``data/smoke/missing_files.csv``.

Key properties:
- No Herbie dependency (its gefs_reforecast template is broken upstream);
  this module talks to the NOAA buckets directly over HTTPS.
- Global GRIB2 messages are staged only as per-message temp files and deleted
  immediately after decoding/cropping (nothing global persists).
- CAPE level naming is normalized explicitly: reforecasts expose
  ``CAPE:surface``, operational files expose ``CAPE:180-0 mb above ground``.
- Grid resolution is confirmed per storm from the decoded GRIB grid section
  (wgrib2-equivalent) and recorded in the manifest.

Usage::

    python -m src.smoke.run_3storm_smoke --config config.yaml            # real run
    python -m src.smoke.run_3storm_smoke --config config.yaml --dry-run  # plan only
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
import tempfile
import threading
import time
import uuid
import warnings
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from src.common.config import DEFAULT_CONFIG_PATH, ROOT, load_config, utc_now_iso
from src.extract.gefs_io import (  # shared cloud-I/O layer (single source of truth)
    CAPE_NORMALIZATION, MISSING_CSV_COLUMNS, MissingLog, OPS_BUCKET, OPS_CAPE_LEVELS,
    REF_BUCKET, REF_VAR_FILES, ByteRangeReader, GribDecoder, accum_rows,
    http_size, member_list, ops_file_key, parse_idx, ref_file_key,
    select_ops_message, select_reforecast_message, synthetic_gsmap,
)
from src.splits.build_ibtracs_splits import (
    SPLIT_ORDER, read_split_csv, split_filename,
)

# ------------------------------------------------------------------ storms

def load_split_rows(cfg: dict) -> dict[str, list[dict]]:
    sc = cfg["splits"]
    return {s: read_split_csv(ROOT / "data" / "splits" / split_filename(s, sc))
            for s in SPLIT_ORDER}


def storm_stats(rows: list[dict]) -> dict[str, dict]:
    """Per-SID peak stats from in-bbox points only (no anchor bias)."""
    out: dict[str, dict] = {}
    for r in rows:
        if not r["in_bbox"]:
            continue
        st = out.setdefault(r["sid"], {
            "sid": r["sid"], "name": r["storm_name"], "season": r["season"],
            "peak_kmh": -1.0, "peak_time": None, "peak_lat": None, "peak_lon": None,
        })
        w = r.get("wind_10min_kmh_capped")
        w = float(w) if w not in (None, "") else -1.0
        better = (st["peak_time"] is None or w > st["peak_kmh"]
                  or (w == st["peak_kmh"] and r["iso_time"] < st["peak_time"]))
        if better:
            st.update(peak_kmh=w, peak_time=r["iso_time"],
                      peak_lat=r["lat"], peak_lon=r["lon"])
    return out


def init_date_for(peak_time: str) -> str:
    """GEFS init: 24 h before peak intensity, floored to 00 UTC (YYYY-MM-DD)."""
    t = datetime.fromisoformat(peak_time) - timedelta(hours=24)
    return t.strftime("%Y-%m-%d")


def select_storms(split_rows: dict[str, list[dict]], cfg: dict, n: int = 3) -> list[dict]:
    """Deterministic 3-storm selection: strongest train (reforecast era),
    strongest *TY-only* test storm (intensity diversity; falls back to the
    strongest test storm), strongest ops storm. In-bbox points only."""
    picks = []
    train = storm_stats(split_rows["train"])
    test = storm_stats(split_rows["test"])
    ops = storm_stats(split_rows["ops"])
    th = cfg["ibtracs"]["pagasa_thresholds_kmh"]

    def peak_cat(s: dict) -> str:
        from src.splits.build_ibtracs_splits import pagasa_category

        return pagasa_category(s["peak_kmh"], th)

    if train:
        picks.append({**max(train.values(), key=lambda s: (s["peak_kmh"], s["sid"])),
                      "era": "reforecast", "split": "train"})
    if test:
        ty = [s for s in test.values() if peak_cat(s) == "TY"]
        pool = ty or list(test.values())
        picks.append({**max(pool, key=lambda s: (s["peak_kmh"], s["sid"])),
                      "era": "reforecast", "split": "test"})
    if ops:
        picks.append({**max(ops.values(), key=lambda s: (s["peak_kmh"], s["sid"])),
                      "era": "ops", "split": "ops"})
    for p in picks:
        p["peak_cat"] = peak_cat(p)
    return picks[:n]


def annotate_categories(storms: list[dict], cfg: dict) -> None:
    from src.splits.build_ibtracs_splits import pagasa_category

    th = cfg["ibtracs"]["pagasa_thresholds_kmh"]
    for s in storms:
        s["peak_cat"] = pagasa_category(s["peak_kmh"], th)


# ------------------------------------------------------------ cube assembly

def assemble_storm(storm: dict, cfg: dict, smoke_cfg: dict, missing: MissingLog,
                   reader: ByteRangeReader, decoder: GribDecoder, gsmap_data: dict):
    era = storm["era"]
    members = member_list(era, int(smoke_cfg.get("n_members", 2)))
    step = int(smoke_cfg.get("lead_step_hours", 12))
    lead_max = int(smoke_cfg.get("lead_days_max", 5)) * 24
    leads = list(range(step, lead_max + 1, step))
    dom = cfg["domain"]
    date_tag = storm["init"].replace("-", "") + "00"

    var_list = list(smoke_cfg.get("variables") or ["u10", "v10", "tmp2m", "cape", "apcp"])
    cape_levels_used: set[str] = set()
    grid_meta: dict[str, dict] = {}
    n_expected = len(members) * len(leads) * len(var_list)

    # ---- phase 1 (serial): resolve every (member, var, lead) to a byte range
    plans: list[dict] = []
    for mi, member in enumerate(members):
        for var in var_list:
            for li, lead in enumerate(leads):
                url = f"{member}/{var}/lead{lead}"
                msg = gap = None
                try:
                    if era == "reforecast":
                        var_file, gvar, glevel = REF_VAR_FILES[var]
                        url = f"{REF_BUCKET}/{ref_file_key(var_file, date_tag, member)}"
                        msgs = reader.idx_of(url + ".idx")
                        msg, gap = select_reforecast_message(
                            msgs, gvar, None if var == "apcp" else glevel, lead)
                    else:
                        url = f"{OPS_BUCKET}/{ops_file_key(member, date_tag, lead)}"
                        msgs = reader.idx_of(url + ".idx")
                        gvar = REF_VAR_FILES[var][1]
                        msg, gap = select_ops_message(msgs, gvar, OPS_CAPE_LEVELS, lead)
                except Exception as exc:  # noqa: BLE001
                    missing.add(storm["sid"], storm["name"], f"gefs_{era}", url,
                                f"{type(exc).__name__}: {str(exc)[:160]}")
                    continue
                if gap:
                    missing.add(storm["sid"], storm["name"], f"gefs_{era}",
                                f"{url} [{gvar} lead {lead}]", gap)
                if msg is None:
                    continue
                nxt = [m["offset"] for m in msgs if m["offset"] > msg["offset"]]
                length = (min(nxt) if nxt else http_size(url)) - msg["offset"]
                plans.append({"mi": mi, "member": member, "var": var, "li": li,
                              "url": url, "offset": msg["offset"], "length": length,
                              "level": msg.get("level")})

    # ---- phase 2: first message serially (bootstraps grid + array allocation)
    arrays: dict[str, np.ndarray] = {}
    grids: dict[str, tuple] = {}

    def _allocate(sub, slats, slons):
        for var in var_list:
            if var not in arrays:
                arrays[var] = np.full((len(members), len(leads), sub.shape[0], sub.shape[1]),
                                      np.nan, dtype=np.float32)
                grids[var] = (slats, slons)

    def _handle(plan, sub, slats, slons, gmeta):
        var = plan["var"]
        if var not in arrays:
            _allocate(sub, slats, slons)
        if (not np.allclose(grids[var][0], slats)
                or not np.allclose(grids[var][1], slons)):
            raise RuntimeError(f"grid mismatch for {var} ({plan['member']} vs earlier)")
        arrays[var][plan["mi"], plan["li"]] = sub
        grid_meta[f"{era}:{plan['member']}"] = gmeta
        if plan["var"] == "cape":
            cape_levels_used.add(plan["level"])

    def _read_safe(plan):
        try:
            sub, slats, slons, gmeta = reader.read_and_decode(
                plan["url"], plan["offset"], plan["length"], decoder, storm, f"gefs_{era}")
            return (plan, sub, slats, slons, gmeta), None
        except Exception as exc:  # noqa: BLE001
            return None, (plan, f"{type(exc).__name__}: {str(exc)[:140]}")

    if plans:
        res, err = _read_safe(plans[0])
        if err:
            missing.add(storm["sid"], storm["name"], f"gefs_{era}",
                        f"{err[0]['url']}@{err[0]['offset']}+{err[0]['length']}",
                        f"read/decode failed: {err[1]}")
        else:
            _handle(*res)
            # ---- phase 3: remaining messages in parallel (I/O bound)
            rest = plans[1:]
            if rest:
                with ThreadPoolExecutor(max_workers=min(6, len(rest))) as pool:
                    futures = {pool.submit(_read_safe, p): p for p in rest}
                    done = 0
                    for fut in as_completed(futures):
                        res, err = fut.result()
                        done += 1
                        if done % 20 == 0:
                            print(f"[smoke]   {storm['sid']}: {done + 1}/{len(plans)} messages",
                                  flush=True)
                        if err:
                            missing.add(storm["sid"], storm["name"], f"gefs_{era}",
                                        f"{err[0]['url']}@{err[0]['offset']}+{err[0]['length']}",
                                        f"read/decode failed: {err[1]}")
                        else:
                            try:
                                _handle(*res)
                            except Exception as exc:  # noqa: BLE001
                                missing.add(storm["sid"], storm["name"], f"gefs_{era}",
                                            f"{res[0]['url']}", f"handle failed: {exc}")

    # GSMaP windows aligned to the GEFS leads (strict 6-h windows, else 3-h)
    gsmap = gsmap_data
    accum6 = [gsmap["accum6"][gsmap["accum6_by_lead"][l]]
              for l in leads if l in gsmap["accum6_by_lead"]]
    cube = {
        **{f"gefs_{k}": v for k, v in arrays.items()},
        "gefs_members": np.array(members, dtype="U8"),
        "gefs_leads_h": np.array(leads, dtype=np.int16),
    }
    _idx3, rows3 = accum_rows(gsmap, 3, leads)
    for name, arr in (("gsmap_accum3", np.stack(rows3) if rows3 else
                       np.full((0, 1, 1), np.nan, np.float32)),
                      ("gsmap_accum6", np.stack(accum6) if accum6 else
                       np.full((0, 1, 1), np.nan, np.float32))):
        cube[name] = arr

    ens = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN planes are expected + counted
        for var, arr in arrays.items():
            with np.errstate(invalid="ignore"):
                ens[f"ens_mean_{var}"] = np.nanmean(arr, axis=0)
                ens[f"ens_std_{var}"] = np.nanstd(arr, axis=0)
                ens[f"ens_p90_{var}"] = np.nanpercentile(arr, 90, axis=0)
                ens[f"ens_max_{var}"] = np.nanmax(arr, axis=0)
    cube.update(ens)
    first_grid = next(iter(grids.values())) if grids else None
    meta = {
        "storm": {k: storm[k] for k in ("sid", "name", "season", "split", "era",
                                        "peak_kmh", "peak_time", "peak_cat")},
        "init": storm["init"],
        "members": members,
        "leads_h": leads,
        "cape_normalization": {lvl: CAPE_NORMALIZATION.get(lvl, lvl) for lvl in cape_levels_used},
        "grid_confirmations": {k: v for k, v in grid_meta.items()},
        "grid": ({"lats": [round(float(x), 4) for x in first_grid[0]],
                  "lons": [round(float(x), 4) for x in first_grid[1]],
                  "resolution_deg": next(iter(grid_meta.values()))["resolution_deg"]}
                 if first_grid and grid_meta else None),
        "n_expected_messages": n_expected,
        "gsmap_mode": gsmap.get("mode", "unknown"),
        "gsmap_note": gsmap.get("note", ""),
        "generated_utc": utc_now_iso(),
    }
    return cube, meta


# --------------------------------------------------------------- save/load

def save_cube(stem: Path, arrays: dict, format_: str = "auto") -> tuple[Path, str]:
    stem.parent.mkdir(parents=True, exist_ok=True)
    # float fields -> float16 (compressed cubes); metadata fields keep dtype
    small = {k: (v.astype(np.float16) if v.dtype.kind == "f" else v)
             for k, v in arrays.items()}
    if format_ in ("auto", "zarr"):
        try:
            import zarr

            path = stem.with_suffix(".zarr")
            z = zarr.open_group(str(path), mode="w")
            for name, arr in small.items():
                try:
                    z.create_array(name, data=arr, chunks=_chunks(arr), overwrite=True)
                except TypeError:  # older/newer zarr API variants
                    a = z.create_array(name, shape=arr.shape, dtype=arr.dtype,
                                       chunks=_chunks(arr), overwrite=True)
                    a[:] = arr
            return path, "zarr"
        except Exception as exc:  # noqa: BLE001
            if format_ == "zarr":
                raise
            print(f"[smoke] zarr write failed ({type(exc).__name__}) -> npz fallback")
    path = stem.with_suffix(".npz")
    np.savez_compressed(path, **small)
    return path, "npz"


def _chunks(arr: np.ndarray) -> tuple[int, ...]:
    return tuple(min(s, 8) if i < 2 else s for i, s in enumerate(arr.shape))


def load_cube(path: Path) -> dict:
    if path.suffix == ".zarr":
        import zarr

        z = zarr.open_group(str(path), mode="r")
        return {name: np.asarray(z[name]) for name in z.array_keys()}
    with np.load(path) as data:
        return {k: data[k] for k in data.files}


# -------------------------------------------------------------------- main

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m src.smoke.run_3storm_smoke",
        description="3-storm end-to-end smoke test (byte-range GEFSv12 + GSMaP + terrain).")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    ap.add_argument("--storms", default=None, help="comma-separated SIDs (default: policy pick)")
    ap.add_argument("--lead-step", type=int, default=None)
    ap.add_argument("--n-members", type=int, default=None)
    ap.add_argument("--gsmap-mode", default=None, choices=["synthetic", "real"])
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    smoke_cfg = dict(cfg.get("smoke") or {})
    if args.lead_step:
        smoke_cfg["lead_step_hours"] = args.lead_step
    if args.n_members:
        smoke_cfg["n_members"] = args.n_members
    if args.gsmap_mode:
        smoke_cfg["gsmap_mode"] = args.gsmap_mode
    out_dir = Path(args.out_dir) if args.out_dir else ROOT / str(smoke_cfg.get("out_dir", "data/smoke"))
    out_dir.mkdir(parents=True, exist_ok=True)
    missing = MissingLog(out_dir / "missing_files.csv")

    split_rows = load_split_rows(cfg)
    if args.storms:
        lookup = {}
        for s in SPLIT_ORDER:
            for st in storm_stats(split_rows[s]).values():
                lookup[st["sid"]] = {**st, "era": "ops" if s == "ops" else "reforecast",
                                     "split": s}
        storms = [lookup[sid.strip()] for sid in args.storms.split(",") if sid.strip()]
    else:
        storms = select_storms(split_rows, cfg, n=3)
    annotate_categories(storms, cfg)
    for s in storms:
        s["init"] = init_date_for(s["peak_time"])
    print("[smoke] selected storms:")
    for s in storms:
        print(f"  {s['sid']} {s['name']:12} {s['season']} [{s['split']}/{s['era']}] "
              f"peak {s['peak_kmh']:.0f} km/h ({s['peak_cat']}) at {s['peak_time']} -> init {s['init']}")
    if args.dry_run:
        n_members = int(smoke_cfg.get("n_members", 2))
        leads_n = int(smoke_cfg.get("lead_days_max", 5)) * 24 // int(smoke_cfg.get("lead_step_hours", 12))
        print(f"[smoke] DRY-RUN: plan = {len(storms)} storms x {n_members} members x "
              f"{leads_n} leads x ~5 vars ~= {len(storms) * n_members * leads_n * 5} byte-range reads; "
              "no downloads performed")
        return 0

    gsmap_mode = smoke_cfg.get("gsmap_mode", "synthetic")
    if gsmap_mode == "real":
        gsmap_dir = ROOT / "data" / "raw" / "gsmap" / "v8"
        if not gsmap_dir.exists() or not list(gsmap_dir.glob("*.gz")):
            missing.add("ALL", "-", "gsmap_v8", str(gsmap_dir),
                        "real mode requested but no granules staged; see week2 report for "
                        "JAX G-Portal download commands")
            print(f"[smoke] WARNING: no GSMaP granules under {gsmap_dir} -> synthetic fallback")
            gsmap_mode = "synthetic"

    terrain = ROOT / "data" / "static" / "dem_0p1deg_ph.nc"
    if not terrain.exists():
        print("[smoke] terrain grid missing -> building synthetic DEM first")
        import subprocess

        subprocess.run([sys.executable, "-m", "src.terrain.build_dem_grid",
                        "--config", args.config], check=True)

    reader = ByteRangeReader(out_dir / "_tmp", missing)
    decoder = GribDecoder(cfg["domain"])
    manifest = {"generated_utc": utc_now_iso(), "storms": [], "bytes_read": 0,
                "range_reads": 0, "missing_count": 0}
    t0 = time.time()
    try:
        for storm in storms:
            gsmap = synthetic_gsmap(storm, *_gsmap_grid(cfg), lead_max_h=132)
            print(f"[smoke] assembling {storm['sid']} {storm['name']} (init {storm['init']}, "
                  f"era={storm['era']}, members={member_list(storm['era'], int(smoke_cfg.get('n_members', 2)))})")
            cube, meta = assemble_storm(storm, cfg, smoke_cfg, missing, reader, decoder, gsmap)
            path, fmt = save_cube(out_dir / f"cube_{storm['sid']}", cube)
            meta["cube_path"] = str(path)
            meta["cube_format"] = fmt
            meta["cube_dtypes"] = "float16"
            (out_dir / f"cube_{storm['sid']}_meta.json").write_text(
                json.dumps(meta, indent=2) + "\n", encoding="utf-8")
            nans = {k: int(np.isnan(v).sum()) for k, v in cube.items() if v.dtype.kind == "f"}
            print(f"[smoke]   cube -> {path.name} ({fmt}); NaN cells: "
                  f"{ {k: n for k, n in nans.items() if n} or 'none'}")
            manifest["storms"].append({"sid": storm["sid"], "name": storm["name"],
                                       "season": storm["season"], "cube": str(path),
                                       "format": fmt, "meta": str(out_dir / f"cube_{storm['sid']}_meta.json")})
    finally:
        reader.close()
    manifest["bytes_read"] = reader.bytes_read
    manifest["range_reads"] = reader.n_reads
    manifest["missing_count"] = missing.n
    manifest["terrain"] = str(terrain)
    manifest["runtime_s"] = round(time.time() - t0, 1)
    (out_dir / "smoke_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[smoke] done: {len(storms)} storms, {reader.n_reads} range reads "
          f"({reader.bytes_read / 1e6:.1f} MB), {missing.n} missing entries, "
          f"{manifest['runtime_s']}s")
    return 0


def _gsmap_grid(cfg: dict, step_deg: float = 0.1):
    from src.terrain.build_dem_grid import domain_grid

    return domain_grid(cfg, step_deg)


if __name__ == "__main__":
    sys.exit(main())
