"""Weeks 3-4 preflight & auth gate.

Gates bulk runs on: Earth Engine auth (real Copernicus DEM GLO-30), JAX
G-Portal / GSMaP v8 credentials, NOAA S3 reachability, zstd codec benchmark
(level 3 vs 5 ratio + decode throughput), and disk headroom on the
scratch/output volumes. Writes ``reports/week3_4_preflight.md``.

Usage::

    python -m src.extract.preflight_check --config config.yaml --benchmark-zstd
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from src.common.config import DEFAULT_CONFIG_PATH, ROOT, load_config, utc_now_iso
from src.extract.gefs_io import (
    REF_BUCKET, check_disk_floor, free_gb, http_get, member_list,
)

EE_DATASET = "COPERNICUS/DEM/GLO30_2024_1"


def check_earth_engine() -> dict:
    try:
        import ee  # noqa
    except Exception as exc:
        return {"status": "SYNTHETIC_FALLBACK", "detail": f"earthengine-api not importable: {exc!r}",
                "unblock": ["pip install earthengine-api",
                            "earthengine authenticate",
                            "python -m src.terrain.build_dem_grid --config config.yaml --mode ee"]}
    try:
        ee.Initialize()
        return {"status": "AUTHENTICATED", "detail": "ee.Initialize() ok",
                "unblock": []}
    except Exception as exc:
        return {"status": "SYNTHETIC_FALLBACK", "detail": f"ee.Initialize failed: {exc!r}",
                "unblock": ["earthengine authenticate",
                            "python -m src.terrain.build_dem_grid --config config.yaml --mode ee"]}


def check_gsmap(gsmap_dir: Path) -> dict:
    granules = sorted(gsmap_dir.glob("*.gz")) if gsmap_dir.exists() else []
    auth_env = any(os_environ_get(k) for k in ("GPORTAL_COOKIE", "TYPHOON_GSMAP_AUTH", "GSMAP_AUTH"))
    if granules:
        return {"status": "READY", "detail": f"{len(granules)} granule(s) staged under {gsmap_dir}",
                "unblock": []}
    return {"status": "SYNTHETIC_FALLBACK", "detail": f"no granules under {gsmap_dir}; auth env: {auth_env}",
            "unblock": ["register at https://www.gportal.jp/ (GSMaP v8, hourly GPV)",
                        "stage files as data/raw/gsmap/v8/gsmap_gpv.YYYYMMDD.HHMM.v8.dat.gz",
                        "python -m src.inventory.verify_gsmap --config config.yaml --manifest-or-dir data/raw/gsmap/v8/"]}


def os_environ_get(key: str):
    import os

    return os.environ.get(key)


def check_s3() -> dict:
    try:
        status, _ = http_get(f"{REF_BUCKET}/?list-type=2&max-keys=1", timeout=60)
        return {"status": "REACHABLE", "detail": f"listing status {status}", "unblock": []}
    except Exception as exc:
        return {"status": "BLOCKED", "detail": f"{type(exc).__name__}: {exc}", "unblock": []}


def member_sanity() -> dict:
    """One-storm/member-count sanity before scaling bulk runs: the member
    lists driving extraction must be exactly 5 reforecast / 31 ops members
    (unless a bounded batch deliberately caps with --max-members)."""
    ref = member_list("reforecast", 5)
    ops = member_list("ops", 31)
    ok = (ref == ["c00", "p01", "p02", "p03", "p04"]
          and len(ops) == 31 and ops[0] == "gec00" and ops[-1] == "gep30")
    return {"ok": ok, "reforecast": ref, "ops_n": len(ops),
            "note": ("bulk runs must use 5-member reforecasts and 31-member ops; "
                     "bounded batches may cap via --max-members (documented)")}


def benchmark_zstd(shape=(20, 181, 151), levels=(3, 5), seed: int = 7) -> dict:
    """Compress a sample float16 cube at different zstd levels; report ratio
    and decode throughput."""
    import tempfile
    from pathlib import Path

    import zarr
    from zarr.codecs import ZstdCodec
    from zarr.storage import LocalStore

    rng = np.random.default_rng(seed)
    yy, xx = np.meshgrid(np.linspace(4, 22, shape[1]), np.linspace(115, 130, shape[2]),
                         indexing="ij")
    base = 20.0 * np.exp(-(((yy - 13) / 2.0) ** 2 + ((xx - 122) / 2.5) ** 2))
    field = (base[None, :, :] + 0.05 * rng.normal(size=shape)).astype(np.float16)
    out = {}
    raw = field.nbytes
    for level in levels:
        with tempfile.TemporaryDirectory() as td:
            arr = zarr.create_array(
                store=LocalStore(td), shape=field.shape, dtype=field.dtype,
                chunks=(1, shape[1], shape[2]),
                compressors=[ZstdCodec(level=level)])
            t0 = time.time()
            arr[:] = field
            enc_s = time.time() - t0
            t0 = time.time()
            back = np.asarray(arr[:])
            dec_s = time.time() - t0
            assert np.array_equal(back, field)
            compressed = sum(f.stat().st_size for f in Path(td).rglob("*") if f.is_file())
        out[f"level_{level}"] = {
            "uncompressed_mb": round(raw / 1e6, 2),
            "compressed_mb": round(compressed / 1e6, 3),
            "ratio": round(raw / max(compressed, 1), 2),
            "encode_s": round(enc_s, 3),
            "decode_s": round(dec_s, 4),
            "decode_mb_s": round(raw / 1e6 / max(dec_s, 1e-6), 1),
        }
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m src.extract.preflight_check",
        description="Auth/codec/disk gate for the Weeks 3-4 bulk runs.")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    ap.add_argument("--scratch-dir", default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--min-free-gb", type=float, default=20.0)
    ap.add_argument("--benchmark-zstd", action="store_true")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    out_dir = Path(args.out_dir) if args.out_dir else ROOT / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    scratch = Path(args.scratch_dir) if args.scratch_dir else ROOT / str((cfg.get("extract") or {}).get("out_root", "data/cubes")) / "_scratch"
    scratch.mkdir(parents=True, exist_ok=True)

    results = {
        "generated_utc": utc_now_iso(),
        "earth_engine": check_earth_engine(),
        "gsmap": check_gsmap(ROOT / "data/raw/gsmap/v8"),
        "noaa_s3": check_s3(),
        "disk": {},
        "member_sanity": member_sanity(),
    }
    try:
        results["disk"] = {
            "scratch": str(scratch),
            "free_gb": round(free_gb(scratch), 1),
            "min_free_gb": args.min_free_gb,
            "floor_ok": bool(check_disk_floor(scratch, args.min_free_gb) >= args.min_free_gb),
        }
    except RuntimeError as exc:
        results["disk"] = {"error": str(exc)}
    if args.benchmark_zstd:
        results["zstd_benchmark"] = benchmark_zstd()

    dem_meta = ROOT / "data/static/dem_0p1deg_ph_metadata.json"
    if results["earth_engine"]["status"] != "AUTHENTICATED":
        results["earth_engine"]["note"] = (
            f"DEM remains SYNTHETIC (mode from {dem_meta.name}) until EE auth; "
            "bulk cubes must not be treated as real-terrain products.")
    if results["gsmap"]["status"] != "READY":
        results["gsmap"]["note"] = "GSMaP windows in cubes are the deterministic synthetic fixture."

    (out_dir / "week3_4_preflight.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    L = ["# Weeks 3-4 Preflight & Auth Gate", "",
         f"Generated: {results['generated_utc']}", ""]
    for name, title in (("earth_engine", "Earth Engine (Copernicus DEM GLO-30)"),
                        ("gsmap", "GSMaP v8 (JAX G-Portal)"),
                        ("noaa_s3", "NOAA S3 reachability")):
        r = results[name]
        L.append(f"## {title}")
        L.append("")
        L.append(f"- Status: **{r['status']}** | {r['detail']}")
        if r.get("note"):
            L.append(f"- Note: {r['note']}")
        if r.get("unblock"):
            L.append("- Unblock commands:")
            for cmd in r["unblock"]:
                L.append(f"    {cmd}")
        L.append("")
    L.append("## Disk headroom")
    L.append("")
    L.append(f"- {json.dumps(results['disk'])}")
    L.append("")
    if "zstd_benchmark" in results:
        L.append("## zstd benchmark (sample 20x181x151 float16 cube)")
        L.append("")
        L.append("| level | compressed | ratio | decode |")
        L.append("|---|---|---|---|")
        for k, v in results["zstd_benchmark"].items():
            L.append(f"| {k.replace('level_', '')} | {v['compressed_mb']} MB | {v['ratio']}x "
                     f"| {v['decode_mb_s']} MB/s |")
        L.append("")
    (out_dir / "week3_4_preflight.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"[preflight] EE={results['earth_engine']['status']} "
          f"GSMaP={results['gsmap']['status']} S3={results['noaa_s3']['status']} "
          f"disk={results['disk'].get('free_gb', '?')} GB free "
          f"-> {out_dir / 'week3_4_preflight.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
