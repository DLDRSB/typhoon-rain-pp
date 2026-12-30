"""Bulk GEFSv12 extractor (Weeks 3-4).

Extracts Days 1-5 GEFSv12 slices for ALL storms in the year-blocked splits via
direct-S3 byte-range reads (no Herbie), resumable per storm:

- reforecast era (2000-2019): members c00 + p01..p04 (5),
- operational era (2021-2026, 00 UTC): members gec00 + gep01..gep30 (31);
  strictly nothing initialized before the GEFSv11 cutoff 2020-09-23.

Each storm lands in ``data/cubes/_work/{sid}/`` as ``raw.npz`` (float32 member
arrays on the storm's native grid) + ``state.json`` (completed (member, var,
lead) triples, grid metadata, CAPE levels, status). The Week 3-4 cube builder
consumes these; raw work dirs are gitignored and removable after cubing.

Missing S3 keys / apcp gaps append (de-duplicated) to
``data/cubes/missing_files.csv``. Temp GRIB files are staged per message with
unique names and deleted immediately after decode -- never glob-swept while
workers run (Week 2 lesson).

Usage::

    python -m src.extract.extract_gefsv12_bulk --config config.yaml --dry-run
    python -m src.extract.extract_gefsv12_bulk --config config.yaml \
        --splits test,ops --max-storms 1 --max-members 4
    python -m src.extract.extract_gefsv12_bulk --config config.yaml --resume
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from src.common.config import DEFAULT_CONFIG_PATH, ROOT, load_config, utc_now_iso
from src.extract.gefs_io import (
    REF_BUCKET, REF_VAR_FILES, OPS_BUCKET, MissingLog, ByteRangeReader,
    GribDecoder, check_disk_floor, http_size, member_list, ops_file_key,
    ref_file_key, select_ops_message, select_reforecast_message,
)
from src.smoke.run_3storm_smoke import init_date_for, load_split_rows, storm_stats

VARS = ["u10", "v10", "tmp2m", "cape", "apcp"]


def storm_list_for_split(split_rows: dict, split: str) -> list[dict]:
    """All storms of a split, deterministic order (by SID)."""
    stats = storm_stats(split_rows[split])
    return [stats[sid] for sid in sorted(stats)]


def expected_counts(members: list[str], leads: list[int], var_list: list[str]) -> int:
    return len(members) * len(leads) * len(var_list)


def extract_storm(storm: dict, cfg: dict, ex_cfg: dict, out_root: Path,
                  missing: MissingLog, reader: ByteRangeReader, workers: int = 8,
                  resume: bool = False, force: bool = False) -> dict:
    era = storm["era"]
    if era == "ops":
        from datetime import datetime

        init_dt = datetime.fromisoformat(storm["init"])
        cutoff = datetime.fromisoformat(cfg["splits"]["gefs11_cutoff"])
        assert init_dt >= cutoff, f"ops storm {storm['sid']} init {storm['init']} predates GEFSv12"
    members = member_list(era, int(ex_cfg.get("_max_members", 31)) if era == "ops"
                          else int(ex_cfg.get("_max_members", 5)))
    step = int(ex_cfg.get("lead_step_hours", 6))
    lead_max = int(ex_cfg.get("lead_days_max", 5)) * 24
    leads = list(range(step, lead_max + 1, step))
    dom = cfg["domain"]
    date_tag = storm["init"].replace("-", "") + "00"
    work = out_root / "_work" / storm["sid"]
    work.mkdir(parents=True, exist_ok=True)
    state_path = work / "state.json"
    raw_path = work / "raw.npz"

    completed: set[tuple] = set()
    arrays: dict[str, np.ndarray] = {}
    grid = None
    cape_levels: set[str] = set()
    prior_bytes = 0
    if resume and state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        completed = {tuple(t) for t in state.get("completed", [])}
        grid = state.get("grid")
        cape_levels = set(state.get("cape_levels", []))
        prior_bytes = int(state.get("bytes_read", 0))
        if raw_path.exists():
            with np.load(raw_path) as data:
                arrays = {k: data[k] for k in data.files}

    plans: list[dict] = []
    for mi, member in enumerate(members):
        for var in VARS:
            for li, lead in enumerate(leads):
                if (mi, var, li) in completed:
                    continue
                url = f"{member}/{var}/lead{lead}"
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
                        msg, gap = select_ops_message(msgs, gvar, ("surface", "180-0 mb above ground"), lead)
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

    def _allocate(sub, slats, slons):
        nonlocal grid
        for var in VARS:
            if var not in arrays:
                arrays[var] = np.full((len(members), len(leads), sub.shape[0], sub.shape[1]),
                                      np.nan, dtype=np.float32)
        if grid is None:
            grid = {"lats": [round(float(x), 4) for x in slats],
                    "lons": [round(float(x), 4) for x in slons],
                    "resolution_deg": None}

    def _handle(plan, sub, slats, slons, gmeta):
        var = plan["var"]
        if var not in arrays:
            _allocate(sub, slats, slons)
        if arrays[var].shape[2:] != sub.shape:
            raise RuntimeError(f"grid shape mismatch for {var}: {sub.shape} vs {arrays[var].shape[2:]}")
        arrays[var][plan["mi"], plan["li"]] = sub
        if plan["var"] == "cape":
            cape_levels.add(plan["level"])
        if grid is not None and grid.get("resolution_deg") is None:
            grid["resolution_deg"] = gmeta["resolution_deg"]

    def _read_safe(plan):
        try:
            sub, slats, slons, gmeta = reader.read_and_decode(
                plan["url"], plan["offset"], plan["length"], decoder, storm, f"gefs_{era}")
            return (plan, sub, slats, slons, gmeta), None
        except Exception as exc:  # noqa: BLE001
            return None, (plan, f"{type(exc).__name__}: {str(exc)[:140]}")

    decoder = GribDecoder(dom)
    t0 = time.time()
    if plans:
        res, err = _read_safe(plans[0])
        if err:
            missing.add(storm["sid"], storm["name"], f"gefs_{era}",
                        f"{err[0]['url']}@{err[0]['offset']}+{err[0]['length']}",
                        f"read/decode failed: {err[1]}")
        else:
            _handle(*res)
            rest = plans[1:]
            if rest:
                with ThreadPoolExecutor(max_workers=min(max(1, workers), len(rest))) as pool:
                    futures = {pool.submit(_read_safe, p): p for p in rest}
                    for fut in as_completed(futures):
                        res, err = fut.result()
                        if err:
                            missing.add(storm["sid"], storm["name"], f"gefs_{era}",
                                        f"{err[0]['url']}@{err[0]['offset']}+{err[0]['length']}",
                                        f"read/decode failed: {err[1]}")
                        else:
                            try:
                                _handle(*res)
                            except Exception as exc:  # noqa: BLE001
                                missing.add(storm["sid"], storm["name"], f"gefs_{era}",
                                            res[0]["url"], f"handle failed: {exc}")

    n_expected = expected_counts(members, leads, VARS)
    # source of truth for progress = finite planes in `arrays` (covers both
    # prior resumed work and this pass's fetches)
    completed_now: list[list] = []
    if arrays:
        for mi in range(len(members)):
            for var in VARS:
                if var not in arrays:
                    continue
                for li in range(len(leads)):
                    if np.isfinite(arrays[var][mi, li]).any():
                        completed_now.append([mi, var, li])
    n_done = len(completed_now)
    status = "complete" if n_done >= n_expected else "partial"
    if arrays:
        np.savez_compressed(raw_path, **arrays)
    state = {
        "sid": storm["sid"], "name": storm["name"], "season": storm["season"],
        "split": storm["split"], "era": era, "init": storm["init"],
        "peak_kmh": storm["peak_kmh"], "peak_time": storm["peak_time"],
        "peak_lat": storm["peak_lat"], "peak_lon": storm["peak_lon"],
        "members": members, "leads": leads, "vars": VARS,
        "grid": grid, "cape_levels": sorted(cape_levels),
        "n_expected": n_expected, "n_ok": int(n_done),
        "bytes_read": prior_bytes + reader.bytes_read,
        "status": status, "updated_utc": utc_now_iso(),
        "runtime_s": round(time.time() - t0, 1),
        # compact resume record: count + fingerprint only (the verbose
        # per-message triple list lives implicitly in raw.npz finiteness and
        # must never bloat git -- Weeks 3-4 audit)
        "completed_count": n_done,
        "completed_sha1": hashlib.sha1(
            json.dumps(sorted(completed_now)).encode()).hexdigest()[:12],
    }
    state_path.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    return state


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m src.extract.extract_gefsv12_bulk",
        description="Bulk GEFSv12 extraction (byte-range, resumable, bounded).")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    ap.add_argument("--splits", default="train,val,test,ops")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--max-storms", type=int, default=None,
                    help="per-split cap (bounded batches)")
    ap.add_argument("--max-members", type=int, default=None,
                    help="cap members per storm (bounded batches; full: 5 reforecast / 31 ops)")
    ap.add_argument("--lead-step", type=int, default=None)
    ap.add_argument("--resume", action="store_true", help="resume partial storms, skip complete")
    ap.add_argument("--force", action="store_true", help="re-extract even if complete")
    ap.add_argument("--batch-size", type=int, default=25,
                    help="storms per batch; disk floor is re-checked between batches")
    ap.add_argument("--scratch-dir", default=None,
                    help="scratch volume for per-message temp GRIB (default: <out-root>/_scratch)")
    ap.add_argument("--min-free-gb", type=float, default=20.0,
                    help="fail fast if the scratch/output volume has less free space")
    ap.add_argument("--out-root", default=None)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    ex_cfg = dict(cfg.get("extract") or {})
    ex_cfg["_max_members"] = args.max_members or 31
    if args.lead_step:
        ex_cfg["lead_step_hours"] = args.lead_step
    workers = args.workers or int(ex_cfg.get("workers", 8))
    out_root = Path(args.out_root) if args.out_root else ROOT / str(ex_cfg.get("out_root", "data/cubes"))
    out_root.mkdir(parents=True, exist_ok=True)
    scratch = Path(args.scratch_dir) if args.scratch_dir else out_root / "_scratch"
    scratch.mkdir(parents=True, exist_ok=True)
    check_disk_floor(out_root, args.min_free_gb, "(preflight)")
    missing = MissingLog(out_root / "missing_files.csv",
                         mode="append" if args.resume else "write")
    split_rows = load_split_rows(cfg)
    # split-count reconciliation (Week 1 audit: 243/39/36/86=404 undercounted
    # all-UNKNOWN-wind storms; corrected summary is 252/39/37/88=416)
    summary_path = ROOT / "data" / "splits" / "splits_summary.json"
    summary_counts = {}
    if summary_path.exists():
        summary_counts = {s: d["n_storms"] for s, d in
                          json.loads(summary_path.read_text(encoding="utf-8"))["splits"].items()}
    reconciliation = {}
    for split in [s.strip() for s in args.splits.split(",") if s.strip()]:
        csv_n = len(storm_stats(split_rows[split]))
        reconciliation[split] = {
            "splits_summary_n_storms": summary_counts.get(split),
            "csv_distinct_sids": csv_n,
            "match": summary_counts.get(split) == csv_n,
            "note": ("Week 1 report said 404 total; the summary undercounted "
                     "all-UNKNOWN-wind storms -- corrected total is 416 "
                     "(252 train / 39 val / 37 test / 88 ops)."),
        }

    total_msgs = 0
    total_bytes = 0.0
    plan_rows = []
    for split in [s.strip() for s in args.splits.split(",") if s.strip()]:
        storms = storm_list_for_split(split_rows, split)
        cap = args.max_storms or len(storms)
        storms = storms[:cap]
        for storm in storms:
            storm = dict(storm)
            storm["split"] = split
            storm["era"] = "ops" if split == "ops" else "reforecast"
            storm["init"] = init_date_for(storm["peak_time"])
            n_members = len(member_list(storm["era"], ex_cfg["_max_members"]))
            n_leads = int(ex_cfg.get("lead_days_max", 5)) * 24 // int(ex_cfg.get("lead_step_hours", 6))
            per_msg_mb = 1.6 if storm["era"] == "reforecast" else 0.45
            n_msgs = expected_counts([0] * n_members, [0] * n_leads, VARS)
            storm["_n_msgs"] = n_members * n_leads * len(VARS)
            storm["_mb"] = round(storm["_n_msgs"] * per_msg_mb, 1)
            total_msgs += storm["_n_msgs"]
            total_bytes += storm["_mb"]
            plan_rows.append(storm)
        if args.dry_run:
            print(f"[bulk] split {split}: {len(storms)} storm(s) selected "
                  f"(cap {cap} of {len(storm_stats(split_rows[split]))})")
    if args.dry_run:
        print(f"[bulk] DRY-RUN plan: {len(plan_rows)} storms, ~{total_msgs} messages, "
              f"~{total_bytes / 1024:.1f} GB, workers={workers}")
        for s in plan_rows[:10]:
            print(f"  {s['sid']} {s['name']:12} {s['split']}/{s['era']} "
                  f"{s['_n_msgs']} msgs ~{s['_mb']} MB")
        if len(plan_rows) > 10:
            print(f"  ... and {len(plan_rows) - 10} more")
        return 0

    reader = ByteRangeReader(scratch / "_tmp", missing)
    batch = {"generated_utc": utc_now_iso(), "storms": [], "bytes_read": 0,
             "missing_new": 0, "workers": workers, "batch_size": args.batch_size,
             "min_free_gb": args.min_free_gb, "scratch_dir": str(scratch),
             "reconciliation": reconciliation}
    try:
        check_disk_floor(scratch, args.min_free_gb, "(pre-batch)")
        for i, storm in enumerate(plan_rows, 1):
            if i > 1 and (i - 1) % args.batch_size == 0:
                free = check_disk_floor(scratch, args.min_free_gb, f"(before batch {i})")
                print(f"[bulk] batch boundary: {free:.1f} GB free -- proceeding", flush=True)
            print(f"[bulk] ({i}/{len(plan_rows)}) {storm['sid']} {storm['name']} "
                  f"[{storm['split']}/{storm['era']}] init {storm['init']}", flush=True)
            state = extract_storm(storm, cfg, ex_cfg, out_root, missing, reader,
                                  workers=workers, resume=args.resume, force=args.force)
            print(f"[bulk]   -> {state['status']} ({state['n_ok']}/{state['n_expected']} msgs, "
                  f"{state['runtime_s']}s)", flush=True)
            batch["storms"].append({k: state[k] for k in
                                    ("sid", "name", "split", "era", "init", "status",
                                     "n_ok", "n_expected", "runtime_s")})
    finally:
        reader.close()
    batch["bytes_read"] = reader.bytes_read
    batch["missing_new"] = missing.n
    batch["peak_free_gb_after"] = round(check_disk_floor(scratch, args.min_free_gb, "(post)"), 1)
    (out_root / "extract_manifest.json").write_text(
        json.dumps(batch, indent=2) + "\n", encoding="utf-8")
    print(f"[bulk] done: {len(batch['storms'])} storms, {reader.bytes_read / 1e6:.1f} MB read, "
          f"{missing.n} missing log rows -> {out_root / 'extract_manifest.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
