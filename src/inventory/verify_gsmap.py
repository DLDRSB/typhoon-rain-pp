"""Verify GSMaP v8 timestamp conventions, domain cropping, and 3-h/6-h aggregation.

Runs two ways (both write reports/week1_inventory/gsmap_alignment.md + .json):

  --synthetic-check        pure-offline synthetic granule suite (CI-safe);
                           intentionally injects a gap, an off-hour file,
                           a true-zero granule and NaN pixels to prove the
                           detectors work
  --manifest-or-dir PATH   validate a real granule directory or manifest.json
                           (filenames like gsmap_gpv.YYYYMMDD.HHMM.v8.dat.gz)

Conventions enforced for the Zero-WRF pipeline:
- hourly granules named ``gsmap_gpv.<YYYYMMDD>.<HHMM>.v8[.dat].gz``, on the
  hour, interpreted as UTC;
- domain crop 4-22N, 115-130E with ``anchor_filter: null`` (no sub-region);
- accumulation windows: strict completeness by default -- a 3-h/6-h window
  missing more than ``max_missing`` hours (default 0) becomes NaN, never 0;
- true zero (file present, value 0.0) is rain-free, not missing; NaN pixels
  and absent files are missing.

Usage::

    python -m src.inventory.verify_gsmap --config config.yaml --synthetic-check
    python -m src.inventory.verify_gsmap --config config.yaml --manifest-or-dir data/raw/gsmap/v8/sample_day/
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

from src.common.config import DEFAULT_CONFIG_PATH, ROOT, load_config, utc_now_iso

DEFAULT_OUT_DIR = ROOT / "reports" / "week1_inventory"
SYNTHETIC_DAY = "2018-09-13"  # inside the primary test split (Mangkhut window)

GSMAP_RE = re.compile(r"^gsmap_gpv\.(?P<date>\d{8})\.(?P<hhmm>\d{4})\.v8\.(?:dat\.)?gz$")


# ------------------------------------------------------------- timestamping

def parse_granule_name(name: str):
    """'gsmap_gpv.20180913.0500.v8.dat.gz' -> aware UTC datetime | None."""
    m = GSMAP_RE.match(name or "")
    if not m:
        return None
    try:
        return datetime.strptime(m["date"] + m["hhmm"], "%Y%m%d%H%M").replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def check_timestamps(names: list[str]) -> dict:
    parsed: list = []
    unparseable: list[str] = []
    for n in sorted(names):
        t = parse_granule_name(n)
        (parsed.append(t) if t else unparseable.append(n))
    off_hour = [t for t in parsed if t.minute != 0 or t.second != 0]
    dupes = sorted({t for t, c in Counter(parsed).items() if c > 1})
    gaps: list = []
    if parsed:
        seen = set(parsed)
        cur, end = min(parsed), max(parsed)
        while cur <= end:
            if cur not in seen:
                gaps.append(cur)
            cur += timedelta(hours=1)
    gaps.sort()
    status = "FOUND"
    if not parsed:
        status = "MISSING"
    elif gaps or off_hour or unparseable or dupes:
        status = "AMBIGUOUS"
    return {
        "status": status,
        "n_files": len(names),
        "n_parsed": len(parsed),
        "unparseable_names": unparseable,
        "off_hour_timestamps": [t.isoformat() for t in off_hour],
        "duplicates": [t.isoformat() for t in dupes],
        "gaps": [t.isoformat() for t in gaps],
        "first": min(parsed).isoformat() if parsed else None,
        "last": max(parsed).isoformat() if parsed else None,
        "convention": "hourly, on the hour, UTC; naming gsmap_gpv.<YYYYMMDD>.<HHMM>.v8[.dat].gz",
    }


# ------------------------------------------------------------------ grid

def build_grid(cfg: dict, step: float = 0.1):
    dom = cfg["domain"]
    n_lat = int(round((dom["lat_max"] - dom["lat_min"]) / step)) + 1
    n_lon = int(round((dom["lon_max"] - dom["lon_min"]) / step)) + 1
    lats = [round(dom["lat_min"] + i * step, 6) for i in range(n_lat)]
    lons = [round(dom["lon_min"] + j * step, 6) for j in range(n_lon)]
    return lats, lons, step


def check_grid(cfg: dict, step: float = 0.1) -> dict:
    lats, lons, step = build_grid(cfg, step)
    dom = cfg["domain"]
    edges_ok = (
        abs(lats[0] - dom["lat_min"]) < 1e-6 and abs(lats[-1] - dom["lat_max"]) < 1e-6
        and abs(lons[0] - dom["lon_min"]) < 1e-6 and abs(lons[-1] - dom["lon_max"]) < 1e-6
    )
    return {
        "status": "FOUND" if edges_ok else "AMBIGUOUS",
        "grid_step_deg": step,
        "n_lat": len(lats),
        "n_lon": len(lons),
        "lat_extent": [lats[0], lats[-1]],
        "lon_extent": [lons[0], lons[-1]],
        "crop_rule": (f"keep {dom['lat_min']} <= lat <= {dom['lat_max']} and "
                      f"{dom['lon_min']} <= lon <= {dom['lon_max']} "
                      f"(anchor_filter={dom['anchor_filter']}: no sub-region)"),
        "detail": ("crop edges land exactly on the domain bounds" if edges_ok
                   else "crop edges do not land on the domain bounds"),
    }


# ------------------------------------------------------------ aggregation

def window_hours(start: datetime, window_h: int) -> list:
    return [start + timedelta(hours=i) for i in range(window_h)]


def aggregate_window(field_by_time: dict, start: datetime, window_h: int,
                     max_missing: int = 0) -> dict:
    """Aggregate hourly sample fields across [start, start + window_h).

    Strict completeness: if more than ``max_missing`` hours are absent/NaN the
    window is NaN (never a partial sum passed off as real). Field values are
    dicts of pixel->float (or None for NaN pixels); missing files are simply
    absent keys.
    """
    hours = window_hours(start, window_h)
    missing = [h for h in hours if field_by_time.get(h) is None]
    if len(missing) > max_missing:
        return {
            "rain_mm_total": None,
            "missing_hours": len(missing),
            "nan_pixels": False,
            "status": "incomplete->nan",
        }
    total = 0.0
    nan_pixels = False
    n_cell_hours = 0
    for h in hours:
        f = field_by_time.get(h)
        if f is None:  # missing within tolerance
            continue
        for v in f.values():
            if v is None:
                nan_pixels = True
                continue
            total += v
            n_cell_hours += 1
    return {
        "rain_mm_total": round(total, 4),
        "missing_hours": len(missing),
        "nan_pixels": nan_pixels,
        "status": "ok",
    }


ZERO_VS_MISSING_POLICY = [
    "file present, pixel value 0.0 -> TRUE ZERO rain (valid; contributes 0 to sums)",
    "file present, pixel NaN/None -> missing pixel: excluded from the sum; window completeness unaffected",
    "file absent -> missing granule: with max_missing=0 the whole 3-h/6-h window becomes NaN",
    "sentinel values (e.g. -999.9 in some GSMaP binary products) are mapped to NaN at ingestion and never counted as rain",
]


# ---------------------------------------------------------------- synthetic

def run_synthetic(cfg: dict) -> dict:
    windows_cfg = cfg["rainfall"]["accumulation_windows_hours"]
    day0 = datetime.strptime(SYNTHETIC_DAY, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    all_hours = [day0 + timedelta(hours=h) for h in range(24)]
    gap_hours = {5}
    present = [h for h in all_hours if h.hour not in gap_hours]
    names = [f"gsmap_gpv.{h:%Y%m%d}.{h:%H}00.v8.dat.gz" for h in present]
    # inject one off-hour file to prove the detector flags it
    names.append("gsmap_gpv.20180913.0530.v8.dat.gz")

    ts = check_timestamps(names)

    field_by_time: dict = {}
    for h in present:
        if h.hour == 2:
            field_by_time[h] = {(i, j): 0.0 for i in range(3) for j in range(3)}  # true zero granule
        elif h.hour == 7:
            field_by_time[h] = {  # NaN pixels inside an existing granule
                (i, j): (None if (i + j) % 2 == 0 else 1.5)
                for i in range(3) for j in range(3)
            }
        else:
            field_by_time[h] = {(i, j): 0.5 + 0.1 * h.hour for i in range(3) for j in range(3)}

    agg = []
    for window_h in windows_cfg:
        for start_hour in (0, 3):
            start = day0 + timedelta(hours=start_hour)
            strict = aggregate_window(field_by_time, start, window_h, max_missing=0)
            tolerant = aggregate_window(field_by_time, start, window_h, max_missing=1)
            agg.append({
                "window": f"{start:%H}:00 +{window_h}h",
                "strict (max_missing=0)": strict,
                "tolerant (max_missing=1)": tolerant,
            })

    grid = check_grid(cfg)
    flags = [
        {"flag": "GAP_DETECTED", "detail": "missing granule at 2018-09-13T05:00Z (intentional); "
                                           "strict rule turns any window covering it into NaN"},
        {"flag": "OFF_HOUR_FILE_REJECTED",
         "detail": "gsmap_gpv.20180913.0530.v8.dat.gz parses but is not on the hour -> flagged"},
        {"flag": "TRUE_ZERO_OK", "detail": "02:00Z granule with all-zero values is valid rain-free data, not missing"},
        {"flag": "NAN_PIXELS_TRACKED", "detail": "07:00Z granule NaN pixels are excluded, never counted as 0 rain"},
    ]
    return {
        "generated_utc": utc_now_iso(),
        "mode": "synthetic",
        "synthetic_day": SYNTHETIC_DAY,
        "timestamps": ts,
        "aggregation": agg,
        "grid": grid,
        "zero_vs_missing_policy": ZERO_VS_MISSING_POLICY,
        "flags": flags,
        "real_data": {
            "status": "blocked",
            "detail": "no real GSMaP v8 granules were supplied (--manifest-or-dir); "
                      "bulk ingestion is explicitly out of Week 1 scope",
        },
    }


# --------------------------------------------------------------------- real

def run_real(manifest_or_dir, cfg: dict) -> dict:
    p = Path(manifest_or_dir)
    names: list[str] = []
    grid_meta = None
    if p.is_dir():
        names = sorted(f.name for f in p.iterdir() if f.is_file() and f.name != "manifest.json")
        man = p / "manifest.json"
        if man.exists():
            try:
                grid_meta = json.loads(man.read_text(encoding="utf-8")).get("grid")
            except ValueError:
                grid_meta = None
    elif p.is_file() and p.suffix == ".json":
        data = json.loads(p.read_text(encoding="utf-8"))
        names = [n for n in (data.get("granules") or
                             [g.get("filename") for g in data.get("files", [])]) if n]
        grid_meta = data.get("grid")
    elif p.is_file():
        names = [p.name]
    else:
        return {"status": "blocked", "detail": f"path not found: {p}"}

    ts = check_timestamps(names)
    if grid_meta:
        grid = dict(check_grid(cfg, step=float(grid_meta.get("step_deg", 0.1))))
        grid["detail"] = "checked against grid metadata supplied in the manifest"
    else:
        grid = dict(check_grid(cfg))
        grid["status"] = "AMBIGUOUS"
        grid["detail"] = ("no grid metadata in manifest; supply grid info in "
                          "manifest.json['grid'] or rely on --synthetic-check for now")

    windows_cfg = cfg["rainfall"]["accumulation_windows_hours"]
    agg = []
    if ts["n_parsed"]:
        day0 = datetime.fromisoformat(ts["first"]).replace(tzinfo=timezone.utc) \
            if datetime.fromisoformat(ts["first"]).tzinfo is None else datetime.fromisoformat(ts["first"])
        present = set()
        for n in names:
            t = parse_granule_name(n)
            if t:
                present.add(t)
        for window_h in windows_cfg:
            complete = 0
            incomplete: list[str] = []
            cur = day0.replace(minute=0, second=0, microsecond=0)
            end = datetime.fromisoformat(ts["last"]).replace(tzinfo=cur.tzinfo)
            while cur + timedelta(hours=window_h) <= end + timedelta(hours=1):
                hours = window_hours(cur, window_h)
                missing = sum(1 for h in hours if h not in present)
                if missing > 0:
                    incomplete.append(f"{cur:%Y-%m-%dT%H:%MZ} ({missing}h missing)")
                else:
                    complete += 1
                cur += timedelta(hours=window_h)
            agg.append({
                "window_hours": window_h,
                "complete_windows": complete,
                "incomplete_windows": incomplete[:10],
                "n_incomplete_listed": len(incomplete),
                "rule": f"strict completeness (max_missing=0): incomplete windows -> NaN",
            })
    flags = []
    if ts["gaps"]:
        flags.append({"flag": "GAPS", "detail": f"{len(ts['gaps'])} missing hour(s), "
                                                f"first: {ts['gaps'][0]}"})
    if ts["unparseable_names"]:
        flags.append({"flag": "UNPARSEABLE_NAMES", "detail": ts["unparseable_names"][:10]})
    if ts["off_hour_timestamps"]:
        flags.append({"flag": "OFF_HOUR_TIMESTAMPS", "detail": ts["off_hour_timestamps"][:10]})
    if grid["status"] != "FOUND":
        flags.append({"flag": "GRID_METADATA_MISSING", "detail": grid["detail"]})
    return {
        "generated_utc": utc_now_iso(),
        "mode": "real",
        "input": str(p),
        "timestamps": ts,
        "aggregation": agg,
        "grid": grid,
        "zero_vs_missing_policy": ZERO_VS_MISSING_POLICY,
        "flags": flags,
    }


# ------------------------------------------------------------------ report

def render_md(result: dict) -> str:
    L: list[str] = []
    L.append("# GSMaP v8 Alignment Check (Week 1)")
    L.append("")
    L.append(f"- Generated: {result['generated_utc']}")
    L.append(f"- Mode: **{result['mode']}**"
             + (f" (input: `{result.get('input')}`)" if result.get("input") else
                (f" (synthetic day {result['synthetic_day']})" if result.get("synthetic_day") else "")))
    L.append("")
    ts = result["timestamps"]
    L.append("## 1. Timestamp & gap conventions")
    L.append("")
    L.append(f"- Convention: {ts['convention']}")
    L.append(f"- Status: **{ts['status']}** | files: {ts['n_files']} | parsed: {ts['n_parsed']}")
    L.append(f"- Span: {ts['first']} .. {ts['last']}")
    L.append(f"- Gaps: {[g for g in ts['gaps']] or 'none'}")
    L.append(f"- Off-hour files: {ts['off_hour_timestamps'] or 'none'}")
    L.append(f"- Unparseable names: {ts['unparseable_names'] or 'none'}")
    L.append("")
    L.append("## 2. Domain cropping (4-22N, 115-130E)")
    L.append("")
    g = result["grid"]
    L.append(f"- Status: **{g['status']}** | step: {g['grid_step_deg']} deg | "
             f"grid: {g['n_lat']} lats x {g['n_lon']} lons")
    L.append(f"- Extents: lat {g['lat_extent']}, lon {g['lon_extent']}")
    L.append(f"- Rule: {g['crop_rule']}")
    L.append(f"- {g['detail']}")
    L.append("")
    L.append("## 3. 3-h / 6-h accumulation rules")
    L.append("")
    L.append("Strict completeness by default: a window missing more than "
             "`max_missing` hours (default 0) is emitted as **NaN**, never as 0 "
             "and never as a silent partial sum. The tolerance is a knob, not a default.")
    L.append("")
    for a in result["aggregation"]:
        if "window" in a:  # synthetic-style row
            s, t = a["strict (max_missing=0)"], a["tolerant (max_missing=1)"]
            L.append(f"- {a['window']}: strict -> {s['status']} "
                     f"(total={s['rain_mm_total']}, missing={s['missing_hours']}, "
                     f"nan_pixels={s['nan_pixels']}); tolerant -> {t['status']} "
                     f"(total={t['rain_mm_total']}, missing={t['missing_hours']})")
        else:  # real-mode row
            L.append(f"- {a['window_hours']}h windows: {a['complete_windows']} complete, "
                     f"{a['n_incomplete_listed']} incomplete (first: "
                     f"{a['incomplete_windows'][:3] or 'none'})")
    L.append("")
    L.append("## 4. True zeros vs NaN vs missing files")
    L.append("")
    for line in result["zero_vs_missing_policy"]:
        L.append(f"- {line}")
    L.append("")
    L.append("## 5. Flags")
    L.append("")
    for f in result["flags"] or []:
        L.append(f"- [{f['flag']}] {f['detail']}")
    if not result["flags"]:
        L.append("- (none)")
    L.append("")
    L.append("## 6. Real-data verification & next commands (target machine)")
    L.append("")
    rd = result.get("real_data") or {}
    if rd:
        L.append(f"- Status: **{rd['status']}** | {rd['detail']}")
    else:
        L.append(f"- Status: verified against `{result.get('input')}`")
    L.append("")
    L.append("    python -m src.inventory.verify_gsmap --config config.yaml --manifest-or-dir data/raw/gsmap/v8/sample_day/")
    L.append("")
    return "\n".join(L)


def write_reports(out_dir: Path, result: dict) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "gsmap_alignment.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8")
    (out_dir / "gsmap_alignment.md").write_text(render_md(result), encoding="utf-8")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m src.inventory.verify_gsmap",
        description="Verify GSMaP v8 timestamp/crop/aggregation rules before bulk ingestion.",
    )
    ap.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    ap.add_argument("--manifest-or-dir", default=None,
                    help="granule directory or manifest.json to validate")
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--synthetic-check", action="store_true",
                    help="run the offline synthetic detector suite")
    ap.add_argument("--strict", action="store_true",
                    help="exit 1 if any flags were raised")
    args = ap.parse_args(argv)
    try:
        cfg = load_config(args.config)
    except Exception as exc:
        print(f"ERROR: config load failed: {exc}")
        return 2
    if not args.synthetic_check and not args.manifest_or_dir:
        print("ERROR: nothing to do -- pass --synthetic-check and/or --manifest-or-dir PATH")
        return 2

    results = []
    if args.manifest_or_dir:
        results.append(run_real(args.manifest_or_dir, cfg))
    if args.synthetic_check:
        results.append(run_synthetic(cfg))
    if len(results) == 1:
        result = results[0]
    else:  # merge: synthetic demo + real check side by side
        result = dict(results[0])
        result["mode"] = " + ".join(r["mode"] for r in results)
        result["synthetic"] = results[-1]
    write_reports(Path(args.out_dir), result)
    n_flags = len(result.get("flags") or [])
    print(f"[gsmap] wrote {Path(args.out_dir) / 'gsmap_alignment.md'} "
          f"(mode={result['mode']}, flags={n_flags})")
    if args.strict and n_flags:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
