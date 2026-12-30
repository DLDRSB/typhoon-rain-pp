"""Build the fixed year-blocked split CSVs from IBTrACS v04r01.

Filters storms intersecting the full Philippine domain (4-22N, 115-130E;
``anchor_filter: null`` -- no Eastern Visayas or other sub-region anchor),
converts 1-minute USA_WIND to 10-minute winds, normalizes intensity with a
>= 300 km/h ceiling (never 185), assigns PAGASA categories, and writes the
four year-blocked split CSVs plus ``splits_summary.json``.

Usage::

    python -m src.splits.build_ibtracs_splits --config config.yaml \
        --input-csv data/raw/ibtracs/ibtracs.wp.list.v04r01.csv
    python -m src.splits.build_ibtracs_splits --validate-only

Hard assertions (the build fails loudly rather than emitting wrong artifacts):
- zero overlapping SIDs across splits;
- strict year membership per split;
- no rows initialized before the GEFSv11 cutoff (2020-09-23) in the ops split.

Exit codes: 0 success; 1 validation failure; 2 config/usage error.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from src.common.config import DEFAULT_CONFIG_PATH, ROOT, load_config, utc_now_iso
from src.splits.fetch_ibtracs import sha256_file  # shared helper; re-exported for tests

SPLIT_ORDER = ("train", "val", "test", "ops")
KT_TO_KMH = 1.852  # knots -> km/h

COLUMNS = [
    "sid", "season", "storm_name", "iso_time", "lat", "lon", "basin",
    "usa_wind_1min_kt", "wind_10min_kmh", "wind_10min_kmh_capped",
    "pagasa_category", "in_bbox",
]

_CAT_RANK = {"UNKNOWN": -1, "TD": 0, "TS": 1, "STS": 2, "TY": 3, "STY": 4}


# ----------------------------------------------------------------- parsing

def _num(v, allow_zero: bool = True):
    """IBTrACS numeric cell -> float | None (blank/'-999'/non-numeric -> None)."""
    if v is None:
        return None
    s = str(v).strip()
    if s == "":
        return None
    try:
        x = float(s)
    except ValueError:
        return None
    if math.isnan(x) or math.isinf(x):
        return None
    if x <= -900.0:  # -999 sentinel family
        return None
    if not allow_zero and x == 0.0:
        return None
    return x


def _iso(v):
    s = str(v or "").strip()
    if not s or s.startswith("0000"):
        return None
    try:
        return datetime.fromisoformat(s)
    except ValueError:
        return None


def parse_ibtracs_csv(path, max_rows: int | None = None):
    """Parse an IBTrACS list CSV into normalized track-point dicts.

    Handles the units row, blank/' '-padded cells, -999/empty/non-numeric
    sentinels in USA_WIND, and '0000-00-00 00:00:00' ISO_TIME placeholders.
    Returns (points, meta) where meta counts skipped rows.
    """
    points: list[dict] = []
    skipped_no_sid = 0
    skipped_bad_time = 0
    with open(path, "r", encoding="utf-8", errors="replace", newline="") as fh:
        reader = csv.DictReader(fh)
        for i, raw in enumerate(reader):
            if max_rows is not None and i >= max_rows:
                break
            row = {
                (k or "").strip(): (v.strip() if isinstance(v, str) else "")
                for k, v in raw.items()
            }
            sid = row.get("SID", "")
            if not sid:  # units row / blank line
                skipped_no_sid += 1
                continue
            dt = _iso(row.get("ISO_TIME"))
            if dt is None:
                skipped_bad_time += 1
                continue
            season = _num(row.get("SEASON"))
            points.append({
                "sid": sid,
                "season": int(season) if season is not None else None,
                "name": row.get("NAME", ""),
                "iso_time": dt.strftime("%Y-%m-%d %H:%M:%S"),
                "dt": dt,
                "lat": _num(row.get("LAT")),
                "lon": _num(row.get("LON")),
                "basin": row.get("BASIN", ""),
                "usa_wind_kt": _num(row.get("USA_WIND"), allow_zero=False),
            })
    return points, {
        "skipped_rows_no_sid": skipped_no_sid,
        "skipped_rows_bad_time": skipped_bad_time,
    }


# ------------------------------------------------- wind / category helpers

def kt_to_10min_kmh(kt, factor: float):
    """1-minute sustained wind (kt) -> 10-minute sustained wind (km/h)."""
    if kt is None:
        return None
    return kt * KT_TO_KMH * float(factor)


def apply_intensity_ceiling(kmh, ceiling: float, clip_185: bool = False):
    """Ceil at the configured intensity ceiling (default 300 km/h).

    Deliberately NEVER clips at 185 km/h: passing clip_185=True raises.
    """
    if kmh is None:
        return None
    if clip_185:
        raise ValueError("clip_185_kmh is forbidden by design (config must keep it false)")
    return min(kmh, float(ceiling))


def pagasa_category(kmh, thresholds: dict) -> str:
    """Map 10-minute wind (km/h) to a PAGASA category.

    TD <= td; TS <= ts; STS <= sts; TY <= ty; STY > ty; None -> UNKNOWN.
    With the default config: TD<=60, TS<=88, STS<=117, TY<=170, STY>170.
    """
    if kmh is None or (isinstance(kmh, float) and math.isnan(kmh)):
        return "UNKNOWN"
    if kmh <= thresholds["td"]:
        return "TD"
    if kmh <= thresholds["ts"]:
        return "TS"
    if kmh <= thresholds["sts"]:
        return "STS"
    if kmh <= thresholds["ty"]:
        return "TY"
    return "STY"


def in_domain(lat, lon, dom: dict) -> bool:
    """Inclusive bounding-box test; no anchor/sub-region logic of any kind."""
    if lat is None or lon is None:
        return False
    return (
        dom["lat_min"] <= lat <= dom["lat_max"]
        and dom["lon_min"] <= lon <= dom["lon_max"]
    )


def assign_split(year: int, splits_cfg: dict) -> str | None:
    for name in SPLIT_ORDER:
        span = splits_cfg[name]
        if span["start_year"] <= year <= span["end_year"]:
            return name
    return None


# -------------------------------------------------------------- build logic

def build_splits(points: list[dict], cfg: dict):
    """Group points into storms, filter to the domain, and bucket into splits.

    Returns (split_rows, unassigned, dropped_domain):
    - split_rows: {split: [row dict per track point]}
    - unassigned: storms whose season falls outside every split range (e.g. 2020)
    - dropped_domain: storms that never intersect the bounding box
    """
    dom = cfg["domain"]
    ib = cfg["ibtracs"]
    sc = cfg["splits"]
    factor = float(ib["wind_1min_to_10min_factor"])
    ceiling = float(ib["intensity_ceiling_kmh"])
    if ib.get("clip_185_kmh"):
        raise ValueError("config sets clip_185_kmh=true -- forbidden by design")
    thresholds = ib["pagasa_thresholds_kmh"]

    by_sid: dict[str, list[dict]] = defaultdict(list)
    for p in points:
        by_sid[p["sid"]].append(p)

    split_rows: dict[str, list[dict]] = {s: [] for s in SPLIT_ORDER}
    unassigned: list[dict] = []
    dropped_domain: list[dict] = []

    for sid in sorted(by_sid):
        pts = sorted(by_sid[sid], key=lambda p: p["dt"])
        season = next((p["season"] for p in pts if p["season"] is not None), None)
        if season is None:
            unassigned.append({"sid": sid, "reason": "no usable SEASON"})
            continue
        split = assign_split(season, sc)
        if split is None:
            unassigned.append({"sid": sid, "season": season,
                               "reason": f"season {season} outside all split ranges"})
            continue
        if not any(in_domain(p["lat"], p["lon"], dom) for p in pts):
            dropped_domain.append({"sid": sid, "season": season, "would_be_split": split})
            continue
        for p in pts:
            w10 = kt_to_10min_kmh(p["usa_wind_kt"], factor)
            w10c = apply_intensity_ceiling(w10, ceiling)
            split_rows[split].append({
                "sid": sid,
                "season": season,
                "storm_name": p["name"],
                "iso_time": p["iso_time"],
                "lat": p["lat"],
                "lon": p["lon"],
                "basin": p["basin"],
                "usa_wind_1min_kt": p["usa_wind_kt"],
                "wind_10min_kmh": w10,
                "wind_10min_kmh_capped": w10c,
                "pagasa_category": pagasa_category(w10c, thresholds),
                "in_bbox": in_domain(p["lat"], p["lon"], dom),
            })
    return split_rows, unassigned, dropped_domain


# ------------------------------------------------------------- assertions

def assert_no_sid_overlap(split_rows: dict) -> None:
    """A SID (storm) may appear in exactly one split; repeated track points of
    the same storm within one split are expected and are not overlaps."""
    seen: set = set()
    dupes: set = set()
    for s in SPLIT_ORDER:
        sids = {r["sid"] for r in split_rows.get(s, [])}
        dupes |= seen & sids
        seen |= sids
    if dupes:
        raise AssertionError(f"SIDs appear in multiple splits: {sorted(dupes)}")


def assert_strict_years(split_rows: dict, splits_cfg: dict) -> None:
    for s in SPLIT_ORDER:
        span = splits_cfg[s]
        bad = [r for r in split_rows.get(s, [])
               if not (span["start_year"] <= r["season"] <= span["end_year"])]
        if bad:
            raise AssertionError(
                f"split {s} contains rows outside {span['start_year']}-{span['end_year']}: "
                f"{sorted({r['season'] for r in bad})}"
            )


def assert_ops_cutoff(split_rows: dict, cutoff_iso: str) -> None:
    cutoff = datetime.fromisoformat(cutoff_iso)
    bad = [r for r in split_rows.get("ops", [])
           if datetime.fromisoformat(r["iso_time"]) < cutoff]
    if bad:
        raise AssertionError(
            f"ops split contains {len(bad)} row(s) before GEFSv11 cutoff {cutoff_iso}"
        )


# ----------------------------------------------------------------- output

def split_filename(split: str, splits_cfg: dict) -> str:
    span = splits_cfg[split]
    return f"{split}_{span['start_year']}_{span['end_year']}.csv"


def _fmt(v, nd: int) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return ""
    return f"{v:.{nd}f}"


def build_summary(split_rows: dict, unassigned: list[dict], dropped_domain: list[dict],
                  cfg: dict, input_path) -> dict:
    sc, ib, dom = cfg["splits"], cfg["ibtracs"], cfg["domain"]
    th = ib["pagasa_thresholds_kmh"]
    splits = {}
    for split in SPLIT_ORDER:
        rows = split_rows.get(split, [])
        bbox_rows = [r for r in rows if r["in_bbox"]]
        point_hist = Counter(r["pagasa_category"] for r in bbox_rows)
        # every storm counts, even all-UNKNOWN-wind ones (Week 3-4 audit fix:
        # the old loop skipped sids whose rows never outranked UNKNOWN)
        storm_max: dict[str, str] = {r["sid"]: "UNKNOWN" for r in rows}
        for r in rows:
            if _CAT_RANK.get(r["pagasa_category"], -1) > _CAT_RANK.get(storm_max[r["sid"]], -1):
                storm_max[r["sid"]] = r["pagasa_category"]
        storm_hist = Counter(storm_max.values())
        splits[split] = {
            "years": [sc[split]["start_year"], sc[split]["end_year"]],
            "n_storms": len(storm_max),
            "n_points": len(rows),
            "n_points_in_bbox": len(bbox_rows),
            "pagasa_point_histogram_in_bbox": dict(sorted(point_hist.items())),
            "pagasa_storm_max_category_histogram": dict(sorted(storm_hist.items())),
        }

    # Re-run the hard checks here so the summary always reports verified state.
    try:
        assert_no_sid_overlap(split_rows)
        overlap_ok = True
    except AssertionError:
        overlap_ok = False
    year_ok = True
    for s in SPLIT_ORDER:
        span = sc[s]
        if any(not (span["start_year"] <= r["season"] <= span["end_year"])
               for r in split_rows.get(s, [])):
            year_ok = False
    ops_ok = True
    try:
        assert_ops_cutoff(split_rows, sc["gefs11_cutoff"])
    except AssertionError:
        ops_ok = False

    ip = Path(input_path) if input_path else None
    return {
        "generated_utc": utc_now_iso(),
        "anchor_filter": dom["anchor_filter"],
        "domain": {k: dom[k] for k in ("lat_min", "lat_max", "lon_min", "lon_max", "anchor_filter")},
        "wind_1min_to_10min_factor": ib["wind_1min_to_10min_factor"],
        "intensity_ceiling_kmh": ib["intensity_ceiling_kmh"],
        "clip_185_kmh": ib["clip_185_kmh"],
        "ops_cycle_utc": sc["ops_cycle_utc"],
        "gefs11_cutoff": sc["gefs11_cutoff"],
        "input": {
            "filename": ip.name if ip else None,
            "sha256": sha256_file(ip) if ip and ip.exists() else None,
        },
        "total_storms": len({r["sid"] for s in SPLIT_ORDER for r in split_rows.get(s, [])}),
        "total_points": sum(len(split_rows.get(s, [])) for s in SPLIT_ORDER),
        "unassigned_storms": {"count": len(unassigned), "items": unassigned},
        "dropped_storms_outside_domain": {"count": len(dropped_domain), "items": dropped_domain},
        "splits": splits,
        "checks": {
            "zero_sid_overlap": overlap_ok,
            "strict_year_membership": year_ok,
            "ops_after_gefs11_cutoff": ops_ok,
        },
    }


def write_outputs(split_rows: dict, unassigned: list[dict], dropped_domain: list[dict],
                  cfg: dict, out_dir: Path, input_path) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sc = cfg["splits"]
    for split in SPLIT_ORDER:
        rows = sorted(split_rows.get(split, []), key=lambda r: (r["sid"], r["iso_time"]))
        path = out_dir / split_filename(split, sc)
        tmp = path.with_suffix(".csv.tmp")
        with open(tmp, "w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=COLUMNS)
            w.writeheader()
            for r in rows:
                w.writerow({
                    **r,
                    "lat": _fmt(r["lat"], 2),
                    "lon": _fmt(r["lon"], 2),
                    "usa_wind_1min_kt": _fmt(r["usa_wind_1min_kt"], 1),
                    "wind_10min_kmh": _fmt(r["wind_10min_kmh"], 2),
                    "wind_10min_kmh_capped": _fmt(r["wind_10min_kmh_capped"], 2),
                    "in_bbox": "true" if r["in_bbox"] else "false",
                })
        tmp.replace(path)  # atomic promote
    summary = build_summary(split_rows, unassigned, dropped_domain, cfg, input_path)
    tmp = out_dir / "splits_summary.json.tmp"
    tmp.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    tmp.replace(out_dir / "splits_summary.json")
    return summary


def _print_table(summary: dict) -> None:
    print(f"{'split':6} {'storms':>7} {'points':>7} {'bbox pts':>9}  categories (bbox points)")
    for s in SPLIT_ORDER:
        d = summary["splits"][s]
        hist = d["pagasa_point_histogram_in_bbox"]
        tops = ", ".join(f"{k}:{v}" for k, v in hist.items()) or "-"
        print(f"{s:6} {d['n_storms']:>7} {d['n_points']:>7} {d['n_points_in_bbox']:>9}  {tops}")
    un = summary["unassigned_storms"]
    dr = summary["dropped_storms_outside_domain"]
    print(f"unassigned storms: {un['count']}; dropped (outside domain): {dr['count']}")
    print(f"checks: {summary['checks']}")


# ------------------------------------------------------------ validate-only

def read_split_csv(path: Path) -> list[dict]:
    with open(path, "r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if [h.strip() for h in (reader.fieldnames or [])] != COLUMNS:
            raise ValueError(f"{path.name}: header mismatch: {reader.fieldnames}")
        rows = []
        for r in reader:
            rows.append({
                "sid": r["sid"],
                "season": int(r["season"]),
                "storm_name": r["storm_name"],
                "iso_time": r["iso_time"],
                "lat": float(r["lat"]) if r["lat"] else None,
                "lon": float(r["lon"]) if r["lon"] else None,
                "usa_wind_1min_kt": float(r["usa_wind_1min_kt"]) if r["usa_wind_1min_kt"] else None,
                "wind_10min_kmh_capped": (float(r["wind_10min_kmh_capped"])
                                          if r["wind_10min_kmh_capped"] else None),
                "pagasa_category": r["pagasa_category"],
                "in_bbox": r["in_bbox"] == "true",
            })
    return rows


def validate_outputs(out_dir: Path, cfg: dict) -> int:
    out_dir = Path(out_dir)
    sc = cfg["splits"]
    failures: list[str] = []
    rows_by_split: dict[str, list[dict]] = {}
    for split in SPLIT_ORDER:
        path = out_dir / split_filename(split, sc)
        if not path.exists():
            failures.append(f"missing file: {path}")
            continue
        try:
            rows_by_split[split] = read_split_csv(path)
        except Exception as exc:
            failures.append(str(exc))
    if failures:
        for f in failures:
            print(f"FAIL: {f}")
        return 1
    try:
        assert_no_sid_overlap(rows_by_split)
        assert_strict_years(rows_by_split, sc)
        assert_ops_cutoff(rows_by_split, sc["gefs11_cutoff"])
    except AssertionError as exc:
        print(f"FAIL: {exc}")
        return 1
    spath = out_dir / "splits_summary.json"
    if not spath.exists():
        print(f"FAIL: missing {spath}")
        return 1
    summary = json.loads(spath.read_text(encoding="utf-8"))
    for split in SPLIT_ORDER:
        got = len(rows_by_split[split])
        want = summary["splits"][split]["n_points"]
        if got != want:
            print(f"FAIL: {split}: summary n_points={want} but CSV has {got} rows")
            return 1
    print("VALIDATION PASS: schemas, disjoint SIDs, strict years, ops cutoff, summary consistency")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m src.splits.build_ibtracs_splits",
        description="Build year-blocked IBTrACS splits for the Philippine domain.",
    )
    ap.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    ap.add_argument("--input-csv", default=None, help="IBTrACS list CSV (raw download or fixture)")
    ap.add_argument("--out-dir", default=str(ROOT / "data" / "splits"))
    ap.add_argument("--validate-only", action="store_true",
                    help="re-run all assertions on existing outputs; write nothing")
    args = ap.parse_args(argv)
    try:
        cfg = load_config(args.config)
    except Exception as exc:
        print(f"ERROR: config load failed: {exc}")
        return 2
    if args.validate_only:
        return validate_outputs(Path(args.out_dir), cfg)
    if not args.input_csv:
        print("ERROR: --input-csv is required unless --validate-only")
        return 2
    points, meta = parse_ibtracs_csv(args.input_csv)
    print(f"[parse] {len(points)} track points "
          f"(skipped: {meta['skipped_rows_no_sid']} units/blank, "
          f"{meta['skipped_rows_bad_time']} bad timestamp)")
    split_rows, unassigned, dropped_domain = build_splits(points, cfg)
    assert_no_sid_overlap(split_rows)
    assert_strict_years(split_rows, cfg["splits"])
    assert_ops_cutoff(split_rows, cfg["splits"]["gefs11_cutoff"])
    summary = write_outputs(split_rows, unassigned, dropped_domain, cfg, Path(args.out_dir), args.input_csv)
    _print_table(summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
