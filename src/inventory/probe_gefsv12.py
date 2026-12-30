"""Probe GEFSv12 inventory metadata via Herbie (idx files only, no bulk data).

Verifies the channel schema needed by the Zero-WRF pipeline:
- 10 m wind components (UGRD/VGRD at 10 m above ground),
- TMP at 2 m, and UGRD/VGRD/TMP on pressure levels (``vgrd_pres`` / ``tmp_pres``),
- CAPE at the surface, APCP (accumulated precip) at the surface,
plus grid resolution clues (0.25 deg vs 0.5 deg), lead-time steps, and APCP
accumulation reset intervals.

Modes:
  --mock-inventory FILE   run against a JSON inventory snapshot (offline/CI)
  (default)               attempt Herbie against the live NOAA buckets

Everything is written to ``reports/week1_inventory/gefsv12_inventory.{json,md}``
with explicit MISSING / AMBIGUOUS flags and reproducer commands for the
network-enabled target machine. Exit code is 0 even when blocked (the report
is the artifact); pass --strict to fail on any MISSING/AMBIGUOUS channel.

Usage::

    python -m src.inventory.probe_gefsv12 --config config.yaml --reforecast-date 2013-11-06
    python -m src.inventory.probe_gefsv12 --ops-date 2025-09-01
    python -m src.inventory.probe_gefsv12 --mock-inventory tests/fixtures/mock_gefsv12_inventory.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.parse
import urllib.request
from datetime import datetime
from pathlib import Path

from src.common.config import DEFAULT_CONFIG_PATH, ROOT, load_config, utc_now_iso

DEFAULT_REFORCAST_DATE = "2013-11-06"  # Haiyan init, inside the primary test split
DEFAULT_LEAD_HOURS = (0, 24)
DEFAULT_OUT_DIR = ROOT / "reports" / "week1_inventory"

# channel id, human label, (GRIB var, expected level or "pres" family)
CHANNELS = [
    ("ugrd_10m", "UGRD:10 m above ground", ("UGRD", "10 m above ground")),
    ("vgrd_10m", "VGRD:10 m above ground", ("VGRD", "10 m above ground")),
    ("tmp_2m", "TMP:2 m above ground", ("TMP", "2 m above ground")),
    ("ugrd_pres", "UGRD on pressure levels", ("UGRD", "pres")),
    ("vgrd_pres", "VGRD on pressure levels", ("VGRD", "pres")),
    ("tmp_pres", "TMP on pressure levels", ("TMP", "pres")),
    ("cape_sfc", "CAPE:surface", ("CAPE", "surface")),
    ("apcp_sfc", "APCP:surface (accum precip)", ("APCP", "surface")),
]

_PRES_TOKENS = ("mb", "hpa", "isobaric")
_ACC_RE = re.compile(r"(\d+)\s*-\s*(\d+)\s*hour")
_GRID_TOKENS = (("0p25", 0.25), ("0.25", 0.25), ("0p50", 0.5), ("0.50", 0.5), ("0p5", 0.5))


# ------------------------------------------------------------- normalization

def _split_search(ss: str) -> tuple[str, str]:
    """':VGRD:10 m above ground' -> ('VGRD', '10 m above ground')."""
    parts = [p for p in (ss or "").split(":") if p]
    if not parts:
        return "", ""
    var = parts[0].strip()
    level = parts[1].strip() if len(parts) > 1 else ""
    return var, level


def _lead_hours(value):
    if value is None:
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return int(value)
    total_seconds = getattr(value, "total_seconds", None)
    if callable(total_seconds):
        return int(total_seconds() // 3600)
    s = str(value).strip()
    m = re.match(r"^(\d+)", s)
    return int(m.group(1)) if m else None


def normalize_inventory(inv) -> list[dict]:
    """Accept a pandas DataFrame (Herbie .inventory()) or list[dict] (mock/JSON)."""
    try:
        import pandas as pd

        if isinstance(inv, pd.DataFrame):
            inv = inv.to_dict("records")
    except Exception:
        pass
    recs: list[dict] = []
    for row in inv or []:
        if not isinstance(row, dict):
            continue
        ss = str(row.get("search_string", "") or "")
        var, level = _split_search(ss)
        recs.append({
            "filename": str(row.get("filename", "") or ""),
            "search_string": ss,
            "var": var,
            "level": level or str(row.get("level", "") or ""),
            "start_of": str(row.get("start_of", "") or ""),
            "end_of": str(row.get("end_of", "") or ""),
            "lead_time_h": _lead_hours(
                row.get("lead_time") if row.get("lead_time") is not None
                else (row.get("lead_time_h") if row.get("lead_time_h") is not None
                      else row.get("fxx"))
            ),
        })
    return recs


# ------------------------------------------------------------------ checks

def _is_pres_level(level: str) -> bool:
    low = (level or "").lower()
    return any(tok in low for tok in _PRES_TOKENS)


def _channel_status(records: list[dict], var: str, expected_level: str) -> tuple[str, str]:
    """-> (status, detail); status in FOUND / MISSING / AMBIGUOUS.

    MISSING   variable entirely absent from the inventory
    AMBIGUOUS variable present but not under the expected level/naming
    FOUND     expected variable+level located
    """
    rows = [r for r in records if r["var"] == var]
    if not rows:
        return "MISSING", f"no GRIB messages with variable {var} in inventory"
    if expected_level == "pres":
        pres_rows = [r for r in rows if _is_pres_level(r["level"])]
        if pres_rows:
            levels = sorted({r["level"] for r in pres_rows})
            return "FOUND", "pressure levels present: " + ", ".join(levels)
        return ("AMBIGUOUS",
                f"{var} present but only at non-pressure levels: "
                f"{sorted({r['level'] for r in rows})}")
    exact = [r for r in rows if expected_level.lower() in (r["level"] or "").lower()]
    if exact:
        leads = sorted({r["lead_time_h"] for r in exact if r["lead_time_h"] is not None})
        return "FOUND", (f"{len(exact)} message(s) at level '{expected_level}'; "
                         f"leads(h): {leads if leads else 'n/a'}")
    return ("AMBIGUOUS",
            f"{var} present at levels {sorted({r['level'] for r in rows})} "
            f"but not '{expected_level}'")


def detect_grid(records: list[dict]) -> dict:
    text = " | ".join(r["filename"] for r in records)
    for token, res in _GRID_TOKENS:
        if token in text:
            return {
                "status": "FOUND",
                "resolution_deg": res,
                "evidence": f"filename token '{token}'",
                "detail": f"grid appears to be {res} degree (from filenames)",
            }
    return {
        "status": "AMBIGUOUS",
        "resolution_deg": None,
        "evidence": None,
        "detail": "no 0p25/0p50 token found in filenames; inspect the bucket layout manually",
    }


def lead_time_summary(records: list[dict], lead_days_max: int) -> dict:
    leads = sorted({r["lead_time_h"] for r in records if r["lead_time_h"] is not None})
    diffs = [b - a for a, b in zip(leads, leads[1:]) if b > a]
    step = min(diffs) if diffs else None
    required_h = int(lead_days_max) * 24
    covers = bool(leads) and max(leads) >= required_h
    return {
        "status": "FOUND" if leads else "MISSING",
        "observed_leads_hours": leads,
        "inferred_step_hours": step,
        "lead_days_max_required": int(lead_days_max),
        "covers_required_leads": covers,
        "detail": (f"max observed lead {max(leads)}h vs required {required_h}h "
                   f"({lead_days_max} days); inferred step {step}h "
                   f"(sample probe: set --lead-hours 0,3,6,...,120 for the full step)") if leads
                  else "no lead times parsed from inventory",
    }


def apcp_accumulation(records: list[dict]) -> dict:
    rows = [r for r in records if r["var"] == "APCP"]
    windows: set[tuple[int, int]] = set()
    for r in rows:
        m = _ACC_RE.search(r["search_string"])
        if not m and r["start_of"].isdigit() and r["end_of"].isdigit():
            windows.add((int(r["start_of"]), int(r["end_of"])))
        elif m:
            windows.add((int(m.group(1)), int(m.group(2))))
    if not windows:
        return {
            "status": "MISSING",
            "windows": [],
            "reset_interval_hours": None,
            "detail": "no APCP accumulation window could be parsed",
        }
    ordered = sorted(windows)
    has3 = any(e - s == 3 for s, e in windows)
    has6 = any(e - s == 6 for s, e in windows)
    if has3 and has6:
        status = "FOUND"
        reset = 3
        detail = ("3-h accumulation windows present alongside 6-h windows: derive 6-h "
                  "sums from consecutive 3-h windows (e.g. 0-3 + 3-6) or use the native "
                  "0-6 window; watch for accumulation resets at window boundaries")
    elif has6:
        status = "FOUND"
        reset = 6
        detail = "6-h accumulation windows only; no 3-h resets visible in the sample"
    elif has3:
        status = "FOUND"
        reset = 3
        detail = "3-h accumulation windows only"
    else:
        status = "AMBIGUOUS"
        reset = None
        detail = f"unusual window pattern: {ordered}"
    return {
        "status": status,
        "windows": [[s, e] for s, e in ordered],
        "reset_interval_hours": reset,
        "detail": detail,
    }


def analyze_dataset(records, cfg: dict, kind: str, date_iso, herbie_log: list,
                    discovery: dict | None = None) -> dict:
    channels = []
    for cid, label, (var, level) in CHANNELS:
        status, detail = _channel_status(records or [], var, level)
        channels.append({"channel": cid, "expected": label, "status": status, "detail": detail})
    flags = [c for c in channels if c["status"] in ("MISSING", "AMBIGUOUS")]
    return {
        "kind": kind,
        "requested_date": date_iso,
        "status": "ok" if records else "blocked",
        "n_messages": len(records or []),
        "channels": channels,
        "flags": flags,
        "grid": detect_grid(records or []),
        "lead_times": lead_time_summary(records or [], cfg["forecast"]["lead_days_max"]),
        "apcp_accumulation": apcp_accumulation(records or []),
        "herbie_attempts": herbie_log,
        "bucket_discovery": discovery or {},
    }


# ------------------------------------------------- direct S3 probe (fallback)

# Herbie's gefs_reforecast template has shipped bugs in some releases (e.g.
# herbie 2026.11.0 raises AttributeError: 'Herbie' object has no attribute
# 'variable_level'). The fallback below reads the SAME inventory metadata
# straight from the public NOAA buckets over HTTPS: bucket LIST + .grib2.idx
# text files only -- no bulk GRIB2 downloads.

_HTTP_HEADERS = {"User-Agent": "zero-wrf-typhoon-rain/week1 (inventory probe; urllib)"}

IDX_TARGET_VARS = ("ugrd_hgt", "vgrd_hgt", "tmp_2m", "ugrd_pres", "vgrd_pres",
                   "tmp_pres", "cape_sfc", "apcp_sfc")

_LEAD_RE = re.compile(r"(\d+)\s*hour")
_ACC_LINE_RE = re.compile(r"(\d+)-(\d+)\s*hour\s+acc")


def _http_get(url: str, timeout_s: int = 90) -> str:
    req = urllib.request.Request(url, headers=_HTTP_HEADERS)
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return resp.read().decode("utf-8", "replace")


def s3_list_keys(bucket: str, prefix: str, log: list, max_keys: int = 2000):
    """List object keys under prefix via the S3 v1 XML API (no auth needed)."""
    url = f"{bucket}/?prefix={urllib.parse.quote(prefix, safe='')}&max-keys={max_keys}"
    try:
        body = _http_get(url)
    except Exception as exc:
        log.append({"call": f"S3 list {bucket}/?prefix={prefix}",
                    "status": f"failed: {type(exc).__name__}: {exc}"})
        return None
    keys = re.findall(r"<Key>(.*?)</Key>", body)
    log.append({"call": f"S3 list {bucket}/?prefix={prefix}",
                "status": f"ok ({len(keys)} keys)"})
    return keys


def _parse_idx_line(line: str):
    """'1:0:d=2013110600:UGRD:10 m above ground:3 hour fcst:ENS=+1' ->
    (var, level, tail)."""
    parts = line.split(":")
    if len(parts) < 4 or not parts[0].isdigit():
        return None
    idx = next((i for i, p in enumerate(parts) if p.startswith("d=")), None)
    if idx is None or len(parts) <= idx + 2:
        return None
    rest = parts[idx + 1:]
    var = rest[0]
    level = rest[1]
    tail = ":".join(rest[2:]).split(":ENS=")[0]
    return var, level, tail


def parse_idx_text(text: str, grib_name: str) -> list[dict]:
    """Parse a .grib2.idx file into normalized inventory records."""
    recs: list[dict] = []
    for line in text.splitlines():
        parsed = _parse_idx_line(line)
        if parsed is None:
            continue
        var, level, tail = parsed
        acc = _ACC_LINE_RE.search(tail)
        if acc:
            ws, we = acc.group(1), acc.group(2)
            lead = int(we)
            ss = f":{var}:{level}:{ws}-{we} hour acc fcst"
        else:
            ws = we = ""
            m = _LEAD_RE.search(tail)
            lead = int(m.group(1)) if m else None
            ss = f":{var}:{level}:{tail}" if tail else f":{var}:{level}"
        recs.append({
            "filename": grib_name,
            "search_string": ss,
            "var": var,
            "level": level,
            "start_of": ws,
            "end_of": we,
            "lead_time_h": lead,
        })
    return recs


def _read_idx(bucket: str, key: str, log: list):
    url = f"{bucket}/{urllib.parse.quote(key)}"
    try:
        text = _http_get(url)
    except Exception as exc:
        log.append({"call": f"S3 GET {key}",
                    "status": f"failed: {type(exc).__name__}: {exc}"})
        return None
    recs = parse_idx_text(text, key[:-4])  # drop '.idx' -> grib file name
    log.append({"call": f"S3 GET {key}", "status": f"ok ({len(recs)} messages)"})
    return recs


def try_s3(date_iso: str, kind: str, log: list):
    """Probe NOAA GEFS buckets directly (LIST + idx only). Returns
    (records | None, error | None, discovery | None)."""
    try:
        dt = datetime.strptime(date_iso, "%Y-%m-%d")
    except ValueError:
        return None, f"bad date {date_iso!r} (expected YYYY-MM-DD)", None
    if kind == "reforecast":
        bucket = "https://noaa-gefs-retrospective.s3.amazonaws.com"
        prefix = f"GEFSv12/reforecast/{dt:%Y}/{dt:%Y%m%d%H}/p01/Days:1-10/"
        keys = s3_list_keys(bucket, prefix, log)
        if keys is None:
            return None, "S3 listing failed for the retrospective bucket", None
        date_tag = f"{dt:%Y%m%d%H}"
        available = sorted({
            k.rsplit("/", 1)[-1].split(f"_{date_tag}_")[0]
            for k in keys if not k.endswith(".idx") and f"_{date_tag}_" in k
        })
        records: list[dict] = []
        fetched: list[str] = []
        for key in keys:
            if not key.endswith(".idx"):
                continue
            vname = key.rsplit("/", 1)[-1].split(f"_{date_tag}_")[0]
            if vname not in IDX_TARGET_VARS:
                continue
            recs = _read_idx(bucket, key, log)
            if recs:
                records.extend(recs)
                fetched.append(vname)
        if not records:
            return None, "no target .idx files readable from the retrospective bucket", None
        return records, None, {
            "bucket": bucket,
            "prefix": prefix,
            "member_probed": "p01 (reforecast set is c00 + p01..p04 = 5 members)",
            "available_variables": available,
            "idx_files_probed": sorted(set(fetched)),
        }
    # operational archive
    bucket = "https://noaa-gefs-pds.s3.amazonaws.com"
    stem = f"gefs.{dt:%Y%m%d}/{dt:%H}/atmos/pgrb2ap5/gep01.t{dt:%H}z.pgrb2a.0p50."
    keys = s3_list_keys(bucket, stem, log)
    if keys is None:
        return None, "S3 listing failed for the operational bucket", None
    idx_keys = [k for k in keys if k.endswith(".idx")]

    def _lead_of(k):
        m = re.search(r"f(\d+)\.idx$", k)
        return int(m.group(1)) if m else -1

    picks: list[str] = []
    for target in (0, 24):
        if idx_keys:
            best = min(idx_keys, key=lambda k: abs(_lead_of(k) - target))
            if best not in picks:
                picks.append(best)
    records = []
    for key in picks:
        recs = _read_idx(bucket, key, log)
        if recs:
            records.extend(recs)
    if not records:
        return None, "no operational .idx files readable (cycle missing or purged?)", None
    return records, None, {
        "bucket": bucket,
        "prefix": f"gefs.{dt:%Y%m%d}/{dt:%H}/atmos/pgrb2ap5/",
        "member_probed": "gep01 (ops set is gec00 + gep01..gep30 + geavg/geens = 31 members)",
        "product": "pgrb2ap5 (0.5 deg); a pgrb2sp25 (0.25 deg) product directory also exists",
        "idx_files_probed": picks,
    }


# ------------------------------------------------------------ Herbie probe

def try_herbie(date_iso: str, kind: str, lead_hours: list[int], log: list):
    """Attempt Herbie inventory reads. Returns (records | None, error | None).

    Every attempted constructor call is appended to ``log`` so the report can
    show exact reproducer commands even when everything fails.
    """
    try:
        import herbie
        from herbie import Herbie
    except Exception as exc:
        return None, f"herbie import failed: {exc!r} (install with: pip install herbie-data)"
    version = getattr(herbie, "__version__", "unknown")
    records = None
    errors: list[str] = []
    for lead_h in lead_hours:
        if kind == "reforecast":
            kwargs_list = [
                # herbie >= 2024 names the model 'gefs_reforecast'; older
                # releases used 'gefsreforecast' -- try both, record both.
                {"date": date_iso, "model": "gefs_reforecast", "member": 1,
                 "lead_time": f"{lead_h}h"},
                {"date": date_iso, "model": "gefsreforecast", "member": 1,
                 "lead_time": f"{lead_h}h"},
            ]
        else:
            kwargs_list = [
                {"date": f"{date_iso} 00:00", "model": "gefs", "member": 1,
                 "lead_time": f"{lead_h}h"},
                {"date": f"{date_iso} 00:00", "model": "gefs", "member": 1, "fxx": lead_h},
            ]
        got = False
        for kwargs in kwargs_list:
            call = "Herbie(" + ", ".join(f"{k}={v!r}" for k, v in kwargs.items()) + ")"
            try:
                h = Herbie(**kwargs)
                inv = h.inventory()  # .idx text only; no bulk GRIB download
                recs = normalize_inventory(inv)
                log.append({"call": call, "status": f"ok ({len(recs)} messages)",
                            "herbie_version": version})
                records = recs if records is None else records + recs
                got = True
                break
            except Exception as exc:
                log.append({"call": call,
                            "status": f"failed: {type(exc).__name__}: {exc}",
                            "herbie_version": version})
                errors.append(f"{call} -> {type(exc).__name__}: {exc}")
        if not got:
            break  # one failed lead is enough evidence; do not hammer the bucket
    if records is None:
        return None, ("; ".join(errors[-3:])) or "unknown Herbie failure"
    return records, None


# ----------------------------------------------------------------- reports

def reproducer_commands(cfg: dict, reforecast_date: str, ops_date: str,
                        lead_hours: list[int]) -> list[str]:
    leads = ",".join(str(x) for x in lead_hours)
    bucket = cfg["forecast"]["s3_retrospective"]
    try:
        from datetime import datetime as _dt

        rd = _dt.strptime(reforecast_date, "%Y-%m-%d")
        ref_prefix = f"GEFSv12/reforecast/{rd:%Y}/{rd:%Y%m%d%H}/p01/Days:1-10/"
        od = _dt.strptime(ops_date, "%Y-%m-%d")
        ops_prefix = f"gefs.{od:%Y%m%d}/{od:%H}/atmos/pgrb2ap5/"
    except ValueError:
        ref_prefix = "GEFSv12/reforecast/<YYYY>/<YYYYMMDDHH>/p01/Days:1-10/"
        ops_prefix = "gefs.<YYYYMMDD>/<HH>/atmos/pgrb2ap5/"
    return [
        f"python -m src.inventory.probe_gefsv12 --config config.yaml "
        f"--reforecast-date {reforecast_date} --lead-hours {leads}",
        f"python -m src.inventory.probe_gefsv12 --config config.yaml "
        f"--reforecast-date {reforecast_date} --ops-date {ops_date} --lead-hours {leads}",
        f"# retrospective bucket discovery (read-only; expected {bucket}):",
        f"aws s3 ls \"s3://noaa-gefs-retrospective/{ref_prefix}\" --no-sign-request",
        "# operational archive discovery (pgrb2ap5 = 0.5 deg):",
        f"aws s3 ls \"s3://noaa-gefs-pds/{ops_prefix}\" --no-sign-request",
        "# docs: https://herbie.readthedocs.io (adjust Herbie kwargs to your version)",
    ]


def _flag_lines(dataset: dict) -> list[str]:
    out = []
    for ch in dataset.get("flags", []) or []:
        out.append(f"- [{ch['status']}] {ch['channel']}: {ch['detail']}")
    if dataset.get("status") == "blocked":
        out.append("- [BLOCKED] dataset could not be probed (see attempts/errors below)")
    if not out:
        out.append("- (none)")
    return out


def render_md(result: dict) -> str:
    c = result["checklist_summary"]
    L: list[str] = []
    L.append("# GEFSv12 Inventory Probe (Week 1)")
    L.append("")
    L.append(f"- Generated: {result['generated_utc']}")
    L.append(f"- Mode: **{result['mode']}**"
             + (f" (mock fixture: `{result['mock_inventory']}`)" if result.get("mock_inventory") else ""))
    L.append(f"- Channel flags: FOUND {c['found']} | MISSING {c['missing']} | AMBIGUOUS {c['ambiguous']}")
    if result.get("note"):
        L.append(f"- Note: {result['note']}")
    L.append("")
    for key, title in (("reforecast", "Reforecast (GEFSv12, sample init)"),
                       ("ops", "Operational 00 UTC (stress test)")):
        d = result.get(key) or {}
        L.append(f"## {title}")
        L.append("")
        if d.get("status") == "not-requested":
            L.append("Not requested (pass `--ops-date YYYY-MM-DD`).")
            L.append("")
            continue
        L.append(f"- Status: **{d['status']}** | messages parsed: {d.get('n_messages', 0)}")
        L.append("")
        L.append("| channel | expected | status | detail |")
        L.append("|---|---|---|---|")
        for ch in d.get("channels", []):
            L.append(f"| {ch['channel']} | {ch['expected']} | **{ch['status']}** | {ch['detail']} |")
        L.append("")
        L.append("### Explicit flags")
        L.append("")
        for line in _flag_lines(d):
            L.append(line)
        L.append("")
        g = d.get("grid") or {}
        L.append("### Grid resolution")
        L.append("")
        L.append(f"- status: **{g.get('status')}** | {g.get('detail')}")
        if g.get("evidence"):
            L.append(f"- evidence: {g['evidence']}")
        lt = d.get("lead_times") or {}
        L.append("")
        L.append("### Lead times")
        L.append("")
        L.append(f"- status: **{lt.get('status')}** | observed leads (h): {lt.get('observed_leads_hours')}")
        L.append(f"- inferred step: {lt.get('inferred_step_hours')}h | covers {lt.get('lead_days_max_required')}-day requirement: {lt.get('covers_required_leads')}")
        L.append(f"- {lt.get('detail')}")
        ac = d.get("apcp_accumulation") or {}
        L.append("")
        L.append("### APCP accumulation")
        L.append("")
        L.append(f"- status: **{ac.get('status')}** | windows: {ac.get('windows')} | reset interval: {ac.get('reset_interval_hours')}h")
        L.append(f"- {ac.get('detail')}")
        att = d.get("herbie_attempts") or []
        L.append("")
        L.append("### Herbie attempts / errors")
        L.append("")
        if att:
            for a in att:
                L.append(f"- `{a['call']}` -> {a['status']}")
        else:
            L.append("- (no live Herbie attempts were made)")
        bd = d.get("bucket_discovery") or {}
        if bd:
            L.append("")
            L.append("### Bucket discovery (direct S3 probe)")
            L.append("")
            L.append(f"- bucket: `{bd.get('bucket')}`")
            L.append(f"- prefix: `{bd.get('prefix')}`")
            L.append(f"- member probed: {bd.get('member_probed')}")
            if bd.get("product"):
                L.append(f"- product: {bd['product']}")
            av = bd.get("available_variables")
            if av:
                L.append(f"- available variable_level files ({len(av)}): {', '.join(av)}")
            if bd.get("idx_files_probed"):
                L.append(f"- .idx files probed: {', '.join(bd['idx_files_probed'])}")
        L.append("")
    L.append("## Reproducer commands (network-enabled target machine)")
    L.append("")
    for cmd in result.get("reproducer", []):
        L.append(f"    {cmd}")
    L.append("")
    return "\n".join(L)


def flag_counts(result: dict) -> dict:
    c = {"found": 0, "missing": 0, "ambiguous": 0}
    for key in ("reforecast", "ops"):
        d = result.get(key) or {}
        for ch in d.get("channels", []) or []:
            c[{"FOUND": "found", "MISSING": "missing", "AMBIGUOUS": "ambiguous"}[ch["status"]]] += 1
    return c


def write_reports(out_dir: Path, result: dict) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "gefsv12_inventory.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8")
    (out_dir / "gefsv12_inventory.md").write_text(render_md(result), encoding="utf-8")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m src.inventory.probe_gefsv12",
        description="Probe GEFSv12 inventory metadata (idx only, no bulk downloads).",
    )
    ap.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    ap.add_argument("--reforecast-date", default=DEFAULT_REFORCAST_DATE,
                    help="YYYY-MM-DD reforecast init to probe")
    ap.add_argument("--ops-date", default=None, help="optional YYYY-MM-DD 00 UTC ops probe")
    ap.add_argument("--lead-hours", default=",".join(str(x) for x in DEFAULT_LEAD_HOURS),
                    help="comma-separated lead hours to sample (default 0,24)")
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--mock-inventory", default=None,
                    help="JSON inventory snapshot for offline/CI runs")
    ap.add_argument("--strict", action="store_true",
                    help="exit 1 if any channel is MISSING/AMBIGUOUS")
    args = ap.parse_args(argv)
    try:
        cfg = load_config(args.config)
    except Exception as exc:
        print(f"ERROR: config load failed: {exc}")
        return 2
    lead_hours = [int(x) for x in str(args.lead_hours).split(",") if x.strip() != ""]
    out_dir = Path(args.out_dir)

    reforecast_records, ref_log, ops_records, ops_log = None, [], None, []
    ref_discovery, ops_discovery = None, None
    if args.mock_inventory:
        mode = "mock"
        payload = json.loads(Path(args.mock_inventory).read_text(encoding="utf-8"))
        rows = payload["rows"] if isinstance(payload, dict) and "rows" in payload else payload
        reforecast_records = normalize_inventory(rows)
    else:
        mode = "herbie"
        reforecast_records, err = try_herbie(args.reforecast_date, "reforecast", lead_hours, ref_log)
        ref_discovery = None
        if err:
            ref_log.append({"call": "probe-reforecast", "status": f"herbie blocked: {err}"})
        if reforecast_records is None:
            # Herbie path failed (template bug, network, layout change):
            # fall back to reading the buckets directly (LIST + idx only).
            reforecast_records, err, ref_discovery = try_s3(args.reforecast_date, "reforecast", ref_log)
            if reforecast_records is not None:
                mode = "s3-direct"
            elif err:
                ref_log.append({"call": "probe-reforecast-s3", "status": f"blocked: {err}"})
        if args.ops_date:
            ops_records, herr = try_herbie(args.ops_date, "ops", lead_hours, ops_log)
            ops_discovery = None
            if herr:
                ops_log.append({"call": "probe-ops", "status": f"herbie blocked: {herr}"})
            if ops_records is None:
                ops_records, serr, ops_discovery = try_s3(args.ops_date, "ops", ops_log)
                if ops_records is not None and mode != "herbie":
                    mode = "s3-direct"
                elif serr:
                    ops_log.append({"call": "probe-ops-s3", "status": f"blocked: {serr}"})

    result = {
        "generated_utc": utc_now_iso(),
        "mode": mode,
        "mock_inventory": str(args.mock_inventory) if args.mock_inventory else None,
        "reforecast": analyze_dataset(reforecast_records, cfg, "reforecast",
                                      args.reforecast_date, ref_log, ref_discovery),
        "ops": (analyze_dataset(ops_records, cfg, "ops", args.ops_date, ops_log,
                                ops_discovery if args.ops_date else None)
                if args.ops_date else {"status": "not-requested"}),
        "reproducer": reproducer_commands(cfg, args.reforecast_date,
                                          args.ops_date or "<YYYY-MM-DD>", lead_hours),
    }
    if args.ops_date and args.mock_inventory:
        result["ops"] = analyze_dataset(reforecast_records, cfg, "ops", args.ops_date, ops_log)
        result["ops"]["detail_note"] = "ops analyzed against the same mock snapshot (offline mode)"
    result["checklist_summary"] = flag_counts(result)
    if mode == "mock":
        result["note"] = ("mock inventory snapshot: validates schema-checking logic offline; "
                          "not evidence about the real archive")
    elif mode == "s3-direct":
        result["note"] = ("Herbie path failed (see attempts; e.g. upstream template bug in some "
                          "herbie releases) -- inventory metadata was read directly from the "
                          "NOAA S3 buckets over HTTPS (bucket LIST + .grib2.idx text only, "
                          "no bulk GRIB2 downloads).")
    elif result["reforecast"]["status"] != "ok":
        result["mode"] = "blocked"

    write_reports(out_dir, result)
    c = result["checklist_summary"]
    print(f"[probe] wrote {out_dir / 'gefsv12_inventory.json'} and .md "
          f"(mode={result['mode']}, FOUND={c['found']} MISSING={c['missing']} AMBIGUOUS={c['ambiguous']})")
    if args.strict and (c["missing"] or c["ambiguous"]):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
