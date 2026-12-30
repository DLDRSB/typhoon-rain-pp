"""Shared GEFSv12 cloud I/O machinery (Weeks 2-4).

Single source of truth for: direct-S3 opener (Windows proxy stall workaround),
.idx parsing, message selection (incl. APCP accumulation windows and the two
CAPE level namings), byte-range reads with thread-safe temp staging, GRIB
decoding/cropping, bucket key layouts, member lists, the missing-file log, and
the synthetic GSMaP fixture.

Used by the Week 2 smoke test and the Weeks 3-4 bulk extractor; the smoke
module re-exports these names for backward compatibility.
"""

from __future__ import annotations

import csv
import hashlib
import os
import re
import threading
import time
import urllib.error
import urllib.request
import uuid
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from src.common.config import utc_now_iso

USER_AGENT = "zero-wrf-typhoon-rain/pipeline (direct-S3; urllib)"
REF_BUCKET = "https://noaa-gefs-retrospective.s3.amazonaws.com"
OPS_BUCKET = "https://noaa-gefs-pds.s3.amazonaws.com"

# reforecast bucket: one file per variable covering Days:1-10
REF_VAR_FILES = {
    "u10": ("ugrd_hgt", "UGRD", "10 m above ground"),
    "v10": ("vgrd_hgt", "VGRD", "10 m above ground"),
    "tmp2m": ("tmp_2m", "TMP", "2 m above ground"),
    "cape": ("cape_sfc", "CAPE", "surface"),
    "apcp": ("apcp_sfc", "APCP", None),  # accumulation-window based
}
# operational bucket: one file per lead; CAPE level differs from reforecast
OPS_CAPE_LEVELS = ("surface", "180-0 mb above ground")
CAPE_NORMALIZATION = {  # level string -> canonical channel note (explicit)
    "surface": "cape_surface (reforecast naming)",
    "180-0 mb above ground": "cape_180_0_above_ground (operational naming)",
}
MISSING_CSV_COLUMNS = ["storm_sid", "storm_name", "dataset", "requested", "reason", "detected_utc"]

_ACC_RE = re.compile(r"(\d+)-(\d+)\s*hour\s+acc")
_LEAD_RE = re.compile(r"(\d+)\s*hour")

# Build ONE opener up front: per-call proxy auto-detection on Windows costs
# ~45 s to first byte on every request (measured 2026-12-30); a direct opener
# with an empty ProxyHandler drops a 1.6 MB range read to ~3.5 s. Set
# TYPHOON_S3_USE_PROXY=1 on networks that require the system proxy.
_OPENER = (urllib.request.build_opener()
           if os.environ.get("TYPHOON_S3_USE_PROXY", "") == "1"
           else urllib.request.build_opener(urllib.request.ProxyHandler({})))


# ------------------------------------------------------------------- HTTP

def http_get(url: str, rng: str | None = None, timeout: int = 120, attempts: int = 2) -> tuple[int, bytes]:
    last = None
    for _ in range(attempts):
        try:
            headers = {"User-Agent": USER_AGENT}
            if rng:
                headers["Range"] = rng
            req = urllib.request.Request(url, headers=headers)
            with _OPENER.open(req, timeout=timeout) as resp:
                return resp.status, resp.read()
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(1.0)
    raise last  # type: ignore[misc]


def http_size(url: str, timeout: int = 120) -> int:
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": USER_AGENT})
    with _OPENER.open(req, timeout=timeout) as resp:
        return int(resp.headers["Content-Length"])


# ------------------------------------------------------------- disk guard

def free_gb(path) -> float:
    import shutil

    return shutil.disk_usage(str(path)).free / 1e9


def check_disk_floor(path, min_free_gb: float, label: str = "") -> float:
    """Fail fast when the scratch/output volume drops below the safety floor."""
    free = free_gb(path)
    if free < float(min_free_gb):
        raise RuntimeError(
            f"DISK FLOOR EXCEEDED: {free:.1f} GB free < {min_free_gb} GB required "
            f"at {path} {label}. Free space or lower --min-free-gb before continuing.")
    return free


# --------------------------------------------------------------- missing log

class MissingLog:
    """Append-only missing-key/gap log with a fixed schema (CSV).

    ``mode="write"`` truncates (single-run semantics); ``mode="append"`` keeps
    prior rows and de-duplicates on (storm_sid, requested, reason) so resumed
    bulk runs never double-log the same gap.
    """

    def __init__(self, path: Path, mode: str = "write", dedupe: bool | None = None):
        self.path = Path(path)
        self.rows: list[dict] = []
        self._lock = threading.Lock()
        self._seen: set[tuple] = set()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if mode == "append" and self.path.exists():
            with open(self.path, newline="", encoding="utf-8") as fh:
                for row in csv.DictReader(fh):
                    self.rows.append(row)
                    self._seen.add((row.get("storm_sid"), row.get("requested"), row.get("reason")))
        elif mode == "write" or not self.path.exists():
            with open(self.path, "w", encoding="utf-8", newline="") as fh:
                csv.DictWriter(fh, fieldnames=MISSING_CSV_COLUMNS).writeheader()
        self._dedupe = bool(dedupe) if dedupe is not None else (mode == "append")

    def add(self, storm_sid: str, storm_name: str, dataset: str, requested: str, reason: str):
        key = (storm_sid, requested, reason)
        with self._lock:
            if self._dedupe and key in self._seen:
                return
            self._seen.add(key)
            row = {
                "storm_sid": storm_sid,
                "storm_name": storm_name,
                "dataset": dataset,
                "requested": requested,
                "reason": reason,
                "detected_utc": utc_now_iso(),
            }
            self.rows.append(row)
            with open(self.path, "a", encoding="utf-8", newline="") as fh:
                csv.DictWriter(fh, fieldnames=MISSING_CSV_COLUMNS).writerow(row)

    @property
    def n(self) -> int:
        return len(self.rows)


# --------------------------------------------------------------- idx parsing

def parse_idx(text: bytes | str) -> list[dict]:
    """Parse a .grib2.idx file into message records."""
    if isinstance(text, bytes):
        text = text.decode("utf-8", "replace")
    msgs = []
    for line in text.splitlines():
        parts = line.split(":")
        if len(parts) < 4 or not parts[0].isdigit():
            continue
        i = next((k for k, p in enumerate(parts) if p.startswith("d=")), None)
        if i is None or len(parts) <= i + 2:
            continue
        var, level, tail = parts[i + 1], parts[i + 2], ":".join(parts[i + 3:]).split(":ENS=")[0]
        rec = {"msg_no": int(parts[0]), "offset": int(parts[1]),
               "var": var, "level": level, "tail": tail, "lead": None, "window": None}
        m_acc = _ACC_RE.search(tail)
        if m_acc:
            rec["window"] = (int(m_acc.group(1)), int(m_acc.group(2)))
            rec["lead"] = int(m_acc.group(2))
        else:
            m_lead = _LEAD_RE.search(tail)
            if m_lead:
                rec["lead"] = int(m_lead.group(1))
        msgs.append(rec)
    return msgs


def select_reforecast_message(msgs: list[dict], var: str, level: str | None, lead: int):
    """Pick the reforecast message for (var, level, lead).

    APCP prefers the 6-h window ending at the lead, then the 3-h window.
    """
    if level is None:  # APCP-style accumulation selection
        cands = [m for m in msgs if m["var"] == var and m["window"] and m["window"][1] == lead]
        for want in (6, 3):
            exact = [m for m in cands if m["window"][1] - m["window"][0] == want]
            if exact:
                return exact[0], None
        earlier = [m for m in msgs if m["var"] == var and m["window"]
                   and m["window"][1] <= lead and lead - m["window"][1] <= 6]
        if earlier:
            best = max(earlier, key=lambda m: m["window"][1])
            return best, f"no window ends at lead {lead}; nearest ends at {best['window'][1]}"
        return None, f"no APCP window found near lead {lead}"
    for m in msgs:
        if m["var"] == var and m["level"] == level and m["lead"] == lead:
            return m, None
    return None, f"no {var} at level {level!r} for lead {lead}h"


def select_ops_message(msgs: list[dict], var: str, cape_levels: tuple[str, ...], lead: int):
    """Pick the per-lead ops message. CAPE accepts both level namings."""
    if var == "CAPE":
        for lvl in cape_levels:
            for m in msgs:
                if m["var"] == var and m["level"] == lvl:
                    return m, None
        return None, f"no CAPE at levels {cape_levels}"
    lvl = {"UGRD": "10 m above ground", "VGRD": "10 m above ground",
           "TMP": "2 m above ground"}.get(var)
    cands = [m for m in msgs if m["var"] == var and (lvl is None or m["level"] == lvl)]
    if var == "APCP":
        for want in (6, 3):
            exact = [m for m in cands if m["window"] and m["window"][1] == lead
                     and m["window"][1] - m["window"][0] == want]
            if exact:
                return exact[0], None
        earlier = [m for m in cands if m["window"] and m["window"][1] <= lead]
        if earlier:
            best = max(earlier, key=lambda m: m["window"][1])
            return best, f"no APCP window ends at lead {lead}; nearest ends at {best['window'][1]}"
        return None, f"no APCP window near lead {lead}"
    if cands:
        return cands[0], None
    return None, f"no {var} message in ops file"


# ------------------------------------------------------------ decode + read

class GribDecoder:
    """Decode a GRIB2 message (bytes) into a cropped 2-D field + grid metadata."""

    def __init__(self, dom: dict):
        self.dom = dom
        self.grid_confirmations: list[dict] = []

    def decode(self, blob: bytes) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
        import eccodes as ec

        gid = ec.codes_new_from_message(blob)
        try:
            ni, nj = int(ec.codes_get(gid, "Ni")), int(ec.codes_get(gid, "Nj"))
            la1 = float(ec.codes_get(gid, "latitudeOfFirstGridPointInDegrees"))
            lo1 = float(ec.codes_get(gid, "longitudeOfFirstGridPointInDegrees"))
            la2 = float(ec.codes_get(gid, "latitudeOfLastGridPointInDegrees"))
            lo2 = float(ec.codes_get(gid, "longitudeOfLastGridPointInDegrees"))
            di = float(ec.codes_get(gid, "DiInDegrees"))
            dj = float(ec.codes_get(gid, "DjInDegrees"))
            grid_type = str(ec.codes_get(gid, "gridType"))
            vals = np.asarray(ec.codes_get_values(gid), dtype=np.float32).reshape(nj, ni)
        finally:
            ec.codes_release(gid)
        if la1 < la2 or lo1 > lo2:  # GEFS scans N->S, W->E; anything else unsupported
            raise ValueError(f"unsupported scan order: first=({la1},{lo1}) last=({la2},{lo2})")
        lats = np.linspace(la1, la2, nj)
        lons = np.linspace(lo1, lo2, ni) % 360.0
        res = (di + dj) / 2.0
        gmeta = {"grid_type": grid_type, "ni": ni, "nj": nj,
                 "resolution_deg": round(res, 4),
                 "confirmed": abs(res - 0.5) < 1e-6 or abs(res - 0.25) < 1e-6}
        lat_m = (lats >= self.dom["lat_min"]) & (lats <= self.dom["lat_max"])
        lon_m = (lons >= self.dom["lon_min"]) & (lons <= self.dom["lon_max"])
        sub = vals[np.ix_(lat_m, lon_m)]
        return sub, lats[lat_m], lons[lon_m], gmeta


class ByteRangeReader:
    """idx-guided HTTP byte-range reads; per-message temp staging, deleted
    immediately after decode. Thread-safe: unique temp names, per-message
    unlink only (global sweeps happen at init and close, never per message)."""

    def __init__(self, tmp_root: Path, missing: MissingLog):
        self.tmp_root = Path(tmp_root)
        self.tmp_root.mkdir(parents=True, exist_ok=True)
        for stale in self.tmp_root.glob("*.grib2"):  # sweep leftovers of killed runs
            stale.unlink(missing_ok=True)
        self.missing = missing
        self.idx_cache: dict[str, list[dict]] = {}
        self._idx_lock = threading.Lock()
        self.bytes_read = 0
        self.n_reads = 0

    def idx_of(self, url: str) -> list[dict]:
        with self._idx_lock:
            if url not in self.idx_cache:
                status, body = http_get(url)
                if status != 200:
                    raise RuntimeError(f"idx fetch failed ({status})")
                self.idx_cache[url] = parse_idx(body)
            return self.idx_cache[url]

    def fetch_message(self, url: str, offset: int, length: int):
        rng = f"bytes={offset}-{offset + length - 1}"
        status, blob = http_get(url, rng=rng)
        self.bytes_read += len(blob)
        self.n_reads += 1
        if len(blob) != length:
            raise RuntimeError(f"range read short: {len(blob)} != {length}")
        h = hashlib.sha1(f"{url}:{offset}".encode()).hexdigest()[:16]
        tmp = self.tmp_root / f"{h}.{uuid.uuid4().hex[:8]}.grib2"
        tmp.write_bytes(blob)  # stage the global message bytes
        return tmp

    @staticmethod
    def _unlink_with_retry(path: Path, attempts: int = 5, delay: float = 0.2):
        """Windows AV/indexer can hold a freshly-written file briefly."""
        for i in range(attempts):
            try:
                path.unlink(missing_ok=True)
                return
            except PermissionError:
                if i == attempts - 1:
                    return  # swept later by close()
                time.sleep(delay)

    def read_and_decode(self, url: str, offset: int, length: int,
                        decoder: GribDecoder, storm: dict, dataset: str):
        tmp = self.fetch_message(url, offset, length)
        try:
            return decoder.decode(tmp.read_bytes())
        finally:
            # per-message cleanup ONLY -- never glob-sweep here: with a thread
            # pool, a sweep would delete OTHER threads' in-flight temp files
            # (WinError 32/5). Global sweeps happen at init and close().
            self._unlink_with_retry(tmp)

    def close(self):
        for leftover in self.tmp_root.glob("*.grib2"):
            leftover.unlink(missing_ok=True)
        try:
            self.tmp_root.rmdir()
        except OSError:
            pass


# ----------------------------------------------------------- bucket layouts

def member_list(era: str, n_members: int) -> list[str]:
    if era == "reforecast":
        return ["c00", "p01", "p02", "p03", "p04"][:max(1, n_members)]
    return ["gec00"] + [f"gep{i:02d}" for i in range(1, 31)][:max(0, n_members - 1)]


def ref_file_key(var_file: str, date_tag: str, member: str) -> str:
    return f"GEFSv12/reforecast/{date_tag[:4]}/{date_tag}/{member}/Days:1-10/{var_file}_{date_tag}_{member}.grib2"


def ops_file_key(member: str, date_tag: str, lead: int) -> str:
    hh = date_tag[8:10]
    return (f"gefs.{date_tag[:8]}/{hh}/atmos/pgrb2ap5/"
            f"{member}.t{hh}z.pgrb2a.0p50.f{lead:03d}")


# ------------------------------------------------- synthetic GSMaP fixture

def synthetic_gsmap(storm: dict, lats: np.ndarray, lons: np.ndarray,
                    lead_max_h: int = 132, step_deg: float = 0.1):
    """Deterministic synthetic GSMaP v8 stand-in (fixture; real data blocked).

    A westward-moving rain cell seeded from the storm peak intensity on the
    domain grid. Clearly labelled in metadata; real GSMaP requires JAX
    G-Portal auth (commands in the preflight/preflight reports).
    """
    yy, xx = np.meshgrid(lats, lons, indexing="ij")
    rng = np.random.default_rng(abs(hash(storm["sid"])) % (2 ** 32))
    peak = datetime.fromisoformat(storm["peak_time"])
    c0_lat, c0_lon = float(storm["peak_lat"]), float(storm["peak_lon"])
    amp = float(np.clip(storm["peak_kmh"] / 6.0, 8.0, 55.0))
    hours, fields = [], []
    for h in range(1, lead_max_h + 1):
        clat = c0_lat + 0.05 * np.sin(h / 9.0)
        clon = c0_lon - 0.22 * h  # westward track
        d2 = ((yy - clat) / 2.2) ** 2 + ((xx - clon) / 2.6) ** 2
        f = np.clip(amp * np.exp(-1.4 * d2) + rng.gamma(2.0, 0.8, yy.shape) * 0.3,
                    0.0, 200.0).astype(np.float32)
        hours.append(peak.replace(tzinfo=None) + timedelta(hours=h - 24))
        fields.append(f)
    fields = np.stack(fields)

    def accum(window: int):
        rows = []
        for end_h in range(window, lead_max_h + 1, window):
            rows.append(fields[end_h - window:end_h].sum(axis=0))
        return np.stack(rows) if rows else np.full((0,) + yy.shape, np.nan, np.float32)

    return {
        "mode": "synthetic",
        "note": ("SYNTHETIC GSMaP v8 stand-in (deterministic fixture). Real GSMaP v8 "
                 "requires JAX G-Portal auth; see reports/week3_4_preflight.md."),
        "hours": hours, "hourly": fields,
        "accum3": accum(3), "accum6": accum(6),
        "accum3_by_lead": {h: h // 3 - 1 for h in range(3, lead_max_h + 1, 3)},
        "accum6_by_lead": {h: h // 6 - 1 for h in range(6, lead_max_h + 1, 6)},
    }


def accum_rows(gsmap: dict, window: int, leads: list[int]) -> tuple[list[int], list[np.ndarray]]:
    """Row indices + arrays for the configured windows aligned to GEFS leads."""
    key = "accum6_by_lead" if window == 6 else "accum3_by_lead"
    arr = gsmap[f"accum{window}"]
    idxs = [gsmap[key][l] for l in leads if l in gsmap[key] and gsmap[key][l] < len(arr)]
    return idxs, [arr[i] for i in idxs]
