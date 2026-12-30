"""Fetch IBTrACS v04r01 with caching, mirrors, and a manifest.

Week 1 scope: storm metadata only (WP basin preferred, ALL CSV fallback
covering 2000-2026). No bulk GRIB2/Zarr downloads happen here.

Usage::

    python -m src.splits.fetch_ibtracs --config config.yaml
    python -m src.splits.fetch_ibtracs --config config.yaml --force
    python -m src.splits.fetch_ibtracs --config config.yaml --dry-run
    python -m src.splits.fetch_ibtracs --offline-fixture tests/fixtures/ibtracs_sample.csv

Behavior:
- Tries configured primary URL(s), then fallback mirrors (ibtracs.* in config).
- Streams to a temp file, promotes atomically (rename), computes SHA-256.
- Writes ``manifest.json`` (source URL, HTTP status, fetch UTC timestamp, byte
  count, fallback/availability notes) plus ``checksums.txt``.
- Caches: when the manifest lists checksum-valid files, re-download is skipped
  unless ``--force``.
- ``--offline-fixture PATH`` stages a local file as if downloaded (tests and
  air-gapped machines; no network access is exercised).
- ``--dry-run`` prints the plan (candidates, cache state) and writes nothing.

Exit codes: 0 success (download / fixture / cache hit / dry-run);
1 all candidates failed (failure manifest still written for forensics);
2 config or usage error.
"""

from __future__ import annotations

import argparse
import json
import shutil
import socket
import sys
import urllib.error
import urllib.request
from pathlib import Path

from src.common.config import DEFAULT_CONFIG_PATH, ROOT, load_config, sha256_file, utc_now_iso

CHUNK = 1 << 20
USER_AGENT = "zero-wrf-typhoon-rain/week1 (research pipeline; urllib)"
DEFAULT_TIMEOUT_S = 90
MAGIC = b"SID,"  # every IBTrACS list CSV starts with this header


def candidate_urls(cfg: dict) -> list[dict]:
    ib = cfg.get("ibtracs") or {}
    out = [{"url": u, "role": "primary"} for u in (ib.get("primary_urls") or [])]
    out += [{"url": u, "role": "fallback"} for u in (ib.get("fallback_urls") or [])]
    return out


def looks_like_ibtracs(path: Path) -> bool:
    try:
        with open(path, "rb") as fh:
            return fh.read(len(MAGIC)) == MAGIC
    except OSError:
        return False


def download(url: str, dest: Path, timeout_s: int = DEFAULT_TIMEOUT_S) -> dict:
    """Stream ``url`` into ``dest`` (a temp file). Never raises; returns a record."""
    rec: dict = {"url": url, "status": None, "bytes": 0, "error": None, "notes": []}
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            rec["status"] = getattr(resp, "status", None) or "local"
            headers = getattr(resp, "headers", None)
            cl = headers.get("Content-Length") if headers is not None else None
            if cl and str(cl).isdigit():
                rec["content_length"] = int(cl)
            with open(dest, "wb") as fh:
                while True:
                    chunk = resp.read(CHUNK)
                    if not chunk:
                        break
                    fh.write(chunk)
                    rec["bytes"] += len(chunk)
    except urllib.error.HTTPError as exc:
        rec["status"] = exc.code
        rec["error"] = f"HTTPError {exc.code} {exc.reason}"
        rec["notes"].append(
            "NCEI/CDN migrations sometimes serve 403/404; treated as candidate failure."
        )
        return rec
    except socket.timeout:
        rec["error"] = f"socket timeout after {timeout_s}s"
        return rec
    except urllib.error.URLError as exc:
        rec["error"] = f"URLError: {getattr(exc, 'reason', exc)}"
        return rec
    except OSError as exc:
        rec["error"] = f"OSError: {exc}"
        return rec
    if rec["bytes"] == 0:
        rec["error"] = "empty body (0 bytes)"
        return rec
    if not looks_like_ibtracs(dest):
        rec["error"] = "body does not start with 'SID,' (HTML error page or wrong file?)"
        rec["notes"].append("Endpoint returned 2xx but not an IBTrACS CSV.")
        return rec
    return rec


def _atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def write_manifest(out_dir: Path, dataset: str, version: str, files: list[dict],
                   notes: list[str], status: str) -> dict:
    manifest = {
        "dataset": dataset,
        "ibtracs_version": version,
        "status": status,
        "fetched_utc": utc_now_iso(),
        "files": files,
        "availability_notes": notes,
    }
    _atomic_write_text(out_dir / "manifest.json", json.dumps(manifest, indent=2) + "\n")
    lines = [f"{e['sha256']}  {e['filename']}" for e in files if e.get("sha256")]
    _atomic_write_text(out_dir / "checksums.txt", "".join(line + "\n" for line in lines))
    return manifest


def load_manifest(out_dir: Path) -> dict | None:
    p = out_dir / "manifest.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def cache_hit(manifest: dict | None, out_dir: Path) -> dict | None:
    """Return the first manifest entry when every listed file is checksum-valid."""
    if not manifest or manifest.get("status") != "ok":
        return None
    files = manifest.get("files") or []
    if not files:
        return None
    for entry in files:
        f = out_dir / entry["filename"]
        if not f.exists() or sha256_file(f) != entry.get("sha256"):
            return None
    return files[0]


def run_fetch(cfg: dict, out_dir, force: bool = False, offline_fixture: str | None = None,
              dry_run: bool = False, timeout_s: int = DEFAULT_TIMEOUT_S) -> int:
    out_dir = Path(out_dir)
    ib = cfg.get("ibtracs") or {}
    dataset = "ibtracs_" + str(ib.get("version", "v04r01"))
    out_dir.mkdir(parents=True, exist_ok=True)
    cands = candidate_urls(cfg)

    if dry_run:
        print("DRY-RUN: no files will be written")
        print(f"out-dir: {out_dir}")
        if offline_fixture:
            print(f"fixture: {offline_fixture}")
        print(f"candidates ({len(cands)}):")
        for i, c in enumerate(cands, 1):
            print(f"  {i}. [{c['role']}] {c['url']}")
        hit = cache_hit(load_manifest(out_dir), out_dir)
        print(f"cache: {'HIT ' + hit['filename'] if hit else 'MISS'}")
        print("plan: try candidates in order -> atomic write -> sha256 -> manifest.json + checksums.txt")
        return 0

    notes: list[str] = []
    files: list[dict] = []
    status = "failed"

    if not force:
        hit = cache_hit(load_manifest(out_dir), out_dir)
        if hit:
            print(f"[cache] {hit['filename']} present and checksum-valid; "
                  f"skipping download (--force to re-fetch)")
            return 0

    if offline_fixture:
        src = Path(offline_fixture)
        if not src.is_absolute():
            src = Path.cwd() / src
        if not src.exists():
            print(f"ERROR: offline fixture not found: {src}")
            return 2
        filename = src.name
        tmp = out_dir / (filename + ".part")
        with open(src, "rb") as s, open(tmp, "wb") as d:
            shutil.copyfileobj(s, d, CHUNK)
        entry = {
            "filename": filename,
            "source_url": f"fixture:{src}",
            "role": "fixture",
            "http_status": "fixture",
            "bytes": src.stat().st_size,
            "sha256": sha256_file(tmp),
            "fetch_mode": "fixture",
            "notes": ["offline fixture (no network access exercised)"],
        }
        tmp.replace(out_dir / filename)  # atomic promote
        files = [entry]
        status = "ok"
        print(f"[fixture] staged {filename} ({entry['bytes']} bytes)")
    else:
        for cand in cands:
            url = cand["url"]
            filename = Path(url.split("://", 1)[-1]).name or "ibtracs_download.csv"
            tmp = out_dir / (filename + ".part")
            print(f"[fetch] [{cand['role']}] {url}")
            rec = download(url, tmp, timeout_s=timeout_s)
            if rec["error"]:
                print(f"[fetch]   FAIL: {rec['error']}")
                notes.append(f"{url} [{cand['role']}]: {rec['error']}")
                tmp.unlink(missing_ok=True)
                continue
            entry = {
                "filename": filename,
                "source_url": url,
                "role": cand["role"],
                "http_status": rec["status"],
                "bytes": rec["bytes"],
                "sha256": sha256_file(tmp),
                "fetch_mode": cand["role"],
                "notes": rec["notes"],
            }
            tmp.replace(out_dir / filename)  # atomic promote
            files.append(entry)
            notes.append(f"{url} [{cand['role']}]: ok ({rec['bytes']} bytes)")
            print(f"[fetch]   ok: {rec['bytes']} bytes, sha256={entry['sha256'][:12]}...")
            status = "ok"
            break

    write_manifest(out_dir, dataset, str(ib.get("version", "v04r01")), files, notes, status)
    if status != "ok":
        print("[fetch] all candidates failed; failure manifest written for forensics")
        return 1
    print(f"[manifest] {out_dir / 'manifest.json'} ({len(files)} file(s))")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m src.splits.fetch_ibtracs",
        description="Fetch IBTrACS v04r01 (WP preferred, ALL fallback) with cache + manifest.",
    )
    ap.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="path to config.yaml")
    ap.add_argument("--out-dir", default=str(ROOT / "data" / "raw" / "ibtracs"))
    ap.add_argument("--force", action="store_true", help="re-download even if cache is valid")
    ap.add_argument("--offline-fixture", default=None, help="stage a local file instead of downloading")
    ap.add_argument("--dry-run", action="store_true", help="print plan and write nothing")
    args = ap.parse_args(argv)
    try:
        cfg = load_config(args.config)
    except Exception as exc:
        print(f"ERROR: config load failed: {exc}")
        return 2
    return run_fetch(cfg, args.out_dir, force=args.force,
                     offline_fixture=args.offline_fixture, dry_run=args.dry_run)


if __name__ == "__main__":
    sys.exit(main())
