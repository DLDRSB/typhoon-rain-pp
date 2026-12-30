"""Dataset packaging & archival prep (Weeks 3-4).

Scans the cube inventories and generates the off-disk publishing bundle:
- ``DATASET_CARD.md`` (Hugging Face / Kaggle style),
- per-split manifests with sizes + SHA-256 (``publish_manifests.json``),
- upload helper commands (``UPLOAD_COMMANDS.md``) gated on env tokens,
- ``CITATION.cff`` and ``zenodo.json`` at the repo root.

``--dry-run`` prints the plan (paths, sizes, would-be uploads) without writing.

Usage::

    python -m src.extract.publish_manifest --config config.yaml
    python -m src.extract.publish_manifest --config config.yaml --dry-run
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from src.common.config import DEFAULT_CONFIG_PATH, ROOT, load_config, utc_now_iso


def scan_inventories(cubes_dir: Path) -> dict:
    inv = {}
    for path in sorted(cubes_dir.glob("*/inventory.csv")):
        split = path.parent.name
        with open(path, newline="", encoding="utf-8") as fh:
            inv[split] = list(csv.DictReader(fh))
    return inv


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m src.extract.publish_manifest",
        description="Generate dataset card, upload commands, and archival metadata.")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    ap.add_argument("--cubes-dir", default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    cubes_dir = Path(args.cubes_dir) if args.cubes_dir else ROOT / str((cfg.get("extract") or {}).get("out_root", "data/cubes"))
    inv = scan_inventories(cubes_dir)
    total_bytes = sum(int(r["bytes_on_disk"]) for rows in inv.values() for r in rows)
    n_storms = sum(len(rows) for rows in inv.values())
    project = str((cfg.get("tracking") or {}).get("project", "zero-wrf-typhoon-rain"))
    bundle = {
        "generated_utc": utc_now_iso(),
        "repo": "https://github.com/DLDRSB/typhoon-rain-pp",
        "n_storms": n_storms,
        "total_bytes_on_disk": total_bytes,
        "splits": {s: {"n": len(rows),
                       "bytes_on_disk": sum(int(r["bytes_on_disk"]) for r in rows),
                       "sha256s": {r["sid"]: r["sha256"] for r in rows}}
                   for s, rows in inv.items()},
    }
    card = f"""# {project}: Zero-WRF typhoon rainfall storm cubes

GEFSv12 (5-member reforecasts 2000-2019; operational 00 UTC 2021-2026) +
GSMaP v8-aligned rainfall windows + Copernicus DEM GLO-30 static terrain,
regridded to a canonical 0.1-degree Philippine grid (4-22N, 115-130E,
anchor_filter=null), stored as float16 Zarr with zstd compression.

- {n_storms} storm cubes, {total_bytes / 1e9:.2f} GB on disk
- Splits: {', '.join(f'{s} ({len(rows)} storms)' for s, rows in sorted(inv.items())) or '(no inventories yet)'}
- Channels: ensemble mean/std/p90/max of u10, v10, tmp2m, cape, apcp;
  static elevation/slope/aspect/roughness/dist-to-coast/land-mask;
  storm-relative lead_time_hours, radial_distance_km, sin_theta/cos_theta,
  center_dist2land_km, landfall_flag, is_land/is_ocean;
  gsmap_accum3/6 + completeness masks
- Provenance: direct-S3 byte-range reads of NOAA GEFSv12 (no Herbie);
  CAPE levels normalized (cape_surface vs cape_180_0_above_ground);
  grids regridded from confirmed 0.25-deg (reforecast) / 0.5-deg (ops)
- CAVEAT: check cube metadata 'gsmap_mode' -- synthetic fixture until real
  GSMaP v8 granules are staged (see reports/week3_4_preflight.md)

## Citation

See CITATION.cff / zenodo.json at the repository root.
"""
    upload = f"""# Upload helper commands (run only with tokens configured)

# Hugging Face (requires HF_TOKEN):
#   huggingface-cli login --token $HF_TOKEN
#   huggingface-cli upload DLDRSB/{project} data/cubes/ --repo-type dataset
# Kaggle (requires KAGGLE_USERNAME / KAGGLE_KEY):
#   kaggle datasets init -p data/cubes/ && kaggle datasets create -p data/cubes/
# Zenodo (requires ZENODO_TOKEN):
#   curl -H "Authorization: Bearer $ZENODO_TOKEN" \\
#        -d @data/publish/zenodo.json \\
#        https://zenodo.org/api/deposit/depositions
# Offloading published splits reclaims local disk (keep inventory.csv + qa_summary.json).
"""
    cit = f"""cff-version: 1.2.0
message: "If you use these storm cubes, please cite the repository."
title: "{project}: Zero-WRF typhoon rainfall storm cubes (GEFSv12 + GSMaP v8 + Copernicus DEM)"
authors:
  - family-names: DLDRSB
    website: https://github.com/DLDRSB
version: 0.1.0
date-released: {utc_now_iso()[:10]}
license: CC-BY-4.0
repository-code: "https://github.com/DLDRSB/typhoon-rain-pp"
"""
    zen = {
        "title": f"{project}: Zero-WRF typhoon rainfall storm cubes",
        "creators": [{"name": "DLDRSB"}],
        "description": ("Bulk GEFSv12 + GSMaP v8 + Copernicus DEM storm cubes on a "
                        "canonical 0.1-degree Philippine grid; float16 Zarr, zstd."),
        "upload_type": "dataset",
        "access_right": "open",
        "license": "CC-BY-4.0",
        "related_identifiers": [{"identifier": "https://github.com/DLDRSB/typhoon-rain-pp",
                                 "relation": "isSupplementTo", "scheme": "url"}],
    }
    if args.dry_run:
        print(f"[publish] DRY-RUN: {n_storms} storms, {total_bytes / 1e9:.2f} GB across "
              f"{sorted(inv)} -> would write data/publish/DATASET_CARD.md, "
              "UPLOAD_COMMANDS.md, publish_manifests.json, CITATION.cff, zenodo.json")
        return 0
    out_dir = Path(args.out_dir) if args.out_dir else ROOT / "data" / "publish"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "DATASET_CARD.md").write_text(card, encoding="utf-8")
    (out_dir / "UPLOAD_COMMANDS.md").write_text(upload, encoding="utf-8")
    (out_dir / "publish_manifests.json").write_text(json.dumps(bundle, indent=2) + "\n", encoding="utf-8")
    (ROOT / "CITATION.cff").write_text(cit, encoding="utf-8")
    (ROOT / "zenodo.json").write_text(json.dumps(zen, indent=2) + "\n", encoding="utf-8")
    print(f"[publish] wrote {out_dir}/DATASET_CARD.md, UPLOAD_COMMANDS.md, "
          f"publish_manifests.json, CITATION.cff, zenodo.json "
          f"({n_storms} storms, {total_bytes / 1e9:.2f} GB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
