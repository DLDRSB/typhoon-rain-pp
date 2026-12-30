"""Member-count transfer check (Week 5).

Evaluates reforecast-trained models against operational cubes and records the
member-count mismatch: 5-member reforecasts vs 4/31-member operational runs.
Summary-only published cubes do not carry per-member arrays, so a true
5-of-31 subsample requires member-level extraction (command noted in output);
with summary cubes the check reports ensemble-size provenance and evaluates
the trained model as-is.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from src.common.config import DEFAULT_CONFIG_PATH, ROOT, load_config, utc_now_iso
from src.train import dataset as D
from src.train.train_cubes import evaluate, predict_torch, torch_device


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m src.train.eval_ensemble_transfer",
        description="Member-count transfer check for reforecast-trained models.")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--ckpt", required=True, help="torch checkpoint from train_cubes")
    ap.add_argument("--model", default="arunet", choices=["unet", "arunet"])
    ap.add_argument("--splits", default="ops")
    ap.add_argument("--member-subset", type=int, default=5,
                    help="target operational member count for the transfer claim")
    ap.add_argument("--allow-synthetic", action="store_true")
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    out_dir = Path(args.out_dir) if args.out_dir else ROOT / "data" / "runs"
    data_root = Path(args.data_root) if args.data_root else ROOT / str(
        (cfg.get("extract") or {}).get("out_root", "data/cubes"))
    device = torch_device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    seed = ckpt.get("seed")

    report = {"generated_utc": utc_now_iso(), "checkpoint": str(args.ckpt),
              "model": args.model, "seed": seed,
              "member_subset_requested": args.member_subset,
              "provenance_warnings": [], "splits": {}}
    set_seed = __import__("src.train.models", fromlist=["set_seed"]).set_seed
    set_seed(seed or 1)
    in_ch = None
    for split in [s.strip() for s in args.splits.split(",") if s.strip()]:
        samples = D.load_split_samples(data_root, split, allow_synthetic=args.allow_synthetic)
        if not samples:
            report["splits"][split] = {"status": "no cubes"}
            continue
        member_counts = sorted({s["provenance"]["n_members"] for s in samples})
        gsmap_modes = sorted({s["provenance"]["gsmap_mode"] for s in samples})
        if gsmap_modes != ["real"]:
            report["provenance_warnings"].append(
                f"split {split}: gsmap_mode={gsmap_modes} -- synthetic targets; "
                "quarantine from final thesis claims")
        if in_ch is None:
            in_ch = samples[0]["X"].shape[0]  # (C, H, W) per-lead sample
            model = ((__import__("src.train.models", fromlist=["ARUNet"]).ARUNet(in_ch)
                      if args.model == "arunet"
                      else __import__("src.train.models", fromlist=["UNetSmall"]).UNetSmall(in_ch))
                     .to(device))
            model.load_state_dict(ckpt["model"])
        preds, targets, wets = D.stack_eval(lambda s: predict_torch(model, [s], device)[0],
                                            samples)
        report["splits"][split] = {
            "n_storms": len({s["cube"] for s in samples}),
            "member_counts_observed": member_counts,
            "gsmap_modes": gsmap_modes,
            "metrics": evaluate(preds, targets, wets),
        }
    if any(c != args.member_subset for split in report["splits"].values()
           for c in split.get("member_counts_observed", [0])):
        report["provenance_warnings"].append(
            "member-count mismatch: reforecast training used 5 members; operational "
            "cubes here expose the counts listed per split. True 5-of-31 subsampling "
            "requires member-level arrays (summary-only cubes cannot be decomposed): "
            "python -m src.extract.extract_gefsv12_bulk --config config.yaml "
            "--splits ops --resume   (then rebuild cubes with build_storm_cubes "
            "--keep-member-arrays when implemented)")
    (out_dir or Path("data/runs")).mkdir(parents=True, exist_ok=True)
    out_dir = Path(args.out_dir) if args.out_dir else ROOT / "data" / "runs"
    (out_dir / "ensemble_transfer.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8")
    md = ["# Ensemble Member-Count Transfer Check", "",
          f"Generated: {report['generated_utc']} | ckpt: `{args.ckpt}`", ""]
    for split, d in report["splits"].items():
        md.append(f"## {split}: {d.get('n_storms', 0)} storms, "
                  f"member counts {d.get('member_counts_observed')}")
        md.append(f"- metrics: {json.dumps(d.get('metrics', {}))}")
    for w in report["provenance_warnings"]:
        md.append(f"- WARNING: {w}")
    (out_dir / "ensemble_transfer.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[transfer] wrote {out_dir / 'ensemble_transfer.json'} and .md "
          f"({len(report['provenance_warnings'])} warnings)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
