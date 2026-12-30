# Ensemble Member-Count Transfer Check

Generated: 2026-12-30T10:25:19Z | ckpt: `data/runs/ckpt_arunet_seed1.pt`

## ops: 1 storms, member counts [4]
- metrics: {"full": {"n": 546620, "mse": 56.83199, "bias": -2.37383, "fss": 0.99762}, "wet": {"n": 327972, "mse": 90.10815, "bias": -2.85915, "fss": 0.99632}}
- WARNING: split ops: gsmap_mode=['synthetic'] -- synthetic targets; quarantine from final thesis claims
- WARNING: member-count mismatch: reforecast training used 5 members; operational cubes here expose the counts listed per split. True 5-of-31 subsampling requires member-level arrays (summary-only cubes cannot be decomposed): python -m src.extract.extract_gefsv12_bulk --config config.yaml --splits ops --resume   (then rebuild cubes with build_storm_cubes --keep-member-arrays when implemented)
