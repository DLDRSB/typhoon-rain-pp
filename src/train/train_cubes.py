"""Week 5 training: baselines + Ensemble ARUNet (Kaggle dual-T4 aware).

Models: raw passthrough, quantile mapping, LightGBM, standard U-Net,
Ensemble ARUNet (residual correction + attention gates + compound
MSE/bias/FSS/tail loss). Multi-seed (>=3) with full-window and wet-only
metrics side by side; all runs logged via the offline-safe tracking wrapper.

Kaggle dual-T4 specifics:
- ``--devices auto|cpu|t4x2``; t4x2 uses DDP (nccl, one process per T4) when
  2+ GPUs are visible, with automatic single-GPU/CPU fallback.
- AMP fp16 autocast + GradScaler on CUDA (safe for T4 tensor cores).
- ``--max-runtime-minutes`` gracefully checkpoints and exits before the
  12-hour session wall; ``--resume-ckpt`` continues from a checkpoint.
- ``--data-root`` points at the mounted Kaggle dataset
  (e.g. /kaggle/input/typhoon-cubes); outputs go to ``--out-dir``
  (e.g. /kaggle/working).

Usage (local CPU smoke)::

    python -m src.train.train_cubes --config config.yaml --splits test,ops \
        --models raw,qm,lgbm,unet,arunet --seeds 3 --allow-synthetic --epochs 1
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

from src.common.config import DEFAULT_CONFIG_PATH, ROOT, load_config, utc_now_iso
from src.common.tracking import tracking_run
from src.train import dataset as D
from src.train.models import ARUNet, CompoundLoss, UNetSmall, set_seed

ALL_MODELS = ("raw", "qm", "lgbm", "unet", "arunet")
LEAD_SUBSAMPLE = (0, 4, 10, 19)  # per-cube lead indices used per epoch (CPU/T4 budget)


# ------------------------------------------------------------------ metrics

def fss_plane(pred: np.ndarray, target: np.ndarray, thr: float = 0.1,
              window: int = 5) -> float:
    from scipy.ndimage import uniform_filter

    pf = uniform_filter((pred > thr).astype(np.float64), window, mode="nearest")
    tf = uniform_filter((target > thr).astype(np.float64), window, mode="nearest")
    denom = (pf ** 2 + tf ** 2).sum()
    if denom == 0:
        return 1.0
    return float(1.0 - ((pf - tf) ** 2).sum() / denom)


def metrics(pred: np.ndarray, target: np.ndarray, plane_sel: np.ndarray | None = None) -> dict:
    sel = np.ones(pred.shape[0], dtype=bool) if plane_sel is None else plane_sel
    p_all, t_all = pred[sel], target[sel]
    finite = np.isfinite(p_all) & np.isfinite(t_all)
    out = {"n": int(finite.sum())}
    if finite.any():
        out["mse"] = round(float(np.mean((p_all[finite] - t_all[finite]) ** 2)), 5)
        out["bias"] = round(float(np.mean(p_all[finite] - t_all[finite])), 5)
        fss_vals = [fss_plane(p_all[i], t_all[i]) for i in range(p_all.shape[0])
                    if finite[i].any()]
        out["fss"] = round(float(np.mean(fss_vals)), 5) if fss_vals else float("nan")
    else:
        out["mse"] = out["bias"] = out["fss"] = float("nan")
    return out


def evaluate(preds: np.ndarray, targets: np.ndarray, wets: np.ndarray) -> dict:
    planes = np.ones(preds.shape[0], dtype=bool)
    wet_planes = wets.reshape(wets.shape[0], -1).any(axis=1)
    return {"full": metrics(preds, targets, planes),
            "wet": metrics(preds, targets, wet_planes)}


# ----------------------------------------------------------------- baselines

def fit_quantile_map(samples: list[dict], n_q: int = 256):
    src = np.concatenate([s["X"][0].reshape(-1) for s in samples])
    tgt = np.concatenate([s["y"].reshape(-1) for s in samples])
    qs = np.linspace(0.0, 1.0, n_q)
    return np.quantile(src, qs), np.quantile(tgt, qs)


def apply_quantile_map(x: np.ndarray, q_src: np.ndarray, q_tgt: np.ndarray) -> np.ndarray:
    idx = np.clip(np.searchsorted(q_src, x, side="left"), 0, len(q_tgt) - 1)
    return q_tgt[idx].astype(np.float32)


def lgbm_fit(fit_samples, seed: int, max_rows: int = 150_000):
    import lightgbm as lgb

    # each CELL is a row: (C, H, W) -> (H*W, C) per lead plane
    X = np.concatenate([s["X"].reshape(s["X"].shape[0], -1).T for s in fit_samples])
    y = np.concatenate([s["y"].reshape(-1) for s in fit_samples])
    if len(X) > max_rows:
        idx = np.random.default_rng(seed).choice(len(X), max_rows, replace=False)
        X, y = X[idx], y[idx]
    model = lgb.LGBMRegressor(n_estimators=150, learning_rate=0.08, num_leaves=31,
                              random_state=seed, verbose=-1)
    model.fit(X, y)
    return model


# ----------------------------------------------------- single-device trainer

def _to_device(arr: np.ndarray, device, pin: bool = False):
    t = torch.from_numpy(np.ascontiguousarray(arr))
    if pin and device.type == "cuda":
        t = t.pin_memory()
    return t.to(device, non_blocking=pin and device.type == "cuda")


def train_torch(model, fit_samples, device, *, epochs: int, seed: int, batch: int = 4,
                crop: int = 96, lr: float = 1e-3, compound: bool = False,
                max_runtime_min: float | None = None, ckpt_path: Path | None = None,
                start_state: dict | None = None):
    """Single-device training with AMP on CUDA, wall-clock guard, checkpointing."""
    set_seed(seed)
    model = model.to(device)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    compound_fn = CompoundLoss() if compound else None
    history: list[float] = []
    start_epoch = 0
    elapsed0 = 0.0
    if start_state:
        model.load_state_dict(start_state["model"])
        opt.load_state_dict(start_state["opt"])
        history = start_state.get("history", [])
        start_epoch = start_state.get("epoch", 0)
        elapsed0 = start_state.get("elapsed_s", 0.0)
    t0 = time.time()
    deadline = (t0 + max_runtime_min * 60.0) if max_runtime_min is not None else None
    rng = np.random.default_rng(seed)
    status = "completed"
    for epoch in range(start_epoch, epochs):
        pairs = list(fit_samples)  # per-lead samples (one plane each)
        rng.shuffle(pairs)
        losses = []
        for start in range(0, len(pairs), batch):
            if deadline and time.time() > deadline:
                status = "wallclock_exit"
                break
            xs, ys = [], []
            for s in pairs[start:start + batch]:
                H, W = s["X"].shape[1], s["X"].shape[2]
                if H > crop:
                    r = int(rng.integers(0, H - crop + 1))
                    c = int(rng.integers(0, W - crop + 1))
                    xs.append(s["X"][:, r:r + crop, c:c + crop])
                    ys.append(s["y"][r:r + crop, c:c + crop])
                else:
                    xs.append(s["X"])
                    ys.append(s["y"])
            xb = _to_device(np.stack(xs), device, pin=device.type == "cuda")
            yb = _to_device(np.stack(ys)[:, None], device, pin=device.type == "cuda")
            with torch.amp.autocast(device.type, dtype=torch.float16,
                                    enabled=device.type == "cuda"):
                pred = model(xb)
                if compound_fn is not None:
                    loss, _ = compound_fn(pred, yb)
                else:
                    loss = torch.nn.functional.mse_loss(pred, yb)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            losses.append(float(loss))
        history.append(round(float(np.mean(losses)), 5) if losses else None)
        print(f"[train]   epoch {epoch + 1}/{epochs} loss={history[-1]}", flush=True)
        if status == "wallclock_exit":
            break
    if ckpt_path:
        ckpt = {"model": model.state_dict(), "opt": opt.state_dict(),
                "epoch": epochs if status == "completed" else start_epoch + len(history),
                "history": history, "seed": seed, "elapsed_s": elapsed0 + (time.time() - t0),
                "status": status}
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(ckpt, ckpt_path)
    return model, history, status


def predict_torch(model, samples, device) -> np.ndarray:
    model.eval()
    outs = []
    with torch.no_grad():
        for s in samples:
            xb = _to_device(s["X"][None], device)
            with torch.amp.autocast(device.type, dtype=torch.float16,
                                    enabled=device.type == "cuda"):
                p = model(xb)
            outs.append(p.float().cpu().numpy()[0, 0])
    return np.stack(outs).astype(np.float32)


# ------------------------------------------------------------- DDP (dual T4)

def _ddp_worker(rank: int, world: int, cfg_dict: dict, model_name: str, seed: int,
                fit_spec: dict, epochs: int, out_dir: str, max_runtime_min: float):
    import torch
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP
    from torch.utils.data.distributed import DistributedSampler  # noqa: F401 (parity)

    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29517")
    dist.init_process_group("nccl", rank=rank, world_size=world)
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    # rebuild fit samples locally (each rank loads the small split from disk)
    from src.train import dataset as D

    samples = D.load_split_samples(Path(cfg_dict["data_root"]), fit_spec["split"],
                                   allow_synthetic=fit_spec["allow_synthetic"])
    in_ch = samples[0]["X"].shape[1]
    base_model = (ARUNet(in_ch) if model_name == "arunet" else UNetSmall(in_ch)).to(device)
    model = DDP(base_model, device_ids=[rank])
    model, history, status = train_torch(
        model, samples, device, epochs=epochs, seed=seed, compound=(model_name == "arunet"),
        max_runtime_min=max_runtime_min,
        ckpt_path=Path(out_dir) / f"ckpt_{model_name}_seed{seed}.pt")
    if rank == 0:
        (Path(out_dir) / f"ddp_{model_name}_seed{seed}_history.json").write_text(
            json.dumps({"history": history, "status": status}, indent=2) + "\n", encoding="utf-8")
    dist.destroy_process_group()


def run_ddp_if_requested(devices: str, model_name: str, seed: int, cfg_dict: dict,
                         fit_spec: dict, epochs: int, out_dir: str,
                         max_runtime_min: float) -> bool:
    """Spawn DDP across both T4s when requested and available; else fallback."""
    import torch
    import torch.multiprocessing as mp

    if devices != "t4x2" or torch.cuda.device_count() < 2:
        return False
    world = 2
    mp.spawn(_ddp_worker,
             args=(world, cfg_dict, model_name, seed, fit_spec, epochs, out_dir,
                   max_runtime_min),
             nprocs=world, join=True)
    return True


# ----------------------------------------------------------------------- main

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m src.train.train_cubes",
        description="Baselines + Ensemble ARUNet over published storm cubes (Kaggle T4-aware).")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    ap.add_argument("--data-root", default=None,
                    help="dir containing <split>/inventory.csv (e.g. /kaggle/input/typhoon-cubes)")
    ap.add_argument("--splits", default="test,ops",
                    help="FIRST split fits, remaining splits evaluate")
    ap.add_argument("--models", default="raw,qm,lgbm,unet,arunet")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--seed-start", type=int, default=1,
                    help="first seed (Kaggle: run one seed per session)")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--max-storms", type=int, default=None)
    ap.add_argument("--devices", default="auto", choices=["auto", "cpu", "t4x2"])
    ap.add_argument("--max-runtime-minutes", type=float, default=90.0,
                    help="graceful checkpoint+exit before the Kaggle 12h wall")
    ap.add_argument("--resume-ckpt", default=None, help="checkpoint path to resume")
    ap.add_argument("--require-real-targets", action="store_true")
    ap.add_argument("--allow-synthetic", action="store_true")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--cache-in-ram", action="store_true", default=True)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    out_dir = Path(args.out_dir) if args.out_dir else ROOT / "data" / "runs"
    out_dir.mkdir(parents=True, exist_ok=True)
    data_root = Path(args.data_root) if args.data_root else ROOT / str(
        (cfg.get("extract") or {}).get("out_root", "data/cubes"))
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    fit_split, eval_splits = splits[0], splits[1:]
    models_to_run = [m for m in args.models.split(",") if m in ALL_MODELS]
    seeds = list(range(args.seed_start, args.seed_start + args.seeds))

    fit_samples = D.load_split_samples(data_root, fit_split, args.require_real_targets,
                                       args.allow_synthetic, args.max_storms)
    eval_by_split = {s: D.load_split_samples(data_root, s, args.require_real_targets,
                                             args.allow_synthetic, args.max_storms)
                     for s in eval_splits}
    wet_dry = {"fit": D.count_wet_dry(fit_samples),
               **{s: D.count_wet_dry(v) for s, v in eval_by_split.items()}}
    eval_split = eval_splits[0] if eval_splits else None
    eval_samples = eval_by_split.get(eval_split, fit_samples)
    device_str = ("cuda" if args.devices in ("auto", "t4x2")
                  and torch.cuda.is_available() else "cpu")
    device = torch_device(device_str)
    print(f"[train] fit={fit_split} {wet_dry['fit']} | eval={eval_splits} | device={device}")
    print(f"[train] wet/dry parity (fit): {wet_dry['fit']}")

    results = {"generated_utc": utc_now_iso(), "splits": args.splits,
               "data_root": str(data_root), "device": str(device),
               "seeds": seeds, "wet_dry": wet_dry,
               "provenance": {"require_real_targets": args.require_real_targets,
                              "allow_synthetic": args.allow_synthetic},
               "per_seed": {}, "aggregated": {}}
    fit_spec = {"split": fit_split, "allow_synthetic": args.allow_synthetic}
    with tracking_run("week5-baselines-arunet", config=cfg) as run:
        for model_name in models_to_run:
            per_seed: dict = {}
            for seed in seeds:
                set_seed(seed)
                apcp_ch = D.APCP_MEAN_CHANNEL
                if model_name == "raw":
                    pred_fn = lambda s, ch=apcp_ch: s["X"][ch].astype(np.float32)
                elif model_name == "qm":
                    q_src, q_tgt = fit_quantile_map(fit_samples)
                    pred_fn = lambda s, a=q_src, b=q_tgt, ch=apcp_ch: apply_quantile_map(s["X"][ch], a, b)
                elif model_name == "lgbm":
                    lgb_model = lgbm_fit(fit_samples, seed)
                    pred_fn = lambda s, m=lgb_model: m.predict(
                        s["X"].reshape(s["X"].shape[0], -1).T
                    ).reshape(s["y"].shape).astype(np.float32)
                else:
                    in_ch = fit_samples[0]["X"].shape[0]  # (C, H, W) per-lead sample
                    model = (ARUNet(in_ch, residual_channel=apcp_ch)
                             if model_name == "arunet" else UNetSmall(in_ch))
                    start_state = None
                    ckpt_path = out_dir / f"ckpt_{model_name}_seed{seed}.pt"
                    if args.resume_ckpt and seed == 1 and Path(args.resume_ckpt).exists():
                        start_state = torch.load(args.resume_ckpt, map_location="cpu",
                                                 weights_only=False)
                    used_ddp = run_ddp_if_requested(
                        args.devices, model_name, seed,
                        {"data_root": str(data_root)}, fit_spec, args.epochs,
                        str(out_dir), args.max_runtime_minutes)
                    if not used_ddp:
                        model, history, status = train_torch(
                            model, fit_samples, device, epochs=args.epochs, seed=seed,
                            batch=args.batch, compound=(model_name == "arunet"),
                            max_runtime_min=args.max_runtime_minutes,
                            ckpt_path=ckpt_path, start_state=start_state)
                        per_seed["train_loss"] = per_seed.get("train_loss", []) + [history]
                        per_seed["status"] = status
                    if used_ddp:
                        # DDP ranks already checkpointed; evaluate from the last ckpt
                        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                        model.load_state_dict(ck["model"])
                    model = model.to(device)
                    pred_fn = lambda s, m=model, d=device: predict_torch(m, [s], d)[0]
                preds, targets, wets = D.stack_eval(pred_fn, eval_samples)
                per_seed[f"seed{seed}"] = evaluate(preds, targets, wets)
                run.log({"model_epoch": 0, "seed": seed,
                         "mse": per_seed[f"seed{seed}"]["full"]["mse"],
                         "wet_mse": per_seed[f"seed{seed}"]["wet"]["mse"]})
                print(f"[train] {model_name} seed{seed}: {per_seed[f'seed{seed}']['full']} "
                      f"wet: {per_seed[f'seed{seed}']['wet']}")
            agg = {}
            for key in ("mse", "bias", "fss"):
                vals = [per_seed[f"seed{s}"]["full"][key] for s in seeds
                        if isinstance(per_seed[f"seed{s}"].get("full", {}).get(key), (int, float))
                        and np.isfinite(per_seed[f"seed{s}"]["full"][key])]
                agg[key] = {"mean": round(statistics.mean(vals), 5) if vals else None,
                            "std": round(statistics.pstdev(vals), 5) if len(vals) > 1 else 0.0}
            results["per_seed"][model_name] = per_seed
            results["aggregated"][model_name] = agg
            print(f"[train] == {model_name}: {agg}")

    (out_dir / "week5_results.json").write_text(
        json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"[train] results -> {out_dir / 'week5_results.json'}")
    return 0


def torch_device(spec: str):
    import torch

    if spec == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


if __name__ == "__main__":
    sys.exit(main())
