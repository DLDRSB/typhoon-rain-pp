"""Offline-safe experiment tracking wrapper (W&B / MLflow / no-op).

Week 1 design goals:
- Never crash a research or CI run because credentials or packages are missing.
- Fully env-gated: ``TYPHOON_TRACKING_PROVIDER`` (wandb | mlflow | none)
  overrides the config; ``TYPHOON_TRACKING_ENABLED=false`` forces tracking off.
- Offline by default: W&B is switched to offline mode unless WANDB_MODE is
  already set; MLflow defaults to a local ``mlruns/`` directory.

Usage::

    from src.common.tracking import tracking_run

    with tracking_run("build-splits-2024", config=cfg) as run:
        run.log({"n_storms": 412, "val_loss": 0.21})
        run.log_artifact("data/splits/splits_summary.json")
"""

from __future__ import annotations

import contextlib
import logging
import os

from src.common.config import ROOT

log = logging.getLogger(__name__)

_TRUTHY = {"1", "true", "yes", "on"}
_FALSY = {"0", "false", "no", "off"}


class NullRun:
    """No-op run used when tracking is disabled or unavailable."""

    def __init__(self, name: str = "null", reason: str = "disabled"):
        self.name = name
        self.reason = reason
        self.records: list = []

    def log(self, metrics=None, **extra):
        self.records.append({"metrics": dict(metrics or {}), **extra})

    def log_artifact(self, path, name=None):
        self.records.append({"artifact": str(path), "name": name})

    def finish(self, failed: bool = False):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.finish()
        return False


class _Adapter:
    """Uniform interface over a live wandb/mlflow run handle."""

    def __init__(self, kind: str, handle):
        self.kind = kind
        self.handle = handle

    def log(self, metrics=None, **extra):
        payload = dict(metrics or {})
        if self.kind == "wandb":
            self.handle.log(payload)
        else:
            import mlflow

            mlflow.log_metrics(
                {k: float(v) for k, v in payload.items() if isinstance(v, (int, float))}
            )

    def log_artifact(self, path, name=None):
        try:
            if self.kind == "wandb":
                self.handle.save(str(path))
            else:
                import mlflow

                mlflow.log_artifact(str(path))
        except Exception:  # artifact logging must never break a research run
            log.warning("could not log artifact %s", path, exc_info=True)

    def finish(self, failed: bool = False):
        try:
            if self.kind == "wandb":
                self.handle.finish()
            else:
                import mlflow

                mlflow.end_run(status="FAILED" if failed else "FINISHED")
        except Exception:
            log.debug("tracking finish failed", exc_info=True)


def _env_flag(name: str, default=None):
    v = os.environ.get(name)
    if v is None:
        return default
    v = v.strip().lower()
    if v in _FALSY:
        return False
    if v in _TRUTHY:
        return True
    return default


def _start_run(name, config=None, tags=None):
    cfg_track = (config or {}).get("tracking") or {}
    gate = str(cfg_track.get("env_gate", "TYPHOON_TRACKING_ENABLED"))
    if _env_flag(gate, default=True) is False:
        return NullRun(name, reason=f"disabled by env gate {gate}")

    provider = str(
        os.environ.get("TYPHOON_TRACKING_PROVIDER") or cfg_track.get("provider") or "none"
    ).lower()
    if provider in ("", "none", "off", "null"):
        return NullRun(name, reason="tracking disabled (provider=none)")

    if provider == "wandb":
        return _wandb_run(name, cfg_track, tags)
    if provider == "mlflow":
        return _mlflow_run(name, cfg_track, tags)
    return NullRun(name, reason=f"unknown provider {provider!r}")


def _wandb_run(name, cfg_track, tags):
    try:
        import wandb
    except Exception as exc:  # ImportError or broken install
        return NullRun(name, reason=f"wandb unavailable: {exc}")
    try:
        if cfg_track.get("offline", True) and not os.environ.get("WANDB_MODE"):
            os.environ["WANDB_MODE"] = "offline"  # no API key needed offline
        handle = wandb.init(project=str(cfg_track.get("project", "typhoon-rain-pp")), name=name, tags=tags)
        if handle is None:
            return NullRun(name, reason="wandb.init returned None")
        return _Adapter("wandb", handle)
    except Exception as exc:  # missing creds, network, etc.
        return NullRun(name, reason=f"wandb.init failed: {exc}")


def _mlflow_run(name, cfg_track, tags):
    try:
        import mlflow
    except Exception as exc:
        return NullRun(name, reason=f"mlflow unavailable: {exc}")
    try:
        if not os.environ.get("MLFLOW_TRACKING_URI"):
            local = ROOT / "mlruns"
            local.mkdir(exist_ok=True)
            mlflow.set_tracking_uri(local.as_uri())  # file store, fully offline
        mlflow.set_experiment(str(cfg_track.get("project", "typhoon-rain-pp")))
        handle = mlflow.start_run(run_name=name, tags=tags)
        return _Adapter("mlflow", handle)
    except Exception as exc:
        return NullRun(name, reason=f"mlflow.start_run failed: {exc}")


@contextlib.contextmanager
def tracking_run(name: str, config: dict | None = None, tags=None):
    """Context manager yielding a run-like object (NullRun when unavailable)."""
    run = _start_run(name, config=config, tags=tags)
    if isinstance(run, NullRun):
        log.info("tracking no-op for %r: %s", name, run.reason)
    ok = True
    try:
        yield run
    except Exception:
        ok = False
        raise
    finally:
        try:
            run.finish(failed=not ok)
        except Exception:
            log.debug("tracking finish failed", exc_info=True)
