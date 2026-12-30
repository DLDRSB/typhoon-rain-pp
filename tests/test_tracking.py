"""tracking.py: offline-safe W&B/MLflow wrapper must never raise."""

from __future__ import annotations

import builtins

from src.common import tracking


def test_null_run_records_and_never_raises(repo_cfg, monkeypatch):
    monkeypatch.setenv("TYPHOON_TRACKING_PROVIDER", "none")
    with tracking.tracking_run("unit", config=repo_cfg) as run:
        run.log({"rmse": 1.23})
        run.log_artifact("x.json")
    assert isinstance(run, tracking.NullRun)
    assert run.records[0]["metrics"] == {"rmse": 1.23}
    assert run.records[1]["artifact"] == "x.json"


def test_env_gate_forces_off(repo_cfg, monkeypatch):
    monkeypatch.setenv("TYPHOON_TRACKING_PROVIDER", "wandb")
    monkeypatch.setenv("TYPHOON_TRACKING_ENABLED", "false")
    with tracking.tracking_run("unit", config=repo_cfg) as run:
        assert isinstance(run, tracking.NullRun)
        assert "gate" in run.reason.lower()
        run.log({"x": 1})  # no-op, no raise


def test_missing_package_degrades_to_null_run(repo_cfg, monkeypatch):
    monkeypatch.setenv("TYPHOON_TRACKING_PROVIDER", "wandb")
    monkeypatch.delenv("TYPHOON_TRACKING_ENABLED", raising=False)
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "wandb" or name.startswith("wandb."):
            raise ImportError("No module named 'wandb'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with tracking.tracking_run("unit", config=repo_cfg) as run:
        assert isinstance(run, tracking.NullRun)
        assert "unavailable" in run.reason
        run.log({"x": 1})


def test_unknown_provider_is_safe(repo_cfg, monkeypatch):
    monkeypatch.setenv("TYPHOON_TRACKING_PROVIDER", "tensorboard-plus")
    with tracking.tracking_run("unit", config=repo_cfg) as run:
        assert isinstance(run, tracking.NullRun)
        assert "unknown provider" in run.reason
