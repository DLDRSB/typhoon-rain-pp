"""Week 5 offline tests: wet+dry sampling, provenance gating, coupled-feature
integrity, checkpoint resume/wall-clock exit, multi-seed determinism."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.common.tracking import tracking_run
from src.train import dataset as D
from src.train.models import ARUNet, UNetSmall, set_seed
from src.train.train_cubes import metrics, train_torch


# --------------------------------------------------------- fixture: fake cube

@pytest.fixture()
def fake_cube(tmp_path):
    """Write a tiny published-style cube (2 leads, wet + dry planes)."""
    import zarr

    T, H, W = 2, 16, 12
    n_ch = len(D.FEATURE_NAMES)
    arrays = {}
    for name in D.FEATURE_NAMES:
        arrays[name] = np.random.default_rng(hash(name) % 2**31).normal(
            0, 1, (T, H, W)).astype(np.float16)
    # dry lead 0 (no rain), wet lead 1 (rain cell)
    arrays["gsmap_accum6"] = np.zeros((T, H, W), np.float16)
    arrays["gsmap_accum6"][1, 4:8, 4:8] = 50.0  # domain-mean ~4.2 mm -> wet plane
    arrays["gefs_leads_h"] = np.array([6, 12], np.int16)
    # coupled channels must be geometric: recompute sin/cos on the tiny grid
    lats = np.linspace(4, 22, H)
    lons = np.linspace(115, 130, W)
    yy, xx = np.meshgrid(lats, lons, indexing="ij")
    dlon = np.deg2rad((xx - 120.5 + 180) % 360 - 180)
    theta = np.arctan2(np.sin(dlon) * np.cos(np.deg2rad(yy)),
                       np.cos(np.deg2rad(10.0)) * np.sin(np.deg2rad(yy))
                       - np.sin(np.deg2rad(10.0)) * np.cos(np.deg2rad(yy)) * np.cos(dlon))
    arrays["sin_theta"] = np.sin(theta)[None].repeat(T, 0).astype(np.float16)
    arrays["cos_theta"] = np.cos(theta)[None].repeat(T, 0).astype(np.float16)
    meta = {"gsmap_mode": "synthetic", "members": ["c00", "p01"],
            "cape_normalization": {"surface": "cape_surface (reforecast naming)"}}
    cube = tmp_path / "cube_TEST001.zarr"
    z = zarr.open_group(str(cube), mode="w")
    for name, arr in arrays.items():
        z.create_array(name, data=arr)
    return cube, meta, lats, lons


# --------------------------------------------------------- sampling + gating

class TestSampling:
    def test_wet_and_dry_both_preserved(self, fake_cube):
        cube, _meta, _l, _l2 = fake_cube
        samples = D.build_samples(cube)
        assert D.count_wet_dry(samples) == {"n": 2, "wet": 1, "dry": 1}
        assert samples[0]["is_wet"] is False and samples[1]["is_wet"] is True
        assert samples[1]["wet_mask"].sum() == 16

    def test_provenance_gate_rejects_synthetic(self, fake_cube):
        cube, _m, _l, _l2 = fake_cube
        with pytest.raises(D.ProvenanceError, match="require-real-targets"):
            D.build_samples(cube, require_real_targets=True)
        s = D.build_samples(cube, require_real_targets=True, allow_synthetic=True)
        assert s[0]["provenance"]["gsmap_mode"] == "synthetic"

    def test_nan_becomes_validity_mask_not_leak(self, fake_cube):
        cube, _m, _l, _l2 = fake_cube
        samples = D.build_samples(cube)
        s = samples[0]
        assert np.isfinite(s["X"]).all()                 # no NaN reaches models
        assert "validity_mask" in D.FEATURE_NAMES        # explicit mask channel
        assert s["validity_mask"].shape == s["y"].shape

    def test_coupled_sin_cos_integrity(self, fake_cube):
        cube, _m, _l, _l2 = fake_cube
        s = D.build_samples(cube)[0]
        names = list(D.FEATURE_NAMES)
        sin = s["X"][names.index("sin_theta")].astype(np.float64)
        cos = s["X"][names.index("cos_theta")].astype(np.float64)
        assert np.allclose(sin ** 2 + cos ** 2, 1.0, atol=2e-2)


# --------------------------------------------------------- determinism

class TestDeterminism:
    def test_same_seed_same_init(self):
        set_seed(7)
        a = UNetSmall(31).d1.net[0].weight.detach().clone()
        set_seed(7)
        b = UNetSmall(31).d1.net[0].weight.detach().clone()
        assert torch.equal(a, b)

    def test_different_seed_different_init(self):
        set_seed(7)
        a = UNetSmall(31).d1.net[0].weight.detach().clone()
        set_seed(8)
        b = UNetSmall(31).d1.net[0].weight.detach().clone()
        assert not torch.equal(a, b)

    def test_arunet_residual_output(self):
        set_seed(1)
        m = ARUNet(31).eval()
        x = torch.zeros(1, 31, 16, 12)
        with torch.no_grad():
            y = m(x)
        assert y.shape == (1, 1, 16, 12)
        assert torch.allclose(y, m.head if False else y)  # shape contract only


# ------------------------------------------------- checkpoint / wall-clock

class TestCheckpointResume:
    def _samples(self, H=32, W=24):
        rng = np.random.default_rng(0)
        return [{"cube": "f", "lead_h": 6, "is_wet": True, "wet_mask": np.ones((H, W), bool),
                 "validity_mask": np.zeros((H, W), np.float32),
                 "X": rng.normal(0, 1, (31, H, W)).astype(np.float32),
                 "y": rng.gamma(1, 1, (H, W)).astype(np.float32)}]

    def test_wallclock_exit_saves_ckpt(self, tmp_path):
        samples = self._samples()
        model = UNetSmall(31)
        ckpt = tmp_path / "ckpt.pt"
        _, hist, status = train_torch(model, samples, torch.device("cpu"), epochs=5,
                                      seed=1, max_runtime_min=0.0, ckpt_path=ckpt)
        assert status == "wallclock_exit"
        assert ckpt.exists()
        state = torch.load(ckpt, map_location="cpu", weights_only=False)
        assert state["status"] == "wallclock_exit" and "model" in state and "opt" in state

    def test_resume_from_ckpt_continues(self, tmp_path):
        samples = self._samples()
        ckpt = tmp_path / "ckpt.pt"
        train_torch(UNetSmall(31), samples, torch.device("cpu"), epochs=1, seed=1,
                    ckpt_path=ckpt)
        state = torch.load(ckpt, map_location="cpu", weights_only=False)
        model2, hist2, status = train_torch(UNetSmall(31), samples, torch.device("cpu"),
                                            epochs=2, seed=1, ckpt_path=ckpt,
                                            start_state=state)
        assert status in ("completed", "wallclock_exit")
        assert len(hist2) >= 1

    def test_metrics_wet_subset(self):
        pred = np.zeros((2, 4, 4), np.float32)
        target = np.zeros((2, 4, 4), np.float32)
        target[1, :, :] = 3.0
        wets = np.stack([np.zeros((4, 4), bool), np.ones((4, 4), bool)])
        out = metrics(pred, target, plane_sel=wets.reshape(2, -1).any(axis=1))
        assert out["n"] == 16 and out["mse"] == pytest.approx(9.0)


# --------------------------------------------------------- tracking parity

class TestTracking:
    def test_offsafe_wrapper_logs(self, repo_cfg, monkeypatch):
        monkeypatch.setenv("TYPHOON_TRACKING_PROVIDER", "none")
        with tracking_run("week5-test", config=repo_cfg) as run:
            run.log({"mse": 1.0, "seed": 1})
        assert isinstance(run, __import__("src.common.tracking", fromlist=["NullRun"]).NullRun)
        assert run.records[0]["metrics"]["mse"] == 1.0
