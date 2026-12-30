"""Weeks 3-4 offline tests: ensemble summaries, storm-relative channels,
missing-log resume/dedup, GSMaP completeness masks, disk-floor guard."""

from __future__ import annotations

import numpy as np
import pytest

from src.extract import build_storm_cubes as B
from src.extract import gefs_io as G
from src.terrain import build_dem_grid as D


# ------------------------------------------------- ensemble summary math

class TestEnsembleSummaries:
    def test_member_count_agnostic_shapes(self):
        for n_members in (2, 5, 31):
            arr = np.random.default_rng(0).normal(0, 5, (n_members, 4, 6, 5)).astype(np.float32)
            out = B.ensemble_summaries({"u10": arr})
            assert set(out) == {"ens_mean_u10", "ens_std_u10", "ens_p90_u10", "ens_max_u10"}
            assert all(v.shape == (4, 6, 5) for v in out.values())

    def test_values_known(self):
        arr = np.stack([np.full((2, 2), v, np.float32) for v in (10.0, 20.0, 30.0)])
        out = B.ensemble_summaries({"u10": arr})
        assert out["ens_mean_u10"][0, 0] == pytest.approx(20.0)
        assert out["ens_std_u10"][0, 0] == pytest.approx(np.std([10, 20, 30]), rel=1e-5)
        assert out["ens_p90_u10"][0, 0] == pytest.approx(28.0)
        assert out["ens_max_u10"][0, 0] == pytest.approx(30.0)

    def test_nan_member_ignored(self):
        arr = np.stack([np.full((2, 2), np.nan, np.float32),
                        np.full((2, 2), 8.0, np.float32)])
        out = B.ensemble_summaries({"u10": arr})
        assert out["ens_mean_u10"][0, 0] == pytest.approx(8.0)
        assert out["ens_max_u10"][0, 0] == pytest.approx(8.0)


# ------------------------------------------------- storm-relative channels

class TestStormRelativeChannels:
    lats = np.linspace(4.0, 22.0, 181)
    lons = np.linspace(115.0, 130.0, 151)

    def _terrain(self):
        elev = D.synthetic_elevation(self.lats, self.lons)
        land = D.land_mask(elev)
        return {"dist_coast_km": D.derive_dist_to_coast(land).astype(np.float32)}

    def test_shapes_and_unit_circle(self):
        terrain = self._terrain()
        clat = np.array([13.0, np.nan])
        clon = np.array([122.5, np.nan])
        ch = B.storm_relative_channels(clat, clon, self.lats, self.lons,
                                       terrain["dist_coast_km"], 50.0)
        for name in ("radial_distance_km", "sin_theta", "cos_theta", "landfall_flag"):
            assert ch[name].shape == (2, 181, 151)
        valid = ~np.isnan(ch["sin_theta"][1])  # second lead has no centre -> NaN
        assert valid.sum() == 0
        s = ch["sin_theta"][0].astype(np.float64)
        c = ch["cos_theta"][0].astype(np.float64)
        assert np.allclose(s ** 2 + c ** 2, 1.0, atol=1e-2)

    def test_radial_distance_known(self):
        terrain = self._terrain()
        ch = B.storm_relative_channels(np.array([10.0]), np.array([120.0]),
                                       self.lats, self.lons, terrain["dist_coast_km"], 50.0)
        r = ch["radial_distance_km"][0].astype(np.float64)
        i = int(np.abs(self.lats - 10.0).argmin())
        j = int(np.abs(self.lons - 120.0).argmin())
        assert r[i, j] == pytest.approx(0.0, abs=0.5)          # centre cell
        i1 = int(np.abs(self.lats - 11.0).argmin())            # ~1 deg north
        assert r[i1, j] == pytest.approx(111.32, rel=0.01)

    def test_landfall_flag_threshold(self):
        terrain = self._terrain()
        # centre deep in the ocean (south-east corner of the box) -> flag 0
        ch_sea = B.storm_relative_channels(np.array([5.0]), np.array([129.0]),
                                           self.lats, self.lons, terrain["dist_coast_km"], 50.0)
        assert float(ch_sea["landfall_flag"][0, 0, 0]) in (0.0, np.nan)
        # centre on an island cell (land mask 1) -> flag 1
        elev = D.synthetic_elevation(self.lats, self.lons)
        land = D.land_mask(elev)
        i, j = np.argwhere(land)[len(np.argwhere(land)) // 2]
        ch_land = B.storm_relative_channels(np.array([self.lats[i]]), np.array([self.lons[j]]),
                                            self.lats, self.lons, terrain["dist_coast_km"], 50.0)
        assert float(ch_land["landfall_flag"][0, i, j]) == 1.0


# ------------------------------------------------- missing log resume/dedup

class TestMissingLogDedup:
    def test_append_mode_dedupes_on_resume(self, tmp_path):
        p = tmp_path / "missing_files.csv"
        log1 = G.MissingLog(p, mode="write")
        log1.add("S1", "X", "gefs_reforecast", "url://a", "HTTPError 404")
        log1.add("S2", "Y", "gefs_ops", "url://b", "missing idx")
        # resumed run: same gap re-encountered -> must NOT duplicate
        log2 = G.MissingLog(p, mode="append")
        log2.add("S1", "X", "gefs_reforecast", "url://a", "HTTPError 404")
        log2.add("S3", "Z", "gefs_reforecast", "url://c", "decode failed")
        assert log2.n == 3
        reasons = [(r["storm_sid"], r["requested"]) for r in log2.rows]
        assert reasons.count(("S1", "url://a")) == 1

    def test_write_mode_resets(self, tmp_path):
        p = tmp_path / "missing_files.csv"
        G.MissingLog(p, mode="write").add("S1", "X", "d", "u", "r")
        log2 = G.MissingLog(p, mode="write")
        assert log2.n == 0


# ------------------------------------------------- GSMaP completeness masks

class TestGsmapCompleteness:
    def test_mask_zero_within_fixture_span_two_beyond(self):
        fixture_lats = np.linspace(4.0, 22.0, 181)
        fixture_lons = np.linspace(115.0, 130.0, 151)
        storm = {"sid": "S1", "name": "X", "peak_time": "2013-11-07 12:00:00",
                 "peak_lat": 11.0, "peak_lon": 125.0, "peak_kmh": 200.0}
        gs = G.synthetic_gsmap(storm, fixture_lats, fixture_lons, lead_max_h=132)
        leads = [12, 24, 120, 138]  # 138h beyond the fixture's accum6 span (ends 132h)
        ch = B.gsmap_channels(gs, leads, fixture_lats, fixture_lons, fixture_lats, fixture_lons)
        m6 = ch["gsmap_accum6_completeness"]
        assert m6.shape == (4, 181, 151)
        assert set(np.unique(m6)) <= {0.0, 2.0}
        assert (m6[:3] == 0.0).all()      # windows aligned to the fixture: complete
        assert (m6[3] == 2.0).all()       # lead 138: no window row -> missing

    def test_true_zero_survives_as_zero_not_nan(self):
        fixture_lats = np.linspace(4.0, 22.0, 181)
        fixture_lons = np.linspace(115.0, 130.0, 151)
        storm = {"sid": "S2", "name": "Y", "peak_time": "2013-11-07 12:00:00",
                 "peak_lat": 11.0, "peak_lon": 125.0, "peak_kmh": 60.0}
        gs = G.synthetic_gsmap(storm, fixture_lats, fixture_lons, lead_max_h=12)
        ch = B.gsmap_channels(gs, [6], fixture_lats, fixture_lons, fixture_lats, fixture_lons)
        a6 = ch["gsmap_accum6"][0].astype(np.float32)
        assert np.isfinite(a6).all()      # zeros stay zeros; no NaN leaking in
        assert (a6 >= 0).all()


# ------------------------------------------------- regrid correctness

class TestRegrid:
    def test_nearest_regrid_preserves_nodes(self):
        src_lats = np.linspace(4.0, 22.0, 73)
        src_lons = np.linspace(115.0, 130.0, 61)
        dst_lats = np.linspace(4.0, 22.0, 181)
        dst_lons = np.linspace(115.0, 130.0, 151)
        field = (src_lats[:, None] + src_lons[None, :]).astype(np.float32)
        out = B.regrid2d(field, src_lats, src_lons, dst_lats, dst_lons)
        assert out.shape == (181, 151)
        # nearest-node value preserved exactly at a node that exists in both grids
        k = int(np.abs(dst_lats - src_lats[36]).argmin())
        m = int(np.abs(dst_lons - src_lons[30]).argmin())
        assert out[k, m] == pytest.approx(field[36, 30], rel=1e-5)
        # monotone ramp stays monotone
        assert np.all(np.diff(out[:, 0]) >= -1e-6)


# ------------------------------------------------- disk-floor guard

class TestDiskFloor:
    def test_passes_when_headroom(self, tmp_path):
        free = G.check_disk_floor(tmp_path, 0.0)
        assert free > 0

    def test_fails_fast_below_floor(self, tmp_path):
        with pytest.raises(RuntimeError, match="DISK FLOOR EXCEEDED"):
            G.check_disk_floor(tmp_path, 1e12)


# ------------------------------------------------- bucket layouts / cutoffs

class TestBucketLayouts:
    def test_ops_member_list_is_31(self):
        members = G.member_list("ops", 31)
        assert members[0] == "gec00" and members[-1] == "gep30" and len(members) == 31

    def test_reforecast_member_list_is_5(self):
        assert G.member_list("reforecast", 5) == ["c00", "p01", "p02", "p03", "p04"]

    def test_key_layouts(self):
        assert G.ref_file_key("cape_sfc", "2013110600", "p02") == (
            "GEFSv12/reforecast/2013/2013110600/p02/Days:1-10/cape_sfc_2013110600_p02.grib2")
        assert G.ops_file_key("gep07", "2025090100", 48) == (
            "gefs.20250901/00/atmos/pgrb2ap5/gep07.t00z.pgrb2a.0p50.f048")
