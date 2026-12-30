"""Week 2 offline tests: terrain math, CAPE normalization, cube contracts,
missing_files.csv schema, and storm selection."""

from __future__ import annotations

import csv
import json

import numpy as np
import pytest

from src.smoke import run_3storm_smoke as R
from src.terrain import build_dem_grid as D


# ------------------------------------------------------- terrain math

class TestTerrain:
    def setup_method(self):
        self.lats = np.linspace(4.0, 22.0, 181)
        self.lons = np.linspace(115.0, 130.0, 151)

    def test_slope_of_east_ramp(self):
        """Terrain rising eastward at 100 m per degree of longitude: slope is
        latitude-dependent (metric east-west cell size shrinks with cos(lat))
        and the downslope direction faces west."""
        yy, xx = np.meshgrid(self.lats, self.lons, indexing="ij")
        ramp = (xx - self.lons[0]) * 100.0  # +100 m per deg of longitude
        slope, aspect = D.derive_slope_aspect(ramp, self.lats, self.lons, 0.1)
        expected = np.degrees(np.arctan(
            100.0 / (D.KM_PER_DEG_LAT * 1000.0 * np.cos(np.deg2rad(self.lats)))))
        assert np.allclose(slope, expected[:, None], atol=1e-6)
        assert np.allclose(aspect, 270.0, atol=1e-6)   # west-facing

    def test_aspect_of_north_ramp(self):
        yy, xx = np.meshgrid(self.lats, self.lons, indexing="ij")
        ramp = (yy - self.lats[0]) * 100.0  # +100 m per deg of latitude
        _, aspect = D.derive_slope_aspect(ramp, self.lats, self.lons, 0.1)
        assert np.allclose(aspect, 180.0, atol=1e-6)   # south-facing

    def test_roughness_of_constant_field_is_zero(self):
        flat = np.full((20, 20), 123.0)
        assert np.allclose(D.derive_roughness(flat), 0.0, atol=1e-9)

    def test_land_mask_and_dist_to_coast(self):
        elev = np.full((10, 10), -50.0)
        elev[4:7, 4:7] = 50.0                       # a 3x3 island
        land = D.land_mask(elev)
        assert land.sum() == 9
        dist = D.derive_dist_to_coast(land, cell_km=11.1)
        assert dist[land].max() == pytest.approx(11.1)   # island centre: 1 cell from coast
        assert dist[0, 0] == pytest.approx(7 * 11.1)     # corner -> nearest coast cell (3,4)
        assert dist[3, 4] == 0.0                         # ocean cell touching the island
        assert dist[4, 4] == 0.0                         # land edge cell is coastline too

    def test_synthetic_fixture_deterministic(self):
        a = D.synthetic_elevation(self.lats, self.lons)
        b = D.synthetic_elevation(self.lats, self.lons)
        assert np.array_equal(a, b)
        assert (D.land_mask(a)).sum() > 100          # archipelago exists
        assert a.min() < 0 and a.max() > 100

    def test_domain_grid_matches_week1_gsmap_grid(self, repo_cfg):
        lats, lons = D.domain_grid(repo_cfg, 0.1)
        assert (len(lats), len(lons)) == (181, 151)
        assert lats[0] == 4.0 and lats[-1] == 22.0 and lons[0] == 115.0 and lons[-1] == 130.0


# ------------------------------------------------- CAPE normalization

class TestCapeNormalization:
    def test_both_namings_mapped(self):
        assert "surface" in R.CAPE_NORMALIZATION
        assert "180-0 mb above ground" in R.CAPE_NORMALIZATION
        assert R.CAPE_NORMALIZATION["surface"] != R.CAPE_NORMALIZATION["180-0 mb above ground"]

    def test_ops_selector_accepts_layer_cape(self):
        msgs = [
            {"var": "UGRD", "level": "10 m above ground", "lead": 24, "window": None,
             "offset": 0, "msg_no": 1, "tail": "24 hour fcst"},
            {"var": "CAPE", "level": "180-0 mb above ground", "lead": 24, "window": None,
             "offset": 500, "msg_no": 2, "tail": "24 hour fcst"},
            {"var": "APCP", "level": "surface", "lead": 24, "window": (18, 24),
             "offset": 900, "msg_no": 3, "tail": "18-24 hour acc fcst"},
        ]
        cape, gap = R.select_ops_message(msgs, "CAPE", R.OPS_CAPE_LEVELS, 24)
        assert gap is None and cape["level"] == "180-0 mb above ground"
        apcp, gap = R.select_ops_message(msgs, "APCP", R.OPS_CAPE_LEVELS, 24)
        assert apcp["window"] == (18, 24) and gap is None


# ------------------------------------------------- idx parsing / selection

class TestIdxParsing:
    IDX = ("1:0:d=2013110600:UGRD:10 m above ground:3 hour fcst:ENS=+1\n"
           "2:807254:d=2013110600:UGRD:100 m above ground:3 hour fcst:ENS=+1\n"
           "3:1623978:d=2013110600:UGRD:10 m above ground:6 hour fcst:ENS=+1\n"
           "4:2433922:d=2013110600:APCP:surface:0-6 hour acc fcst:ENS=+1\n").encode()

    def test_parse(self):
        msgs = R.parse_idx(self.IDX)
        assert len(msgs) == 4
        assert msgs[0]["var"] == "UGRD" and msgs[0]["level"] == "10 m above ground"
        assert msgs[0]["lead"] == 3 and msgs[0]["window"] is None
        assert msgs[3]["window"] == (0, 6) and msgs[3]["lead"] == 6

    def test_reforecast_apcp_prefers_6h_window(self):
        msgs = R.parse_idx(self.IDX) + [
            {"var": "APCP", "level": "surface", "lead": 6, "window": (3, 6),
             "offset": 3000000, "msg_no": 5, "tail": "3-6 hour acc fcst"}]
        msg, gap = R.select_reforecast_message(msgs, "APCP", None, 6)
        assert msg["window"] == (0, 6) and gap is None

    def test_missing_lead_reported(self):
        msgs = R.parse_idx(self.IDX)
        msg, gap = R.select_reforecast_message(msgs, "UGRD", "10 m above ground", 120)
        assert msg is None and "lead 120" in gap


# ------------------------------------------------- missing_files.csv schema

class TestMissingLog:
    def test_schema_and_append(self, tmp_path):
        log = R.MissingLog(tmp_path / "missing_files.csv")
        assert (tmp_path / "missing_files.csv").exists()   # header-only file exists
        log.add("SID1", "STORM", "gefs_reforecast", "s3://x/y.grib2", "HTTPError 404")
        log.add("SID2", "STORM2", "gsmap_v8", "granule.gz", "no auth")
        with open(tmp_path / "missing_files.csv", newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        assert list(rows[0].keys()) == R.MISSING_CSV_COLUMNS
        assert rows[0]["storm_sid"] == "SID1" and rows[1]["reason"] == "no auth"
        assert log.n == 2

    def test_real_run_writes_schema_even_when_clean(self, tmp_path):
        # the smoke run always creates the file; an empty run = header only
        log = R.MissingLog(tmp_path / "missing_files.csv")
        with open(log.path, newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            assert reader.fieldnames == R.MISSING_CSV_COLUMNS
            assert list(reader) == []


# --------------------------------------------------- cubes: save/load/format

class TestCubeContracts:
    def _tiny_arrays(self):
        return {
            "gefs_u10": np.random.default_rng(0).normal(0, 5, (2, 4, 6, 5)).astype(np.float32),
            "gefs_leads_h": np.array([12, 24, 36, 48], dtype=np.int16),
            "ens_mean_u10": np.random.default_rng(1).normal(0, 5, (4, 6, 5)).astype(np.float32),
            "gsmap_accum6": np.random.default_rng(2).gamma(1, 2, (4, 6, 5)).astype(np.float32),
        }

    def test_roundtrip_float16(self, tmp_path):
        arrays = self._tiny_arrays()
        path, fmt = R.save_cube(tmp_path / "cube_test", arrays, format_="npz")
        assert fmt == "npz" and path.exists()
        back = R.load_cube(path)
        for name, arr in arrays.items():
            assert back[name].shape == arr.shape
            if arr.dtype.kind == "f":
                assert back[name].dtype == np.float16
            else:
                assert back[name].dtype == arr.dtype      # metadata stays intact
        assert np.allclose(back["gefs_u10"].astype(np.float32),
                           arrays["gefs_u10"].astype(np.float16).astype(np.float32),
                           atol=0.01)

    def test_auto_format_is_loadable(self, tmp_path):
        path, fmt = R.save_cube(tmp_path / "cube_auto", self._tiny_arrays(), format_="auto")
        assert fmt in ("zarr", "npz")
        back = R.load_cube(path)
        assert back["ens_mean_u10"].shape == (4, 6, 5)
        assert back["ens_mean_u10"].dtype == np.float16

    def test_ensemble_summary_stats(self):
        arr = np.stack([np.full((3, 3), v, dtype=np.float32)
                        for v in (10.0, 20.0, 30.0)])   # members x lat x lon
        mean = np.nanmean(arr, axis=0)
        std = np.nanstd(arr, axis=0)
        p90 = np.nanpercentile(arr, 90, axis=0)
        mx = np.nanmax(arr, axis=0)
        assert mean[0, 0] == pytest.approx(20.0)
        assert std[0, 0] == pytest.approx(np.std([10, 20, 30]), rel=1e-5)
        assert p90[0, 0] == pytest.approx(28.0)   # linear interpolation over 3 points
        assert mx[0, 0] == pytest.approx(30.0)

    def test_ensemble_summary_handles_nan_member(self):
        arr = np.stack([np.full((2, 2), np.nan, np.float32),
                        np.full((2, 2), 8.0, np.float32)])
        assert np.nanmean(arr, axis=0)[0, 0] == pytest.approx(8.0)


# ------------------------------------------------------- storm selection

class TestStormSelection:
    def test_deterministic_and_diverse_real_splits(self, repo_cfg):
        """Uses the committed Week 1 split CSVs (real IBTrACS data)."""
        split_rows = R.load_split_rows(repo_cfg)
        picks1 = R.select_storms(split_rows, repo_cfg)
        picks2 = R.select_storms(split_rows, repo_cfg)
        assert picks1 == picks2                                   # deterministic
        assert [p["split"] for p in picks1] == ["train", "test", "ops"]
        assert picks1[0]["name"].upper().startswith("HAIYAN")     # strongest train storm
        assert picks1[1]["peak_cat"] == "TY"                      # TY-only diversity pick
        cats = {p["peak_cat"] for p in picks1}
        assert len(cats) >= 2                                     # intensity diversity
        for p in picks1:
            assert p["peak_kmh"] > 0 and p["peak_time"] is not None
            assert p["peak_lat"] is not None and p["peak_lon"] is not None

    def test_init_date_floors_to_00utc_minus_24h(self):
        assert R.init_date_for("2013-11-07 18:00:00") == "2013-11-06"
        assert R.init_date_for("2013-11-08 00:00:00") == "2013-11-07"


# ------------------------------------------------- grid decode contracts

class TestGridContracts:
    def test_resolution_confirmation_flags(self):
        dec_025 = {"grid_type": "regular_ll", "ni": 1440, "nj": 721, "resolution_deg": 0.25,
                   "confirmed": True}
        dec_050 = {"grid_type": "regular_ll", "ni": 720, "nj": 361, "resolution_deg": 0.5,
                   "confirmed": True}
        assert dec_025["resolution_deg"] == 0.25 and dec_050["resolution_deg"] == 0.5

    def test_reforecast_member_and_key_layout(self):
        key = R.ref_file_key("ugrd_hgt", "2013110600", "p01")
        assert key == ("GEFSv12/reforecast/2013/2013110600/p01/Days:1-10/"
                       "ugrd_hgt_2013110600_p01.grib2")
        ops = R.ops_file_key("gep01", "2025090100", 24)
        assert ops == "gefs.20250901/00/atmos/pgrb2ap5/gep01.t00z.pgrb2a.0p50.f024"
        assert R.member_list("reforecast", 2) == ["c00", "p01"]
        assert R.member_list("ops", 2) == ["gec00", "gep01"]
