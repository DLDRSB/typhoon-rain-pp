"""Wind conversion, PAGASA categories, domain filtering, and split integrity."""

from __future__ import annotations

import json

import pytest

from src.splits import build_ibtracs_splits as B


# ------------------------------------------------------- wind conversion

class TestWindConversion:
    def test_kt_to_10min_formula(self, repo_cfg):
        factor = repo_cfg["ibtracs"]["wind_1min_to_10min_factor"]
        assert B.kt_to_10min_kmh(100, factor) == pytest.approx(100 * 1.852 * factor)

    def test_gt_185_kmh_not_clipped(self, repo_cfg):
        """140 kt -> ~228 km/h: must survive untouched (no 185 km/h clip)."""
        v = B.apply_intensity_ceiling(
            B.kt_to_10min_kmh(140, 0.88), repo_cfg["ibtracs"]["intensity_ceiling_kmh"])
        assert v == pytest.approx(228.17, abs=0.05)
        assert v > 185.0

    def test_ceiling_300_kmh(self):
        assert B.apply_intensity_ceiling(309.65, 300.0) == 300.0
        assert B.apply_intensity_ceiling(299.9, 300.0) == pytest.approx(299.9)

    def test_missing_wind_stays_none(self):
        assert B.kt_to_10min_kmh(None, 0.88) is None
        assert B.apply_intensity_ceiling(None, 300.0) is None

    def test_clip_185_forbidden(self, repo_cfg):
        assert repo_cfg["ibtracs"]["clip_185_kmh"] is False
        with pytest.raises(ValueError):
            B.apply_intensity_ceiling(200.0, 300.0, clip_185=True)


# ------------------------------------------------------ PAGASA categories

class TestPagasaCategories:
    def test_boundaries(self, repo_cfg):
        th = repo_cfg["ibtracs"]["pagasa_thresholds_kmh"]
        cases = {
            0.0: "TD", 60.0: "TD", 60.1: "TS", 88.0: "TS", 89.0: "STS",
            117.0: "STS", 118.0: "TY", 170.0: "TY", 170.5: "STY", 300.0: "STY",
        }
        for kmh, cat in cases.items():
            assert B.pagasa_category(kmh, th) == cat, kmh

    def test_unknown_for_missing(self, repo_cfg):
        assert B.pagasa_category(None, repo_cfg["ibtracs"]["pagasa_thresholds_kmh"]) == "UNKNOWN"


# ---------------------------------------------------------- domain filter

class TestDomain:
    def test_inclusive_edges(self, repo_cfg):
        d = repo_cfg["domain"]
        assert B.in_domain(4.0, 115.0, d)
        assert B.in_domain(22.0, 130.0, d)

    def test_outside(self, repo_cfg):
        d = repo_cfg["domain"]
        assert not B.in_domain(3.9, 120.0, d)
        assert not B.in_domain(22.1, 120.0, d)
        assert not B.in_domain(15.0, 114.9, d)
        assert not B.in_domain(15.0, 130.1, d)
        assert not B.in_domain(None, 120.0, d)

    def test_no_anchor_bias(self, repo_cfg):
        """Eastern Visayas anchor would be ~10.5-12.5N, 124-126.5E: points
        elsewhere in the full box must pass, and the config anchor is null."""
        d = repo_cfg["domain"]
        assert d["anchor_filter"] is None
        assert B.in_domain(6.0, 116.5, d)      # Mindanao / south
        assert B.in_domain(20.0, 128.0, d)     # far north-east
        assert B.in_domain(5.5, 125.0, d)      # Davao Gulf


# ---------------------------------------------------------- split build

@pytest.fixture(scope="module")
def built(tmp_path_factory, repo_cfg, cfg_path, sample_ibtracs_csv):
    out = tmp_path_factory.mktemp("splits")
    rc = B.main(["--config", str(cfg_path), "--input-csv", str(sample_ibtracs_csv),
                 "--out-dir", str(out)])
    assert rc == 0
    return out


def _load(built, name):
    with open(built / name, "r", encoding="utf-8", newline="") as fh:
        return list(__import__("csv").DictReader(fh))


class TestSplitArtifacts:
    EXPECTED = {
        "train_2000_2015.csv", "val_2016_2017.csv", "test_2018_2019.csv",
        "ops_2021_2026.csv", "splits_summary.json",
    }

    def test_all_files_exist(self, built):
        assert self.EXPECTED.issubset({p.name for p in built.iterdir()})

    def test_zero_sid_overlap(self, built):
        sets = []
        for name in sorted(self.EXPECTED - {"splits_summary.json"}):
            sets.append({r["sid"] for r in _load(built, name)})
        for i in range(len(sets)):
            for j in range(i + 1, len(sets)):
                assert not (sets[i] & sets[j])

    def test_strict_year_membership(self, built, repo_cfg):
        sc = repo_cfg["splits"]
        for split, fname in (("train", "train_2000_2015.csv"), ("val", "val_2016_2017.csv"),
                             ("test", "test_2018_2019.csv"), ("ops", "ops_2021_2026.csv")):
            span = sc[split]
            for r in _load(built, fname):
                assert span["start_year"] <= int(r["season"]) <= span["end_year"]

    def test_ops_after_gefs11_cutoff(self, built):
        for r in _load(built, "ops_2021_2026.csv"):
            assert r["iso_time"] >= "2020-09-23"

    def test_2020_storm_unassigned(self, built):
        summary = json.loads((built / "splits_summary.json").read_text(encoding="utf-8"))
        unassigned_sids = {u["sid"] for u in summary["unassigned_storms"]["items"]}
        assert "2020197" in unassigned_sids
        for fname in self.EXPECTED - {"splits_summary.json"}:
            assert "2020197" not in {r["sid"] for r in _load(built, fname)}

    def test_out_of_domain_storms_dropped(self, built):
        summary = json.loads((built / "splits_summary.json").read_text(encoding="utf-8"))
        dropped = {d["sid"] for d in summary["dropped_storms_outside_domain"]["items"]}
        assert dropped == {"2018301", "2017224"}  # Atlantic + west-of-box
        for fname in self.EXPECTED - {"splits_summary.json"}:
            assert "2018301" not in {r["sid"] for r in _load(built, fname)}

    def test_storm_kept_if_any_point_in_bbox(self, built):
        """Haiyan starts at 139.1E (outside); storm must still be kept."""
        rows = [r for r in _load(built, "train_2000_2015.csv") if r["sid"] == "2013289"]
        assert len(rows) == 3
        flags = [r["in_bbox"] for r in rows]
        assert flags == ["false", "true", "true"]

    def test_ceiling_applied_and_185_not_clipped(self, built):
        haiyan = [r for r in _load(built, "train_2000_2015.csv") if r["sid"] == "2013289"]
        caps = [float(r["wind_10min_kmh_capped"]) for r in haiyan if r["wind_10min_kmh_capped"]]
        assert max(caps) == 300.0                     # 190 kt -> 309.65 -> capped
        mangkhut = _load(built, "test_2018_2019.csv")
        vals = [float(r["wind_10min_kmh_capped"]) for r in mangkhut]
        assert any(185.0 < v < 300.0 for v in vals)   # 203.72 / 211.87 survive

    def test_category_histograms(self, built):
        summary = json.loads((built / "splits_summary.json").read_text(encoding="utf-8"))
        train = summary["splits"]["train"]["pagasa_point_histogram_in_bbox"]
        assert train.get("STY") == 2 and train.get("STS") == 1
        ops = summary["splits"]["ops"]["pagasa_point_histogram_in_bbox"]
        assert ops == {"STY": 1, "TD": 1, "TY": 1, "UNKNOWN": 1}

    def test_summary_counts_match_csvs(self, built):
        summary = json.loads((built / "splits_summary.json").read_text(encoding="utf-8"))
        for split, fname in (("train", "train_2000_2015.csv"), ("val", "val_2016_2017.csv"),
                             ("test", "test_2018_2019.csv"), ("ops", "ops_2021_2026.csv")):
            assert summary["splits"][split]["n_points"] == len(_load(built, fname))
        assert summary["total_storms"] == 7
        assert summary["total_points"] == 13

    def test_missing_winds_are_unknown_not_zero(self, built):
        complex_rows = [r for r in _load(built, "ops_2021_2026.csv")
                        if r["storm_name"] == "COMPLEX"]
        assert complex_rows
        assert all(r["pagasa_category"] == "UNKNOWN" for r in complex_rows)
        assert all(r["usa_wind_1min_kt"] == "" for r in complex_rows)

    def test_validate_only_passes(self, built, repo_cfg, cfg_path, capsys):
        rc = B.main(["--config", str(cfg_path), "--out-dir", str(built), "--validate-only"])
        assert rc == 0
        assert "VALIDATION PASS" in capsys.readouterr().out


# ------------------------------------------------------ assertion helpers

class TestHardAssertions:
    def _rows(self, sid, season, iso="2013-08-01 00:00:00"):
        return [{"sid": sid, "season": season, "iso_time": iso,
                 "pagasa_category": "TY", "in_bbox": True}]

    def test_overlap_raises(self):
        rows = {"train": self._rows("S1", 2013), "val": self._rows("S1", 2016)}
        with pytest.raises(AssertionError):
            B.assert_no_sid_overlap(rows)

    def test_year_leakage_raises(self):
        rows = {"train": self._rows("S1", 2013), "val": self._rows("S2", 2013)}
        with pytest.raises(AssertionError):
            B.assert_strict_years(rows, {"train": {"start_year": 2000, "end_year": 2015},
                                         "val": {"start_year": 2016, "end_year": 2017},
                                         "test": {"start_year": 2018, "end_year": 2019},
                                         "ops": {"start_year": 2021, "end_year": 2026}})

    def test_ops_pre_cutoff_raises(self):
        rows = {"ops": self._rows("S1", 2021, "2019-08-01 00:00:00")}
        with pytest.raises(AssertionError):
            B.assert_ops_cutoff(rows, "2020-09-23")
