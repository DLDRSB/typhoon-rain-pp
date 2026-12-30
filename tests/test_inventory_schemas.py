"""Inventory / alignment report schema checks (fully offline)."""

from __future__ import annotations

import json

import pytest

from src.common.config import mini_yaml
from src.inventory import probe_gefsv12 as P
from src.inventory import verify_gsmap as G


class TestProbeSchema:
    def test_mock_probe_report_schema(self, tmp_path, mock_inventory_json, cfg_path):
        rc = P.main(["--config", str(cfg_path), "--mock-inventory", str(mock_inventory_json),
                     "--out-dir", str(tmp_path)])
        assert rc == 0
        data = json.loads((tmp_path / "gefsv12_inventory.json").read_text(encoding="utf-8"))
        assert data["mode"] == "mock"
        assert data["reforecast"]["status"] == "ok"

        channels = {c["channel"]: c for c in data["reforecast"]["channels"]}
        expected = {"ugrd_10m", "vgrd_10m", "tmp_2m", "ugrd_pres", "vgrd_pres",
                    "tmp_pres", "cape_sfc", "apcp_sfc"}
        assert expected == set(channels)
        assert all(c["status"] == "FOUND" for c in channels.values())

        grid = data["reforecast"]["grid"]
        assert grid["status"] == "FOUND" and grid["resolution_deg"] == 0.5

        lt = data["reforecast"]["lead_times"]
        assert lt["status"] == "FOUND" and lt["inferred_step_hours"] == 3
        assert lt["covers_required_leads"] is True

        acc = data["reforecast"]["apcp_accumulation"]
        assert acc["status"] == "FOUND"
        assert [0, 3] in acc["windows"] and [3, 6] in acc["windows"]
        assert acc["reset_interval_hours"] == 3

        assert data["checklist_summary"]["missing"] == 0
        assert data["checklist_summary"]["ambiguous"] == 0
        assert data["reproducer"]  # always recorded

    def test_probe_md_contains_flags_and_reproducer(self, tmp_path, mock_inventory_json, cfg_path):
        P.main(["--config", str(cfg_path), "--mock-inventory", str(mock_inventory_json),
                "--out-dir", str(tmp_path)])
        md = (tmp_path / "gefsv12_inventory.md").read_text(encoding="utf-8")
        assert "MISSING" in md and "AMBIGUOUS" in md  # flag vocabulary present
        assert "python -m src.inventory.probe_gefsv12" in md
        assert "aws s3 ls" in md and "noaa-gefs-retrospective" in md

    def test_ambiguous_when_var_present_but_level_wrong(self, tmp_path, mock_inventory_json,
                                                        cfg_path):
        payload = json.loads(mock_inventory_json.read_text(encoding="utf-8"))
        payload["rows"] = [r for r in payload["rows"]
                           if not (r["search_string"].startswith(":VGRD:10 m"))]
        broken = tmp_path / "broken_mock.json"
        broken.write_text(json.dumps(payload), encoding="utf-8")
        rc = P.main(["--config", str(cfg_path), "--mock-inventory", str(broken),
                     "--out-dir", str(tmp_path)])
        assert rc == 0
        data = json.loads((tmp_path / "gefsv12_inventory.json").read_text(encoding="utf-8"))
        ch = {c["channel"]: c for c in data["reforecast"]["channels"]}
        assert ch["vgrd_10m"]["status"] == "AMBIGUOUS"   # VGRD exists, only at 850 mb
        assert ch["vgrd_pres"]["status"] == "FOUND"
        assert data["checklist_summary"]["ambiguous"] >= 1

    def test_missing_variable_reported(self, tmp_path, mock_inventory_json, cfg_path):
        payload = json.loads(mock_inventory_json.read_text(encoding="utf-8"))
        payload["rows"] = [r for r in payload["rows"]
                           if not r["search_string"].startswith(":CAPE:")]
        broken = tmp_path / "no_cape.json"
        broken.write_text(json.dumps(payload), encoding="utf-8")
        P.main(["--config", str(cfg_path), "--mock-inventory", str(broken),
                "--out-dir", str(tmp_path)])
        data = json.loads((tmp_path / "gefsv12_inventory.json").read_text(encoding="utf-8"))
        ch = {c["channel"]: c for c in data["reforecast"]["channels"]}
        assert ch["cape_sfc"]["status"] == "MISSING"

    def test_blocked_probe_still_writes_reproducer(self, tmp_path, cfg_path, monkeypatch):
        monkeypatch.setattr(P, "try_herbie",
                            lambda *a, **k: (None, "simulated network block"))
        monkeypatch.setattr(P, "try_s3",
                            lambda *a, **k: (None, "simulated network block", None))
        rc = P.main(["--config", str(cfg_path), "--out-dir", str(tmp_path)])
        assert rc == 0
        data = json.loads((tmp_path / "gefsv12_inventory.json").read_text(encoding="utf-8"))
        assert data["mode"] == "blocked"
        assert data["reforecast"]["status"] == "blocked"
        assert all(c["status"] == "MISSING" for c in data["reforecast"]["channels"])
        md = (tmp_path / "gefsv12_inventory.md").read_text(encoding="utf-8")
        assert "Reproducer commands" in md and "aws s3 ls" in md


class TestGsmapSchema:
    def test_synthetic_check_report(self, tmp_path, cfg_path):
        rc = G.main(["--config", str(cfg_path), "--synthetic-check", "--out-dir", str(tmp_path)])
        assert rc == 0
        data = json.loads((tmp_path / "gsmap_alignment.json").read_text(encoding="utf-8"))
        assert data["mode"] == "synthetic"

        ts = data["timestamps"]
        assert "2018-09-13T05:00:00+00:00" in ts["gaps"]           # injected gap found
        assert ts["off_hour_timestamps"] == ["2018-09-13T05:30:00+00:00"]
        assert ts["status"] == "AMBIGUOUS"

        grid = data["grid"]
        assert grid["status"] == "FOUND"
        assert (grid["n_lat"], grid["n_lon"]) == (181, 151)        # 0.1 deg crop
        assert grid["lat_extent"] == [4.0, 22.0] and grid["lon_extent"] == [115.0, 130.0]

        # strict vs tolerant aggregation on the synthetic day
        agg = {a["window"]: a for a in data["aggregation"]}
        w00 = agg["00:00 +3h"]["strict (max_missing=0)"]
        assert w00["status"] == "ok" and w00["rain_mm_total"] == pytest.approx(9.9, abs=1e-6)
        w03 = agg["03:00 +3h"]["strict (max_missing=0)"]
        assert w03["status"] == "incomplete->nan" and w03["rain_mm_total"] is None
        w03t = agg["03:00 +3h"]["tolerant (max_missing=1)"]
        assert w03t["status"] == "ok" and w03t["rain_mm_total"] == pytest.approx(15.3, abs=1e-6)
        w06 = agg["00:00 +6h"]["strict (max_missing=0)"]
        assert w06["status"] == "incomplete->nan"

        flags = {f["flag"] for f in data["flags"]}
        assert {"GAP_DETECTED", "OFF_HOUR_FILE_REJECTED", "TRUE_ZERO_OK",
                "NAN_PIXELS_TRACKED"} <= flags
        assert data["real_data"]["status"] == "blocked"  # bulk ingestion out of scope

    def test_alignment_md_sections(self, tmp_path, cfg_path):
        G.main(["--config", str(cfg_path), "--synthetic-check", "--out-dir", str(tmp_path)])
        md = (tmp_path / "gsmap_alignment.md").read_text(encoding="utf-8")
        for section in ("Timestamp & gap conventions", "Domain cropping",
                        "accumulation rules", "True zeros vs NaN", "Flags"):
            assert section in md
        assert "NaN" in md and "115-130E" in md

    def test_no_input_is_usage_error(self, tmp_path, cfg_path):
        rc = G.main(["--config", str(cfg_path), "--out-dir", str(tmp_path)])
        assert rc == 2

    def test_real_dir_with_gap(self, tmp_path, cfg_path):
        names = [f"gsmap_gpv.20180913.{h:02d}00.v8.dat.gz" for h in range(24) if h != 5]
        d = tmp_path / "sample_day"
        d.mkdir()
        for n in names:
            (d / n).write_bytes(b"x")
        rc = G.main(["--config", str(cfg_path), "--manifest-or-dir", str(d),
                     "--out-dir", str(tmp_path)])
        assert rc == 0
        data = json.loads((tmp_path / "gsmap_alignment.json").read_text(encoding="utf-8"))
        assert data["mode"] == "real"
        assert data["timestamps"]["gaps"] == ["2018-09-13T05:00:00+00:00"]
        assert data["grid"]["status"] == "AMBIGUOUS"  # no grid metadata supplied


class TestConfigParsing:
    def test_mini_parser_agrees_with_pyyaml(self, repo_cfg):
        pytest.importorskip("yaml")
        import yaml

        text = (__import__("pathlib").Path(__file__).resolve().parents[1]
                / "config.yaml").read_text(encoding="utf-8")
        assert mini_yaml(text) == yaml.safe_load(text)
