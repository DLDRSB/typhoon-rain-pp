"""Shared pytest fixtures. No network access is required by any test."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.common.config import load_config  # noqa: E402


@pytest.fixture(scope="session")
def repo_cfg():
    return load_config(REPO_ROOT / "config.yaml")


@pytest.fixture(scope="session")
def cfg_path():
    return REPO_ROOT / "config.yaml"


@pytest.fixture(scope="session")
def sample_ibtracs_csv(tmp_path_factory):
    """Tiny IBTrACS-v04r01-shaped CSV (10 columns, units row, sentinels).

    Covers: storm crossing the box edge, storms fully inside, an Atlantic
    storm outside, a 2020 storm (must be unassigned), missing/-999 winds,
    a 190 kt point (forces the 300 km/h ceiling) and a bad ISO_TIME row.
    """
    content = """SID,SEASON,NUMBER,BASIN,NAME,ISO_TIME,LAT,LON,WMO_WIND,USA_WIND
,,,,,,,,,
2013289,2013,26,WP,HAIYAN,2013-11-06 00:00:00,10.4,139.1,140,140
2013289,2013,26,WP,HAIYAN,2013-11-07 00:00:00,11.0,126.6,150,170
2013289,2013,26,WP,HAIYAN,2013-11-08 00:00:00,10.9,123.5,170,190
2016217,2016,34,WP,HAIMA,2016-10-19 00:00:00,12.6,131.4,80,75
2016217,2016,34,WP,HAIMA,2016-10-20 00:00:00,15.5,124.9,95,110
2017224,2017,44,WP,DAMREY,2017-11-02 00:00:00,12.3,110.5,75,85
2017224,2017,44,WP,DAMREY,2017-11-03 00:00:00,11.0,107.8,65,75
2018272,2018,54,WP,MANGKHUT,2018-09-13 00:00:00,16.5,128.5,90,100
2018272,2018,54,WP,MANGKHUT,2018-09-14 00:00:00,17.2,124.5,105,130
2018272,2018,54,WP,MANGKHUT,2018-09-15 00:00:00,17.8,120.3,110,125
2018301,2018,80,AL,MICHAEL,2018-10-10 00:00:00,29.8,-85.7,90,105
2018301,2018,80,AL,MICHAEL,2018-10-11 00:00:00,33.0,-83.0,70,80
2020197,2020,36,WP,GONI,2020-11-01 00:00:00,14.0,124.0,90,100
2020197,2020,36,WP,GONI,2020-11-02 00:00:00,13.5,119.5,75,85
2021001,2021,1,WP,SUR,2021-01-02 00:00:00,6.5,116.0,30,30
2021043,2021,17,WP,RAI,2021-12-16 00:00:00,9.5,128.0,85,95
2021043,2021,17,WP,RAI,2021-12-17 00:00:00,10.3,122.8,95,105
2021245,2021,30,WP,COMPLEX,2021-09-02 00:00:00,15.0,120.0,,-999
2013259,2013,22,WP,WUTIP,2013-09-16 06:00:00,13.1,119.2,60,65
2013259,2013,22,WP,WUTIP,,12.0,118.0,55,60
"""
    p = tmp_path_factory.mktemp("fixtures") / "ibtracs_sample.csv"
    p.write_text(content, encoding="utf-8")
    return p


@pytest.fixture()
def mock_inventory_json():
    """Committed mock GEFSv12 reforecast inventory (gep01, 0p50, 2013-11-06).

    Mimics a Herbie .inventory() snapshot: 10 m winds, 2 m temperature,
    pressure-level U/V/T, surface CAPE, and APCP accumulation windows
    (3-h plus 6-h) over sparse lead times. Lives in tests/fixtures so the
    same file can be used for CLI demos on air-gapped machines.
    """
    p = REPO_ROOT / "tests" / "fixtures" / "mock_gefsv12_inventory.json"
    assert p.exists(), f"missing fixture file: {p}"
    return p
