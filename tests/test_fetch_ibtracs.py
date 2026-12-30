"""fetch_ibtracs: offline fixture caching, manifest/checksum integrity, fallback."""

from __future__ import annotations

import copy
import json

from src.splits import fetch_ibtracs as F


def _read_manifest(out_dir):
    return json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))


class TestOfflineFixture:
    def test_fixture_stages_file_and_manifest(self, tmp_path, sample_ibtracs_csv, cfg_path):
        rc = F.main(["--config", str(cfg_path), "--out-dir", str(tmp_path),
                     "--offline-fixture", str(sample_ibtracs_csv)])
        assert rc == 0
        man = _read_manifest(tmp_path)
        assert man["status"] == "ok" and man["dataset"].startswith("ibtracs_")
        entry = man["files"][0]
        assert entry["http_status"] == "fixture"
        assert entry["bytes"] == sample_ibtracs_csv.stat().st_size
        assert entry["sha256"] == F.sha256_file(sample_ibtracs_csv)
        assert (tmp_path / "checksums.txt").read_text(encoding="utf-8").startswith(entry["sha256"])
        # atomic: no temp leftovers
        assert not list(tmp_path.glob("*.part")) and not list(tmp_path.glob("*.tmp"))

    def test_cache_skips_second_fetch(self, tmp_path, sample_ibtracs_csv, cfg_path, capsys):
        args = ["--config", str(cfg_path), "--out-dir", str(tmp_path),
                "--offline-fixture", str(sample_ibtracs_csv)]
        assert F.main(args) == 0
        before = (tmp_path / "manifest.json").read_text(encoding="utf-8")
        capsys.readouterr()
        assert F.main(args) == 0
        out = capsys.readouterr().out.lower()
        assert "cache" in out and "skipping download" in out
        assert (tmp_path / "manifest.json").read_text(encoding="utf-8") == before

    def test_force_refetches(self, tmp_path, sample_ibtracs_csv, cfg_path, capsys):
        args = ["--config", str(cfg_path), "--out-dir", str(tmp_path),
                "--offline-fixture", str(sample_ibtracs_csv)]
        assert F.main(args) == 0
        capsys.readouterr()
        assert F.main(args + ["--force"]) == 0
        out = capsys.readouterr().out
        assert "[fixture]" in out  # re-staged, not cached

    def test_missing_fixture_is_usage_error(self, tmp_path, cfg_path):
        rc = F.main(["--config", str(cfg_path), "--out-dir", str(tmp_path),
                     "--offline-fixture", str(tmp_path / "nope.csv")])
        assert rc == 2


class TestFallback:
    def test_fallback_used_when_primary_fails(self, tmp_path, sample_ibtracs_csv, repo_cfg):
        cfg = copy.deepcopy(repo_cfg)
        cfg["ibtracs"]["primary_urls"] = [(tmp_path / "definitely_missing.csv").as_uri()]
        cfg["ibtracs"]["fallback_urls"] = [sample_ibtracs_csv.as_uri()]
        rc = F.run_fetch(cfg, tmp_path, force=True)
        assert rc == 0
        man = _read_manifest(tmp_path)
        entry = man["files"][0]
        assert entry["role"] == "fallback"
        failed = [n for n in man["availability_notes"] if "missing.csv" in n]
        assert failed and "URLError" in failed[0] or "OSError" in failed[0]

    def test_all_candidates_fail_returns_1(self, tmp_path, repo_cfg):
        cfg = copy.deepcopy(repo_cfg)
        cfg["ibtracs"]["primary_urls"] = [(tmp_path / "gone.csv").as_uri()]
        cfg["ibtracs"]["fallback_urls"] = []
        rc = F.run_fetch(cfg, tmp_path, force=True)
        assert rc == 1
        man = _read_manifest(tmp_path)
        assert man["status"] == "failed"
        assert man["files"] == []
        assert man["availability_notes"]  # every attempt is recorded for forensics


class TestDryRun:
    def test_dry_run_writes_nothing(self, tmp_path, sample_ibtracs_csv, cfg_path, capsys):
        rc = F.main(["--config", str(cfg_path), "--out-dir", str(tmp_path),
                     "--dry-run"])
        assert rc == 0
        out = capsys.readouterr().out
        assert "DRY-RUN" in out and "primary" in out and "fallback" in out
        assert list(tmp_path.iterdir()) == []  # nothing written

    def test_candidate_order_primary_then_fallback(self, repo_cfg):
        cands = F.candidate_urls(repo_cfg)
        roles = [c["role"] for c in cands]
        assert roles[0] == "primary"
        assert "fallback" in roles
        assert all(c["url"].startswith("http") for c in cands)
