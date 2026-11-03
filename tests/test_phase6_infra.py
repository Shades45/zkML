"""Tests for the SRS cache, the retry logic and the guard timeout. They need no EZKL installation."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments")]
from frameworks import ezkl_worker as w  # noqa: E402
import guard  # noqa: E402


def _writer(content=b"srs-bytes", calls=None):
    def download(dest: Path) -> None:
        if calls is not None:
            calls.append(1)
        dest.write_bytes(content)
    return download


def test_first_download_is_recorded_and_cached(tmp_path):
    hashes = tmp_path / "hashes.json"
    info = w.fetch_srs(_writer(), tmp_path / "out.srs", 15, str(tmp_path / "cache"), str(hashes), sleep=lambda s: None)
    assert info["source"] == "download" and info["hash_check"] == "recorded"
    assert (tmp_path / "cache" / "kzg15.srs").exists()
    assert json.loads(hashes.read_text())["kzg15.srs"] == info["sha256"]


def test_second_call_uses_cache_and_verifies_hash(tmp_path):
    args = (15, str(tmp_path / "cache"), str(tmp_path / "hashes.json"))
    w.fetch_srs(_writer(), tmp_path / "a.srs", *args, sleep=lambda s: None)
    calls = []
    info = w.fetch_srs(_writer(calls=calls), tmp_path / "b.srs", *args, sleep=lambda s: None)
    assert info["source"] == "cache" and info["hash_check"] == "verified" and calls == []
    assert (tmp_path / "b.srs").read_bytes() == b"srs-bytes"


def test_download_is_retried_with_growing_pauses(tmp_path):
    state = {"n": 0}
    pauses = []

    def flaky(dest):
        state["n"] += 1
        if state["n"] < 3:
            raise RuntimeError("Failed to get srs: network down")
        dest.write_bytes(b"ok")

    info = w.fetch_srs(flaky, tmp_path / "o.srs", 15, None, None, retries=4, sleep=pauses.append)
    assert info["attempts"] == 3 and pauses == [2, 4]


def test_all_retries_failing_raises_and_leaves_no_file(tmp_path):
    def broken(dest):
        raise RuntimeError("network down")

    with pytest.raises(RuntimeError, match="failed after 3 attempts"):
        w.fetch_srs(broken, tmp_path / "o.srs", 15, None, None, retries=3, sleep=lambda s: None)
    assert not (tmp_path / "o.srs").exists()


def test_hash_mismatch_is_fatal_and_removes_the_files(tmp_path):
    hashes = tmp_path / "hashes.json"
    hashes.write_text(json.dumps({"kzg15.srs": "0" * 64}))
    with pytest.raises(RuntimeError, match="SRS HASH MISMATCH"):
        w.fetch_srs(_writer(), tmp_path / "o.srs", 15, str(tmp_path / "cache"), str(hashes), sleep=lambda s: None)
    assert not (tmp_path / "o.srs").exists() and not (tmp_path / "cache" / "kzg15.srs").exists()


def test_different_logrows_are_hashed_separately(tmp_path):
    hashes = tmp_path / "h.json"
    w.fetch_srs(_writer(b"a"), tmp_path / "a.srs", 15, None, str(hashes), sleep=lambda s: None)
    w.fetch_srs(_writer(b"b"), tmp_path / "b.srs", 17, None, str(hashes), sleep=lambda s: None)
    assert set(json.loads(hashes.read_text())) == {"kzg15.srs", "kzg17.srs"}


def test_guard_timeout_kills_a_long_job():
    r = guard.run_guarded([sys.executable, "-c", "import time; time.sleep(60)"], use_systemd=False, timeout_s=2, interval_s=0.2)
    assert r["timed_out"] is True and r["valid"] is False and r["wall_s"] < 20
    assert any("timeout" in reason for reason in r["invalid_reasons"])
    assert r["killed_suspected"] is False        # a timeout is not reported as a memory kill


def test_guard_without_timeout_is_unchanged():
    r = guard.run_guarded([sys.executable, "-c", "pass"], use_systemd=False)
    assert r["timed_out"] is False and r["returncode"] == 0


def test_oversized_srs_download_is_refused_but_cache_is_allowed(tmp_path):
    calls = []
    with pytest.raises(RuntimeError, match="not downloading"):
        w.fetch_srs(_writer(calls=calls), tmp_path / "o.srs", 24, None, None, max_mb=1000, sleep=lambda s: None)
    assert calls == []                                    # nothing was downloaded
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "kzg24.srs").write_bytes(b"cached")
    info = w.fetch_srs(_writer(calls=calls), tmp_path / "p.srs", 24, str(cache), None, max_mb=1000, sleep=lambda s: None)
    assert info["source"] == "cache"


def test_srs_size_estimate_matches_the_observed_logrows_15_file():
    assert w.estimated_srs_mb(15) == pytest.approx(4.19, abs=0.01)
    assert w.estimated_srs_mb(23) > 1000 > w.estimated_srs_mb(22)
