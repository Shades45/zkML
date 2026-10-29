"""Unit tests for experiments/guard.py. Run with:  pytest tests -q"""
import os
import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import guard  # noqa: E402

EXPECTED_KEYS = {
    "cmd", "mem_limit_gb", "limit_enforced", "returncode", "wall_s", "peak_rss_mb",
    "swap_before_mb", "swap_max_mb", "swap_increase_mb", "cpu_temp_start_c", "cpu_temp_max_c",
    "cpu_freq_mean_mhz", "cpu_freq_min_mhz", "killed_suspected", "throttle_suspected",
    "valid", "invalid_reasons",
}


def test_result_has_all_fields_without_systemd():
    r = guard.run_guarded([sys.executable, "-c", "pass"], use_systemd=False)
    assert EXPECTED_KEYS <= set(r)
    assert r["returncode"] == 0
    assert r["limit_enforced"] is False
    assert r["peak_rss_mb"] >= 0


def test_nonzero_exit_is_invalid():
    r = guard.run_guarded([sys.executable, "-c", "import sys; sys.exit(3)"], use_systemd=False)
    assert r["returncode"] == 3
    assert r["valid"] is False
    assert any("exit code" in reason for reason in r["invalid_reasons"])


def test_sigkill_is_flagged():
    code = "import os, signal; os.kill(os.getpid(), signal.SIGKILL)"
    r = guard.run_guarded([sys.executable, "-c", code], use_systemd=False)
    assert r["killed_suspected"] is True
    assert r["valid"] is False


def test_build_command_wraps_with_limits():
    if shutil.which("systemd-run") is None:
        pytest.skip("systemd-run not available")
    full = guard.build_command(["echo", "hi"], mem_gb=1.5, use_systemd=True)
    assert full[:3] == ["systemd-run", "--user", "--scope"]
    assert "--property=MemoryMax=1536M" in full
    assert "--property=MemorySwapMax=0" in full
    assert full[-2:] == ["echo", "hi"]


def test_memory_limit_is_enforced_on_this_machine():
    if shutil.which("systemd-run") is None:
        pytest.skip("systemd-run not available")
    if not Path(f"/run/user/{os.getuid()}/bus").exists():
        pytest.skip("no systemd user bus in this session (run from a normal desktop terminal)")
    ok, lines = guard.selftest()
    assert ok, "\n".join(lines)
