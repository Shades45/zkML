"""Tests for the 2026-11-04 fixes: AC-power rule in the guard, power note on results rows,
CNN summary built from all recorded sizes, kept copies on --force, and launcher output order.
They need neither EZKL nor PyTorch nor a real battery (power supplies are simulated)."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "models"), str(ROOT / "experiments")]
import guard  # noqa: E402
import phase2_ezkl as p2  # noqa: E402
import phase6_cnn_scaling as sc  # noqa: E402


# ---------------------------------------------------------------- reading the power state

def _supply(root: Path, name: str, kind: str, online: str | None = None) -> None:
    d = root / name
    d.mkdir(parents=True)
    (d / "type").write_text(kind + "\n")
    if online is not None:
        (d / "online").write_text(online + "\n")


@pytest.mark.parametrize("online, expected", [("1", True), ("0", False)])
def test_mains_supply_is_read(tmp_path, monkeypatch, online, expected):
    _supply(tmp_path, "AC", "Mains", online)
    _supply(tmp_path, "BAT0", "Battery")
    monkeypatch.setattr(guard, "POWER_SUPPLY_DIR", tmp_path)
    assert guard.ac_online() is expected


def test_no_mains_supply_means_unknown(tmp_path, monkeypatch):
    _supply(tmp_path, "BAT0", "Battery")
    monkeypatch.setattr(guard, "POWER_SUPPLY_DIR", tmp_path)
    assert guard.ac_online() is None
    assert guard.power_label(None) == "unknown"


def test_any_online_mains_supply_counts_as_ac(tmp_path, monkeypatch):
    _supply(tmp_path, "ACAD", "Mains", "0")
    _supply(tmp_path, "USBC", "Mains", "1")
    monkeypatch.setattr(guard, "POWER_SUPPLY_DIR", tmp_path)
    assert guard.ac_online() is True


# ---------------------------------------------------------------- the validity rule

def _run(monkeypatch, states, **kw):
    seq = iter(states)
    last = states[-1]
    monkeypatch.setattr(guard, "ac_online", lambda: next(seq, last))
    return guard.run_guarded([sys.executable, "-c", "import time; time.sleep(0.5)"], use_systemd=False, interval_s=0.1, **kw)


def test_run_on_battery_is_invalid(monkeypatch):
    r = _run(monkeypatch, [False])
    assert r["valid"] is False and r["battery_seen"] is True and r["power_start"] == "battery"
    assert any("battery" in reason for reason in r["invalid_reasons"])


def test_unplugging_during_the_run_is_invalid(monkeypatch):
    r = _run(monkeypatch, [True, True, False])
    assert r["power_start"] == "AC" and r["battery_seen"] is True and r["valid"] is False


def test_run_on_ac_is_valid(monkeypatch):
    r = _run(monkeypatch, [True])
    assert r["valid"] is True and r["battery_seen"] is False and r["ac_required"] is True


def test_unknown_power_does_not_invalidate(monkeypatch):
    r = _run(monkeypatch, [None])
    assert r["valid"] is True and r["power_start"] == "unknown"


def test_rule_can_be_switched_off(monkeypatch):
    r = _run(monkeypatch, [False], require_ac=False)
    assert r["valid"] is True and r["battery_seen"] is True and r["ac_required"] is False


# ---------------------------------------------------------------- power note on results rows

@pytest.mark.parametrize("state, label", [(True, "AC"), (False, "battery"), (None, "unknown")])
def test_base_row_appends_power_to_notes(monkeypatch, state, label):
    monkeypatch.setattr(guard, "ac_online", lambda: state)
    row = p2.base_row({"notes": "phase6 cnn k=8"})
    assert row["notes"] == f"phase6 cnn k=8; power={label}"
    assert list(row) == p2.CSV_COLUMNS           # no new column: existing results.csv files stay aligned


def test_base_row_power_note_without_other_notes(monkeypatch):
    monkeypatch.setattr(guard, "ac_online", lambda: True)
    assert p2.base_row({})["notes"] == "power=AC"


# ---------------------------------------------------------------- CNN summary from all sizes

def _ok(k, run, prove=1.0):
    return {"k": k, "parameters": 10 * k, "fp32_test_accuracy": 0.9, "status": "ok", "run_id": run,
            "circuit_rows": 100 * k, "logrows": 15, "setup_s": 1.0, "setup_peak_rss_mb": 10.0, "pk_bytes": 1e6,
            "cost": {"prove_s": {"median": prove}, "verify_s": {"median": 0.01}, "proof_bytes": {"median": 1000.0},
                     "peak_rss_mb": {"median": 20.0}},
            "fidelity": {"top1_agreement": 1.0, "circuit_accuracy": 0.9, "n": 100}}


def _killed(k, run):
    return {"k": k, "parameters": 10 * k, "fp32_test_accuracy": 0.9, "status": "killed (memory limit or out-of-memory)",
            "failed_stage": "prove (image 0)", "peak_rss_mb": 20007.0, "run_id": run}


def _write(d: Path, rec: dict) -> None:
    (d / f"cnn_k{rec['k']}.json").write_text(json.dumps(rec))


def test_summary_lists_every_recorded_size_and_its_run(tmp_path):
    for rec in (_ok(1, "run-A"), _ok(2, "run-A"), _ok(4, "run-A"), _ok(8, "run-B"), _killed(16, "run-B")):
        _write(tmp_path, rec)
    text = sc.write_summary(tmp_path)
    assert (tmp_path / "cnn_summary.md").read_text() == text
    rows = [ln for ln in text.splitlines() if ln.startswith("| ") and not ln.startswith("| k ")]
    assert [int(ln.split("|")[1]) for ln in rows] == [1, 2, 4, 8, 16]
    assert "Largest size proven: k=8. First failure: k=16" in text
    assert "- k=1: run-A" in text and "- k=16: run-B" in text
    assert text.count("Largest size proven") == 1


def test_summary_ignores_replaced_copies_and_other_files(tmp_path):
    _write(tmp_path, _ok(8, "run-new"))
    (tmp_path / "replaced").mkdir()
    (tmp_path / "replaced" / "cnn_k8.run-old.json").write_text(json.dumps(_ok(8, "run-old", prove=99.0)))
    (tmp_path / "cnn_k8.backup.json").write_text(json.dumps(_ok(8, "stray", prove=77.0)))
    records = sc.load_records(tmp_path)
    assert [(r["k"], r["run_id"]) for r in records] == [(8, "run-new")]


def test_keep_replaced_moves_the_old_file_and_never_overwrites(tmp_path):
    f = tmp_path / "cnn_k8.json"
    assert sc.keep_replaced(f) is None                     # nothing to keep
    f.write_text(json.dumps(_ok(8, "run-B")))
    first = sc.keep_replaced(f)
    assert not f.exists() and first.name == "cnn_k8.run-B.json"
    f.write_text(json.dumps(_ok(8, "run-B", prove=2.0)))     # same run id again
    second = sc.keep_replaced(f)
    assert second.name == "cnn_k8.run-B.1.json"
    assert json.loads(first.read_text())["cost"]["prove_s"]["median"] == 1.0


# ---------------------------------------------------------------- launcher output order

def test_launcher_output_stays_in_order_when_piped(tmp_path):
    """Our header line must come before the child's output even when stdout is a pipe (as with tee)."""
    code = (
        "import importlib.util, sys\n"
        f"spec = importlib.util.spec_from_file_location('run_project', {str(ROOT / 'run_project.py')!r})\n"
        "rp = importlib.util.module_from_spec(spec); spec.loader.exec_module(rp)\n"
        "rp.STEPS['order-check'] = ('ml', ['-c', 'print(\"CHILD OUTPUT\")'], 'order check', '1 s', '')\n"
        "sys.exit(rp.run_step('order-check', []))\n"
    )
    env = dict(os.environ, ZKML_PY_ML=sys.executable)
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, cwd=tmp_path, timeout=60)
    assert out.returncode == 0, out.stderr
    assert out.stdout.index("== order-check") < out.stdout.index("CHILD OUTPUT")
