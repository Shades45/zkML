"""Tests for `python run_project.py all` (one command for everything). Standard library + pytest only;
real steps are replaced by tiny Python commands, so nothing heavy runs."""
import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def rp(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("run_project_under_test", ROOT / "run_project.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "ROOT", tmp_path)
    monkeypatch.setattr(mod, "PY", {"ml": Path(sys.executable), "ezkl": Path(sys.executable)})
    monkeypatch.setattr(mod, "ac_online", lambda: True)
    monkeypatch.setattr(mod, "meminfo_gib", lambda: {"MemTotal": 30.0, "MemAvailable": 28.0, "SwapTotal": 8.0, "SwapFree": 8.0})
    return mod


def fake(rp, monkeypatch, steps, plan_name="CHECK_PLAN"):
    """steps: {name: python code}. Installs them as STEPS and as the plan."""
    monkeypatch.setattr(rp, "STEPS", {n: ("ml", ["-c", code], n, "1 s", "") for n, code in steps.items()})
    monkeypatch.setattr(rp, plan_name, [(n, "step", n, [], 1) for n in steps])


def logs(rp):
    return sorted((rp.ROOT / "results" / "run_all").glob("run_all-*"))


# ---------------------------------------------------------------- the real plans

def test_every_planned_step_exists():
    spec = importlib.util.spec_from_file_location("rp_real", ROOT / "run_project.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for plan in (mod.CHECK_PLAN, mod.FULL_PLAN):
        for label, kind, step, extra, mins in plan:
            assert kind in ("tests", "step", "demo")
            if kind == "step":
                assert step in mod.STEPS, step
    assert [p[0] for p in mod.CHECK_PLAN][0] == "unit tests" and [p[0] for p in mod.FULL_PLAN][0] == "unit tests"


def test_full_plan_respects_dependencies():
    spec = importlib.util.spec_from_file_location("rp_real2", ROOT / "run_project.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    order = [p[0] for p in mod.FULL_PLAN]
    before = [("adult-prepare", "adult-train"), ("adult-train", "adult-export"), ("adult-export", "baseline"),
              ("sweep", "analysis"), ("sweep", "flips"), ("mnist-train", "cnn-scaling"), ("cnn-scaling", "cnn-k16"),
              ("cnn-k16", "cnn-summary"), ("adult-export", "leakage")]
    for a, b in before:
        assert order.index(a) < order.index(b), (a, b)
    forced = {p[0]: p[3] for p in mod.FULL_PLAN}
    assert "--force" in forced["sweep"] and "--force" in forced["cnn-scaling"] and "--force" in forced["cnn-k16"]


# ---------------------------------------------------------------- running

def test_all_runs_steps_logs_output_and_writes_summary(rp, monkeypatch, capsys):
    fake(rp, monkeypatch, {"first": "print('HELLO FROM FIRST')", "second": "print('HELLO FROM SECOND')"})
    assert rp.run_all([]) == 0
    log, md = [p for p in logs(rp) if p.suffix == ".log"][0], [p for p in logs(rp) if p.suffix == ".md"][0]
    text = log.read_text()
    assert text.index("[1/2] first") < text.index("HELLO FROM FIRST") < text.index("[2/2] second") < text.index("HELLO FROM SECOND")
    summary = md.read_text()
    assert "| 1 | first | ok |" in summary and "| 2 | second | ok |" in summary
    assert "All steps passed." in capsys.readouterr().out


def test_all_stops_at_the_first_failure(rp, monkeypatch):
    fake(rp, monkeypatch, {"good": "print(1)", "bad": "import sys; sys.exit(3)", "after": "print('SHOULD NOT RUN')"})
    assert rp.run_all([]) == 1
    md = [p for p in logs(rp) if p.suffix == ".md"][0].read_text()
    assert "| 2 | bad | FAILED (exit 3) |" in md and "| 3 | after | not run |" in md
    assert "SHOULD NOT RUN" not in [p for p in logs(rp) if p.suffix == ".log"][0].read_text()


def test_keep_going_runs_the_rest(rp, monkeypatch):
    fake(rp, monkeypatch, {"bad": "import sys; sys.exit(2)", "after": "print('STILL RUNS')"})
    assert rp.run_all(["--keep-going"]) == 1
    assert "STILL RUNS" in [p for p in logs(rp) if p.suffix == ".log"][0].read_text()
    assert "| 2 | after | ok |" in [p for p in logs(rp) if p.suffix == ".md"][0].read_text()


def test_from_resumes_and_rejects_unknown_steps(rp, monkeypatch, capsys):
    fake(rp, monkeypatch, {"a": "print('A RAN')", "b": "print('B RAN')"})
    assert rp.run_all(["--from", "b"]) == 0
    text = [p for p in logs(rp) if p.suffix == ".log"][0].read_text()
    assert "B RAN" in text and "A RAN" not in text
    assert rp.run_all(["--from", "nope"]) == 2


def test_dry_run_runs_nothing(rp, monkeypatch, capsys):
    fake(rp, monkeypatch, {"a": "open('MARKER','w')"})
    assert rp.run_all(["--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "nothing is run" in out and "[a]" in out
    assert not (rp.ROOT / "MARKER").exists() and not logs(rp)


def test_unknown_option_is_rejected(rp):
    assert rp.run_all(["--fast"]) == 2


# ---------------------------------------------------------------- checks before the run

def test_battery_blocks_full_but_only_warns_for_check(rp, monkeypatch):
    monkeypatch.setattr(rp, "ac_online", lambda: False)
    stop, warn = rp.preflight(full=True, allow_battery=False)
    assert any("battery" in s for s in stop)
    stop, warn = rp.preflight(full=True, allow_battery=True)
    assert not stop and any("battery" in w for w in warn)
    stop, warn = rp.preflight(full=False, allow_battery=False)
    assert not stop and any("battery" in w for w in warn)


def test_full_run_on_battery_runs_nothing(rp, monkeypatch, capsys):
    monkeypatch.setattr(rp, "ac_online", lambda: False)
    fake(rp, monkeypatch, {"a": "open('MARKER','w')"}, plan_name="FULL_PLAN")
    assert rp.run_all(["--full"]) == 1
    assert "Nothing was run." in capsys.readouterr().out and not (rp.ROOT / "MARKER").exists()


def test_low_memory_and_used_swap_warn(rp, monkeypatch):
    monkeypatch.setattr(rp, "meminfo_gib", lambda: {"MemTotal": 30.0, "MemAvailable": 12.0, "SwapTotal": 8.0, "SwapFree": 6.0})
    _, warn = rp.preflight(full=True, allow_battery=False)
    assert any("swap" in w for w in warn) and any("26 GiB" in w for w in warn)


def test_missing_environment_stops(rp, monkeypatch):
    monkeypatch.setattr(rp, "PY", {"ml": Path("/nonexistent/python"), "ezkl": Path(sys.executable)})
    stop, _ = rp.preflight(full=False, allow_battery=False)
    assert any("ml environment is missing" in s for s in stop)


def test_power_reader(rp, monkeypatch, tmp_path):
    spec = importlib.util.spec_from_file_location("rp_power", ROOT / "run_project.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    (tmp_path / "AC").mkdir()
    (tmp_path / "AC" / "type").write_text("Mains\n")
    (tmp_path / "AC" / "online").write_text("0\n")
    monkeypatch.setattr(mod, "POWER_SUPPLY_DIR", tmp_path)
    assert mod.ac_online() is False
    (tmp_path / "AC" / "online").write_text("1\n")
    assert mod.ac_online() is True


# ---------------------------------------------------------------- the 27 GiB config for k = 16

class Out:
    def __init__(self):
        self.text = ""

    def write(self, s):
        self.text += s

    def flush(self):
        pass


def test_27g_config_is_created_once_from_the_20g_config(rp):
    (rp.ROOT / "configs").mkdir()
    (rp.ROOT / "configs" / "phase6_cnn.yaml").write_text("limits:\n  mem_gb: 20\n  timeout_s: 1800\n")
    out = Out()
    assert rp.ensure_27g_config(out)
    assert (rp.ROOT / "configs" / "phase6_cnn_27g.yaml").read_text() == "limits:\n  mem_gb: 27\n  timeout_s: 1800\n"
    (rp.ROOT / "configs" / "phase6_cnn_27g.yaml").write_text("limits:\n  mem_gb: 27  # user copy\n")
    assert rp.ensure_27g_config(Out())                                    # an existing copy is never overwritten
    assert "user copy" in (rp.ROOT / "configs" / "phase6_cnn_27g.yaml").read_text()


def test_27g_config_refuses_an_unexpected_source(rp):
    (rp.ROOT / "configs").mkdir()
    (rp.ROOT / "configs" / "phase6_cnn.yaml").write_text("limits:\n  mem_gb: 24\n")
    out = Out()
    assert not rp.ensure_27g_config(out)
    assert "expected exactly one line" in out.text and not (rp.ROOT / "configs" / "phase6_cnn_27g.yaml").exists()
