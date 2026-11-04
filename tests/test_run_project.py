"""Tests for the project launcher (standard library only)."""
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("run_project", ROOT / "run_project.py")
rp = importlib.util.module_from_spec(spec)
sys.modules["run_project"] = rp
spec.loader.exec_module(rp)


def test_every_step_points_at_a_real_file_or_module():
    for name, (env, cmd, *_rest) in rp.STEPS.items():
        assert env in rp.PY, name
        if cmd[0] == "-m":
            assert cmd[1] == "pytest" and (ROOT / cmd[2]).exists(), name
        else:
            assert (ROOT / cmd[0]).exists(), f"{name}: {cmd[0]} missing"


def test_every_test_file_listed_exists():
    for files in rp.TEST_GROUPS.values():
        for f in files:
            assert (ROOT / f).exists(), f


def test_build_command_passes_extra_args():
    cmd = rp.build_command("ezkl", ["experiments/x.py"], ["--sizes", "1"])
    assert cmd[0] == str(rp.PY["ezkl"]) and cmd[-2:] == ["--sizes", "1"]


def test_unknown_step_and_command_are_reported(capsys):
    assert rp.run_step("nope", []) == 2
    assert rp.main(["nope"]) == 2


def test_list_and_help_work(capsys):
    assert rp.main(["list"]) == 0
    assert rp.main(["--help"]) == 0
    assert "baseline" in capsys.readouterr().out


def test_status_runs_on_empty_folder(capsys):
    rp.status()
    assert "Project folder" in capsys.readouterr().out
