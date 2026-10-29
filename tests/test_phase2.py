"""Tests for the Phase 2 helpers. They need no EZKL installation."""
import csv
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "models"), str(ROOT / "experiments")]
import phase2_ezkl as p2  # noqa: E402
from frameworks.base import StepResult  # noqa: E402


def test_required_columns_come_first_and_in_order():
    required = ["timestamp", "framework", "framework_version", "model", "dataset", "visibility_mode",
                "scale/bit_width", "calibration_settings", "run_id", "setup_time", "prove_time", "verify_time",
                "peak_rss_mb", "proof_size_bytes", "pk_size_bytes", "vk_size_bytes", "circuit_size",
                "logit_max_abs_err", "logit_mean_abs_err", "top1_agreement", "cpu_temp_c", "notes"]
    assert p2.CSV_COLUMNS[: len(required)] == required


def test_append_rows_writes_header_once(tmp_path):
    path = tmp_path / "results.csv"
    row = p2.base_row({"framework": "ezkl", "sample_idx": 3})
    p2.append_rows(path, [row])
    p2.append_rows(path, [row])
    with open(path) as fh:
        lines = list(csv.reader(fh))
    assert lines[0] == p2.CSV_COLUMNS
    assert len(lines) == 3


def test_append_rows_rejects_unknown_column(tmp_path):
    with pytest.raises(ValueError):
        p2.append_rows(tmp_path / "r.csv", [{"not_a_column": 1}])


def test_describe_settings():
    settings = {
        "run_args": {"input_visibility": "Public", "output_visibility": "Public", "param_visibility": "Fixed",
                     "input_scale": 13, "param_scale": 13, "logrows": 15},
        "num_rows": 1234, "total_assignments": 99,
    }
    vis, scale, calib = p2.describe_settings(settings)
    assert vis == "in:Public/out:Public/params:Fixed"
    assert scale == "input_scale=13;param_scale=13"
    assert '"logrows": 15' in calib


def test_fidelity_metrics():
    ref = np.array([0.5, -1.0, 0.001, -0.001])
    circ = np.array([0.5005, -1.0, -0.001, -0.001])      # third value flips the decision
    f = p2.fidelity(circ, ref, threshold=0.0)
    assert f["max_abs"] == pytest.approx(0.002)
    assert f["top1"] == pytest.approx(0.75)


def test_step_result_valid_requires_guard_validity():
    ok_guard = {"valid": True}
    assert StepResult("prove", True, 1.0, ok_guard).valid
    assert not StepResult("prove", True, 1.0, {"valid": False}).valid
    assert not StepResult("prove", False, 1.0, ok_guard).valid
