"""Tests for the pure helpers of the MNIST CNN scripts. They need neither PyTorch nor EZKL."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "models"), str(ROOT / "experiments")]
import mnist_cnn as mc  # noqa: E402
import phase6_cnn_scaling as sc  # noqa: E402
from frameworks.base import StepResult  # noqa: E402


def test_param_count_formula():
    # k=1: conv1 10, conv2 1*2*9+2 = 20, fc 50*10+10 = 510
    assert mc.cnn_param_count(1) == 10 + 20 + 510
    assert mc.cnn_param_count(4) == (4 * 9 + 4) + (4 * 8 * 9 + 8) + (200 * 10 + 10)
    assert mc.cnn_param_count(8) > mc.cnn_param_count(4) > mc.cnn_param_count(2)


def test_preprocess_range_shape_and_dtype():
    x = np.array([[[0, 255], [128, 64]]], dtype=np.uint8)
    out = mc.preprocess(x)
    assert out.shape == (1, 1, 2, 2) and out.dtype == np.float32
    assert out.min() == 0.0 and out.max() == 1.0 and out[0, 0, 1, 0] == pytest.approx(128 / 255)


def _step(**guard):
    base = {"timed_out": False, "killed_suspected": False, "invalid_reasons": ["x"], "peak_rss_mb": 10.0, "wall_s": 1.0, "valid": False}
    return StepResult("setup", False, float("nan"), base | guard, {"error": "boom"})


def test_failure_classification():
    assert sc.classify_failure(_step(timed_out=True)) == "timeout"
    assert sc.classify_failure(_step(killed_suspected=True)).startswith("killed")
    assert sc.classify_failure(_step()) == "error"


def test_failure_record_contents():
    rec = sc.failure_record(8, "setup", _step(timed_out=True), {"parameters": 5})
    assert rec["k"] == 8 and rec["status"] == "timeout" and rec["failed_stage"] == "setup" and rec["parameters"] == 5


def test_top1_stats():
    ref = np.array([[0.1, 0.9], [0.8, 0.2], [0.3, 0.7]])
    circ = np.array([[0.1, 0.9], [0.2, 0.8], [0.3, 0.7]])          # row 1 changes its top-1
    s = sc.top1_stats(circ, ref, np.array([1, 0, 1]))
    assert s["top1_agreement"] == pytest.approx(2 / 3) and s["fp32_accuracy"] == pytest.approx(1.0)
    assert s["circuit_accuracy"] == pytest.approx(2 / 3) and s["max_abs_logit_err"] == pytest.approx(0.6)


def test_summary_table_marks_failures():
    ok = {"k": 1, "status": "ok", "parameters": 540, "fp32_test_accuracy": 0.9, "circuit_rows": 100, "logrows": 15, "setup_s": 3.0, "pk_bytes": 1e8,
          "setup_peak_rss_mb": 100.0, "cost": {"prove_s": {"median": 1.0}, "verify_s": {"median": 0.02}, "proof_bytes": {"median": 24000.0}, "peak_rss_mb": {"median": 300.0}},
          "fidelity": {"top1_agreement": 1.0, "circuit_accuracy": 0.9, "n": 100}}
    bad = {"k": 2, "status": "timeout", "failed_stage": "setup", "parameters": 2000, "fp32_test_accuracy": 0.95, "peak_rss_mb": 5000.0}
    table = sc.summary_table([ok, bad])
    assert "**timeout at setup**" in table and "| 1 | 540 |" in table and len(table.strip().splitlines()) == 4
