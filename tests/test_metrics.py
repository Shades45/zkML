"""Tests for the metric helpers and the ONNX-vs-reference comparison helper."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "models"))
import export_onnx as ex  # noqa: E402
import thesis_common as tc  # noqa: E402


def test_binary_rates_known_values():
    y = np.array([1, 1, 0, 0, 1, 0])
    p = np.array([1, 0, 0, 1, 1, 0])
    r = tc.binary_rates(y, p)
    assert r["n"] == 6
    assert r["accuracy"] == pytest.approx(4 / 6)
    assert r["tpr"] == pytest.approx(2 / 3)
    assert r["fpr"] == pytest.approx(1 / 3)
    assert r["selection_rate"] == pytest.approx(3 / 6)


def test_rates_are_none_when_undefined():
    r = tc.binary_rates(np.array([0, 0]), np.array([0, 1]))
    assert r["tpr"] is None            # no positives in y_true
    assert r["fpr"] == pytest.approx(0.5)


def test_fairness_summary_gaps():
    y = np.array([1, 0, 1, 0, 1, 0, 1, 0])
    p = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    g = np.array(["a", "a", "a", "a", "b", "b", "b", "b"])
    f = tc.fairness_summary(y, p, g)
    assert f["groups"]["a"]["selection_rate"] == 1.0
    assert f["groups"]["b"]["selection_rate"] == 0.0
    assert f["demographic_parity_difference"] == pytest.approx(1.0)
    assert f["smallest_group_n"] == 4


def test_demographic_parity_matches_fairlearn():
    fairlearn = pytest.importorskip("fairlearn.metrics")
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    p = rng.integers(0, 2, 500)
    g = rng.choice(["x", "y", "z"], 500)
    ours = tc.fairness_summary(y, p, g)["demographic_parity_difference"]
    theirs = fairlearn.demographic_parity_difference(y, p, sensitive_features=g)
    assert ours == pytest.approx(theirs)


def test_compare_logits_pass_and_fail():
    ref = np.array([0.5, -1.0, 2.0], dtype=np.float32)
    ok = ex.compare_logits(ref, ref + 1e-6, atol=1e-4)
    assert ok["passed"] and ok["decision_mismatches"] == 0
    bad = ex.compare_logits(ref, ref + 0.1, atol=1e-4)
    assert not bad["passed"]


def test_compare_logits_counts_decision_flips():
    ref = np.array([0.001, -0.001], dtype=np.float32)
    cand = np.array([-0.001, 0.001], dtype=np.float32)
    res = ex.compare_logits(ref, cand, atol=1.0)
    assert res["decision_mismatches"] == 2


def test_onnx_runner_matches_numpy(tmp_path):
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from onnx import TensorProto, helper, numpy_helper

    W = np.array([[0.5, -1.0, 2.0]], dtype=np.float32)
    b = np.array([0.25], dtype=np.float32)
    graph = helper.make_graph(
        [helper.make_node("Gemm", ["input", "W", "b"], ["logit"], transB=1)],
        "tiny",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3])],
        [helper.make_tensor_value_info("logit", TensorProto.FLOAT, [1, 1])],
        initializer=[numpy_helper.from_array(W, "W"), numpy_helper.from_array(b, "b")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    path = tmp_path / "tiny.onnx"
    onnx.save(model, str(path))

    X = np.random.default_rng(1).normal(size=(20, 3)).astype(np.float32)
    got = ex.onnx_logits_per_sample(str(path), X)
    expected = (X @ W.T + b).reshape(-1)
    assert np.allclose(got, expected, atol=1e-6)
    assert ex.compare_logits(expected, got, atol=1e-5)["passed"]


def test_train_evaluate_structure_without_torch():
    import train as tr

    data = {
        "y": np.array([1, 0, 1, 0]),
        "sex": np.array(["Male", "Male", "Female", "Female"]),
        "race": np.array(["White", "Black", "White", "Black"]),
    }
    logits = np.array([2.0, -1.0, -0.5, 0.3])      # predictions: 1, 0, 0, 1
    out = tr.evaluate(logits, data, threshold=0.0, with_groups=True)
    assert out["overall"]["accuracy"] == pytest.approx(0.5)
    assert out["fairness"]["sex"]["groups"]["Male"]["accuracy"] == pytest.approx(1.0)
    assert out["fairness"]["race"]["demographic_parity_difference"] == pytest.approx(0.0)
    assert "fairness" not in tr.evaluate(logits, data, 0.0, with_groups=False)
