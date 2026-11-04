"""Tests for the Phase 5 analysis and sweep helpers. They need no EZKL; plots are not tested."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "models"), str(ROOT / "experiments"), str(ROOT / "analysis")]
import phase5_analysis as an  # noqa: E402
import phase5_scale_sweep as sw  # noqa: E402
from thesis_common import binary_rates  # noqa: E402


def _data(n=600, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    sex = rng.choice(["F", "M"], n)
    pred = np.stack([rng.random(n) < 0.4, rng.random(n) < 0.5])       # two variants
    return y, sex, pred


def test_weighted_counts_match_a_direct_resample():
    y, sex, P = _data()
    n = len(y)
    W = an.make_weights(n, 3, seed=1)
    mask = sex == "F"
    res = an.group_counts(P, y, mask, W)
    for r in (0, 2):                                         # the point estimate and one bootstrap row
        idx = np.repeat(np.arange(n), W[r].astype(int))
        for v in range(P.shape[0]):
            direct = binary_rates(y[idx][mask[idx]], P[v][idx][mask[idx]])
            for metric, key in (("accuracy", "accuracy"), ("selection_rate", "selection_rate"), ("tpr", "tpr"), ("fpr", "fpr")):
                assert res[metric][r, v] == pytest.approx(direct[key], abs=1e-6)
        assert res["n"][r] == mask[idx].sum()


def test_first_weight_row_is_the_point_estimate():
    W = an.make_weights(50, 4, seed=2)
    assert W.shape == (5, 50) and (W[0] == 1).all() and (W[1:].sum(axis=1) == 50).all()


def test_weights_are_reproducible():
    assert np.array_equal(an.make_weights(40, 5, 7), an.make_weights(40, 5, 7))
    assert not np.array_equal(an.make_weights(40, 5, 7), an.make_weights(40, 5, 8))


def test_dpd_is_max_minus_min():
    a = np.array([[0.2, 0.1]]); b = np.array([[0.5, 0.1]]); c = np.array([[0.3, 0.4]])
    assert an.dpd([a, b, c]) == pytest.approx(np.array([[0.3, 0.3]]))


def test_analyse_model_structure_and_identity_variant():
    y, sex, P = _data()
    race = np.where(np.arange(len(y)) % 3 == 0, "X", "Y")
    logits_fp = np.where(P[0], 1.0, -1.0)
    variants = [{"label": "fp32", "scale": None, "logits": logits_fp, "cost": None},
                {"label": "s13", "scale": 13, "logits": logits_fp.copy(), "cost": None}]   # identical predictions
    W = an.make_weights(len(y), 50, seed=3)
    rows = an.analyse_model("m", variants, y, sex, race, 0.0, W, 0.95)
    same = [r for r in rows if r["variant"] == "s13"]
    assert same and all(abs(r["diff_vs_fp32"]) < 1e-12 and abs(r["diff_ci_lo"]) < 1e-12 for r in same)
    assert {r["attribute"] for r in rows} == {"all", "sex", "race"}
    assert any(r["metric"] == "demographic_parity_difference" for r in rows)


def test_significant_and_pareto():
    assert an.significant(0.01, 0.02) and an.significant(-0.02, -0.01) and not an.significant(-0.01, 0.01)
    assert an.pareto_front([(1, 5), (2, 3), (3, 4), (4, 1)]) == [(1, 5), (2, 3), (4, 1)]


def test_sweep_fidelity_record_and_paths(tmp_path):
    ref = np.array([1.0, -1.0, 0.001])
    circ = np.array([1.001, -1.0, -0.001])
    f = sw.fidelity_record(circ, ref, 0.0)
    assert f["decision_flips"] == 1 and f["nan_outputs"] == 0 and f["max_abs"] == pytest.approx(0.002)
    assert sw.fidelity_record(np.array([np.nan, 1.0]), np.array([0.0, 1.0]), 0.0)["nan_outputs"] == 1
    assert not sw.is_done(tmp_path, "logreg", 13)
    files = sw.variant_files(tmp_path, "logreg", 13)
    files["logits"].write_bytes(b"x"); files["cost"].write_text("{}")
    assert sw.is_done(tmp_path, "logreg", 13)
    assert sw.stats([]) is None and sw.stats([1.0, 3.0]) == {"median": 2.0, "min": 1.0, "max": 3.0}
