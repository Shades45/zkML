"""Tests for analysis/phase5_flips.py."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "models"), str(ROOT / "analysis")]
import phase5_flips as fl  # noqa: E402


def _case():
    fp = np.array([2.0, 0.001, -0.002, -3.0, 0.004, 1.0])
    circ = np.array([2.0, -0.001, 0.001, -3.0, 0.004, 1.0])      # rows 1 and 2 flip
    y = np.array([1, 1, 1, 0, 1, 1])          # row 1: flip breaks a right answer; row 2: flip fixes a wrong one
    sex = np.array(["F", "F", "M", "M", "F", "M"])
    race = np.array(["A", "A", "B", "B", "A", "B"])
    return fp, circ, y, sex, race


def test_flip_counts_direction_and_effect():
    r = fl.analyse_flips(*_case(), thr=0.0)
    assert r["flips"] == 2 and r["pos_to_neg"] == 1 and r["neg_to_pos"] == 1
    assert r["broken"] == 1 and r["fixed"] == 1        
    assert r["net_accuracy_change_pp"] == pytest.approx(0.0)
    assert list(r["flip_index"]) == [1, 2]


def test_band_contains_all_flips_and_groups_are_counted():
    r = fl.analyse_flips(*_case(), thr=0.0)
    assert r["band_rows"] >= r["flips"]
    assert r["groups"]["sex=F"]["flips"] == 1 and r["groups"]["sex=M"]["flips"] == 1
    assert r["groups"]["race=A"]["n"] == 3 and r["groups"]["race=B"]["rate"] == pytest.approx(1 / 3)


def test_no_flips():
    fp, _, y, sex, race = _case()
    r = fl.analyse_flips(fp, fp.copy(), y, sex, race, thr=0.0)
    assert r["flips"] == 0 and r["median_abs_logit_of_flipped"] is None and r["max_abs_err"] == 0.0
