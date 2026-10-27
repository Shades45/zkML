"""Tests for models/adult_data.py using tiny fake files that reproduce the real file quirks."""
import io
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "models"))
import adult_data as ad  # noqa: E402

TRAIN_TXT = """\
39, State-gov, 77516, Bachelors, 13, Never-married, Adm-clerical, Not-in-family, White, Male, 2174, 0, 40, United-States, <=50K
50, Self-emp-not-inc, 83311, Bachelors, 13, Married-civ-spouse, Exec-managerial, Husband, White, Male, 0, 0, 13, United-States, <=50K
38, ?, 215646, HS-grad, 9, Divorced, ?, Not-in-family, Black, Female, 0, 0, 40, ?, >50K
28, Private, 338409, Bachelors, 13, Married-civ-spouse, Prof-specialty, Wife, Black, Female, 0, 0, 40, Cuba, <=50K

"""

# adult.test has a stray first line and labels that end with a period.
TEST_TXT = """\
|1x3 Cross validator
25, Private, 226802, 11th, 7, Never-married, Machine-op-inspct, Own-child, Black, Male, 0, 0, 40, United-States, <=50K.
30, Federal-gov, 1000, HS-grad, 9, Divorced, Sales, Unmarried, White, Female, 0, 0, 35, Mexico, >50K.

"""

NUMERIC = ["age", "education-num", "capital-gain", "capital-loss", "hours-per-week"]
CATEGORICAL = ["workclass", "marital-status", "occupation", "relationship", "native_group"]


def _train():
    return ad.read_adult(io.StringIO(TRAIN_TXT), is_test=False)


def _test():
    return ad.read_adult(io.StringIO(TEST_TXT), is_test=True)


def test_train_file_missing_values_become_unknown():
    df = _train()
    assert len(df) == 4
    assert "Unknown" in set(df["workclass"])
    assert "Unknown" in set(df["occupation"])
    assert "?" not in set(df["native-country"])
    assert set(df["native_group"]) == {"United-States", "Unknown", "Other"}
    assert df["y"].tolist() == [0, 0, 1, 0]


def test_test_file_header_and_trailing_period_handled():
    df = _test()
    assert len(df) == 2
    assert set(df["income"]) == {"<=50K", ">50K"}
    assert df["y"].tolist() == [0, 1]


def test_unexpected_label_raises():
    bad = TRAIN_TXT.replace("<=50K", "maybe", 1)
    with pytest.raises(ValueError):
        ad.read_adult(io.StringIO(bad), is_test=False)


def test_features_shape_names_and_standardization():
    train = _train()
    spec = ad.fit_preprocessor(train, NUMERIC, CATEGORICAL)
    names = ad.feature_names(spec)
    X = ad.transform(train, spec)
    assert X.shape == (4, len(names))
    assert X.dtype == np.float32
    assert abs(float(X[:, 0].mean())) < 1e-6          # age standardized on train
    assert not any(("sex" in n or "race" in n) for n in names)  # sensitive attributes are never inputs


def test_unseen_category_becomes_all_zeros():
    train, test = _train(), _test()
    spec = ad.fit_preprocessor(train, NUMERIC, CATEGORICAL)
    names = ad.feature_names(spec)
    X = ad.transform(test, spec)
    workclass_cols = [i for i, n in enumerate(names) if n.startswith("cat:workclass=")]
    assert X[1, workclass_cols].sum() == 0              # Federal-gov was not in the training split
    assert X[0, workclass_cols].sum() == 1              # Private was
