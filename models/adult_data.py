"""Parsing and feature building for the UCI Adult (Census Income) dataset.

Pipeline (all steps are documented here so they can be cited in the thesis):
  1. Read adult.data / adult.test. adult.test has a stray first line and its labels end with '.'.
  2. Missing values are written '?' in the files. In the categorical columns they become the
     explicit category 'Unknown' (rows are not dropped).
  3. native-country is collapsed to three groups (United-States / Other / Unknown) to keep the
     feature count, and therefore the later circuit size, small.
  4. Numeric columns are standardized with the mean and std of the TRAINING split only.
  5. Categorical columns are one-hot encoded with categories taken from the TRAINING split only;
     a category unseen in training becomes all zeros.
  6. sex and race are returned separately and are never part of the model inputs.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

COLUMNS = [
    "age", "workclass", "fnlwgt", "education", "education-num", "marital-status", "occupation",
    "relationship", "race", "sex", "capital-gain", "capital-loss", "hours-per-week",
    "native-country", "income",
]
LABELS = {"<=50K", ">50K"}
CATEGORICAL_RAW = ["workclass", "occupation", "native-country"]  # columns that contain '?'


def read_adult(source: Any, is_test: bool = False) -> pd.DataFrame:
    """Read one Adult file (path or file-like) into a clean DataFrame with an integer label 'y'."""
    df = pd.read_csv(
        source, header=None, names=COLUMNS, skiprows=1 if is_test else 0,
        skipinitialspace=True, keep_default_na=False, skip_blank_lines=True,
    )
    df = df.dropna(how="all").reset_index(drop=True)
    for col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].astype(str).str.strip()
    df["income"] = df["income"].str.rstrip(".").str.strip()
    bad = set(df["income"].unique()) - LABELS
    if bad:
        raise ValueError(f"Unexpected income labels: {sorted(bad)}")
    for col in CATEGORICAL_RAW:
        df[col] = df[col].replace("?", "Unknown")
    for col in ["age", "fnlwgt", "education-num", "capital-gain", "capital-loss", "hours-per-week"]:
        df[col] = pd.to_numeric(df[col], errors="raise")
    df["y"] = (df["income"] == ">50K").astype(int)
    df["native_group"] = np.where(
        df["native-country"] == "United-States", "United-States",
        np.where(df["native-country"] == "Unknown", "Unknown", "Other"),
    )
    return df


def fit_preprocessor(train: pd.DataFrame, numeric: list[str], categorical: list[str]) -> dict[str, Any]:
    """Learn means/stds and category lists from the training split only."""
    means = {c: float(train[c].mean()) for c in numeric}
    stds = {c: float(train[c].std(ddof=0)) or 1.0 for c in numeric}
    cats = {c: sorted(train[c].unique().tolist()) for c in categorical}
    return {"numeric": list(numeric), "categorical": list(categorical), "means": means, "stds": stds, "categories": cats}


def feature_names(spec: dict[str, Any]) -> list[str]:
    names = [f"num:{c}" for c in spec["numeric"]]
    for c in spec["categorical"]:
        names += [f"cat:{c}={v}" for v in spec["categories"][c]]
    return names


def transform(df: pd.DataFrame, spec: dict[str, Any]) -> np.ndarray:
    """Apply the fitted preprocessing; returns float32 array (rows x features)."""
    cols = []
    for c in spec["numeric"]:
        cols.append(((df[c].to_numpy(dtype=np.float64) - spec["means"][c]) / spec["stds"][c])[:, None])
    for c in spec["categorical"]:
        values = df[c].to_numpy()
        for v in spec["categories"][c]:
            cols.append((values == v).astype(np.float64)[:, None])
    return np.concatenate(cols, axis=1).astype(np.float32)
