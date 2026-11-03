"""Shared helpers for the Phase 1 scripts: config, seeding, hashing, run bookkeeping, metrics.

PyTorch is imported lazily so the data and metrics code can be tested without it.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "experiments"))  # for record_environment


def repo_path(p: str | Path) -> Path:
    """Resolve a path relative to the repository root (absolute paths pass through)."""
    p = Path(p)
    return p if p.is_absolute() else REPO_ROOT / p


def load_config(path: str | Path = "configs/phase1.yaml") -> dict[str, Any]:
    with open(repo_path(path)) as fh:
        return yaml.safe_load(fh)


def set_seed(seed: int, threads: int = 1) -> None:
    """Fix Python, NumPy and (if installed) PyTorch seeds; force deterministic CPU algorithms."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(threads)


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def update_hash_log(paths: list[str | Path], log_path: str = "results/phase1_hashes.json") -> None:
    """Record SHA-256 and size of each file in a small JSON log (large files are never committed)."""
    log = repo_path(log_path)
    data = json.loads(log.read_text()) if log.exists() else {}
    for p in paths:
        p = Path(p).resolve()
        try:
            key = str(p.relative_to(REPO_ROOT))
        except ValueError:
            key = str(p)
        data[key] = {"sha256": sha256_file(p), "bytes": p.stat().st_size}
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


def start_run(script_name: str, note: str = "") -> str:
    """Record the environment at the start of a run and return a run id."""
    from record_environment import record_environment

    run_id = f"{script_name}-{dt.datetime.now(dt.timezone.utc):%Y%m%dT%H%M%SZ}"
    env = record_environment(REPO_ROOT / "results" / "environment.json", note=f"{run_id} {note}".strip())
    run_copy = REPO_ROOT / "results" / "runs" / run_id / "environment.json"
    run_copy.parent.mkdir(parents=True, exist_ok=True)
    run_copy.write_text(json.dumps(env, indent=2) + "\n")
    return run_id


# ---------------------------------------------------------------- metrics

def binary_rates(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    """Accuracy, selection rate, TPR and FPR (None when a rate is undefined)."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    n = int(len(y_true))
    pos = int((y_true == 1).sum())
    neg = int((y_true == 0).sum())
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    return {
        "n": n,
        "base_rate": float(y_true.mean()) if n else None,
        "accuracy": float((y_true == y_pred).mean()) if n else None,
        "selection_rate": float(y_pred.mean()) if n else None,
        "tpr": tp / pos if pos else None,
        "fpr": fp / neg if neg else None,
    }


def group_metrics(y_true: np.ndarray, y_pred: np.ndarray, groups: np.ndarray) -> dict[str, dict[str, Any]]:
    """binary_rates for every distinct value in groups."""
    groups = np.asarray(groups)
    return {
        str(g): binary_rates(np.asarray(y_true)[groups == g], np.asarray(y_pred)[groups == g])
        for g in sorted(set(groups.tolist()))
    }


def _gap(per_group: dict[str, dict[str, Any]], key: str) -> float | None:
    vals = [m[key] for m in per_group.values() if m[key] is not None]
    return float(max(vals) - min(vals)) if len(vals) >= 2 else None


def fairness_summary(y_true: np.ndarray, y_pred: np.ndarray, groups: np.ndarray) -> dict[str, Any]:
    """Per-group metrics plus max-min gaps. demographic_parity_difference = gap in selection rate."""
    per_group = group_metrics(y_true, y_pred, groups)
    return {
        "groups": per_group,
        "demographic_parity_difference": _gap(per_group, "selection_rate"),
        "tpr_gap": _gap(per_group, "tpr"),
        "fpr_gap": _gap(per_group, "fpr"),
        "smallest_group_n": min(m["n"] for m in per_group.values()),
    }
