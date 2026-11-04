#!/usr/bin/env python3
"""Export the trained models to ONNX and check that onnxruntime reproduces the PyTorch logits.

Usage (from the repository root, with the ML environment active):
    python models/export_onnx.py --model logreg
    python models/export_onnx.py --model all

Each model is exported with a FIXED batch size of 1, because a zero-knowledge circuit proves one
inference at a time. The check therefore runs onnxruntime once per test row and compares every
logit with the PyTorch logit. The script exits with an error if the largest difference exceeds
the tolerance in the config (export.atol).

Outputs:
    models/saved/<name>.onnx
    models/saved/export_<name>.json   opset, shapes, SHA-256, and the comparison result
"""
from __future__ import annotations

import argparse
import json
import sys
from typing import Any

import numpy as np

from thesis_common import load_config, repo_path, sha256_file, start_run, update_hash_log


def onnx_logits_per_sample(onnx_path: str, X: np.ndarray) -> np.ndarray:
    """Run an ONNX model with batch size 1 on every row of X (CPU) and return the logits."""
    import onnxruntime as ort

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    out = np.empty(len(X), dtype=np.float32)
    for i in range(len(X)):
        out[i] = sess.run(None, {input_name: X[i:i + 1]})[0].reshape(-1)[0]
    return out


def compare_logits(reference: np.ndarray, candidate: np.ndarray, atol: float, threshold: float = 0.0) -> dict[str, Any]:
    """Compare two logit vectors; 'passed' is True only if max |difference| <= atol."""
    diff = np.abs(reference.astype(np.float64) - candidate.astype(np.float64))
    mismatches = int(((reference > threshold) != (candidate > threshold)).sum())
    return {
        "n": int(len(reference)),
        "max_abs_diff": float(diff.max()),
        "mean_abs_diff": float(diff.mean()),
        "decision_mismatches": mismatches,
        "atol": atol,
        "passed": bool(diff.max() <= atol),
    }


def export_one(name: str, cfg: dict[str, Any], run_id: str) -> dict[str, Any]:
    import onnx
    import onnxruntime
    import torch

    from train import build_model, load_split, logits_of  # same folder

    ecfg = cfg["export"]
    out_dir = repo_path(ecfg["out_dir"])
    ckpt = torch.load(out_dir / f"{name}.pt", map_location="cpu", weights_only=True)
    model = build_model(ckpt["d_in"], ckpt["hidden"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    onnx_path = out_dir / f"{name}.onnx"
    dummy = torch.zeros(1, ckpt["d_in"], dtype=torch.float32)
    torch.onnx.export(
        model, (dummy,), str(onnx_path),
        input_names=["input"], output_names=["logit"],
        opset_version=ecfg["opset"], dynamo=True, external_data=False,
    )

    proto = onnx.load(str(onnx_path))
    onnx.checker.check_model(proto)
    opsets = {(o.domain or "ai.onnx"): o.version for o in proto.opset_import}
    ops = sorted({node.op_type for node in proto.graph.node})

    test = load_split(repo_path(cfg["data"]["processed_dir"]), "test")
    ref = logits_of(model, test["X"])
    got = onnx_logits_per_sample(str(onnx_path), test["X"])
    result = compare_logits(ref, got, ecfg["atol"], cfg["train"]["threshold_logit"])

    report = {
        "model": name,
        "run_id": run_id,
        "onnx_file": str(onnx_path.relative_to(repo_path("."))),
        "sha256": sha256_file(onnx_path),
        "bytes": onnx_path.stat().st_size,
        "opset": opsets,
        "operators": ops,
        "input_shape": [d.dim_value for d in proto.graph.input[0].type.tensor_type.shape.dim],
        "output_shape": [d.dim_value for d in proto.graph.output[0].type.tensor_type.shape.dim],
        "comparison": result,
        "versions": {"torch": torch.__version__, "onnx": onnx.__version__, "onnxruntime": onnxruntime.__version__},
    }
    report_path = out_dir / f"export_{name}.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    update_hash_log([onnx_path, report_path])
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/phase1.yaml")
    ap.add_argument("--model", choices=["logreg", "mlp", "all"], default="all")
    args = ap.parse_args()
    cfg = load_config(args.config)
    run_id = start_run("export_onnx")
    print(f"run_id: {run_id}")
    names = list(cfg["train"]["models"]) if args.model == "all" else [args.model]
    failed = []
    for name in names:
        rep = export_one(name, cfg, run_id)
        c = rep["comparison"]
        print(f"\n=== {name} ===")
        print(f"file: {rep['onnx_file']} ({rep['bytes']} bytes), sha256 {rep['sha256'][:16]}...")
        print(f"opset: {rep['opset']} | operators: {rep['operators']} | input {rep['input_shape']} -> output {rep['output_shape']}")
        print(f"onnxruntime vs PyTorch on {c['n']} test rows: max |diff| = {c['max_abs_diff']:.3e}, "
              f"mean |diff| = {c['mean_abs_diff']:.3e}, decision mismatches = {c['decision_mismatches']}")
        print("RESULT:", "PASS" if c["passed"] else f"FAIL (max diff above atol={c['atol']})")
        if not c["passed"]:
            failed.append(name)
    if failed:
        sys.exit(f"ONNX output differs from PyTorch for: {failed}. Do not continue; investigate first.")


if __name__ == "__main__":
    main()
