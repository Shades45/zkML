#!/usr/bin/env python3
"""Phase 5, step 1: sweep the quantization scale and record cost and circuit outputs.

Usage (from the repository root, with the EZKL environment active):
    python experiments/phase5_scale_sweep.py [--config configs/phase5_sweep.yaml]
    options: --models logreg mlp   --scales 11 13   --force   --rows N (quick trial, writes to results/phase5_trial)

For every (model, scale) it
  * builds the circuit with EZKL's documented calibration option `scales=[s]` (setup runs under the memory guard),
  * evaluates the quantized circuit on EVERY test row through witness generation (this is what a proof attests),
  * proves and verifies a few rows for timing, and logs them to results/results.csv.
The run is resumable: finished (model, scale) pairs are skipped unless --force is given. A pair that fails
(for example out of memory) is recorded as a finding and the sweep continues.

Outputs in the output directory:
    fp32_<model>.npy                      FP32 logits (onnxruntime, batch size 1)
    circuit_logits_<model>_s<scale>.npy   quantized-circuit logits for every test row
    cost_<model>_s<scale>.json            cost, sizes, proof timings and fidelity
    failed_<model>_s<scale>.json          only if the pair failed
The metrics, bootstrap intervals and plots come from analysis/phase5_analysis.py.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import statistics
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "models"))
sys.path.insert(0, str(REPO_ROOT / "experiments"))

import phase2_ezkl as p2  # noqa: E402
from frameworks.ezkl_wrapper import EzklFramework  # noqa: E402
from thesis_common import load_config, repo_path, start_run, update_hash_log  # noqa: E402


def variant_files(out_dir: Path, model: str, scale: int) -> dict[str, Path]:
    return {
        "logits": out_dir / f"circuit_logits_{model}_s{scale}.npy",
        "cost": out_dir / f"cost_{model}_s{scale}.json",
        "failed": out_dir / f"failed_{model}_s{scale}.json",
    }


def is_done(out_dir: Path, model: str, scale: int) -> bool:
    f = variant_files(out_dir, model, scale)
    return f["logits"].exists() and f["cost"].exists()


def stats(values: list[float]) -> dict[str, float] | None:
    return {"median": statistics.median(values), "min": min(values), "max": max(values)} if values else None


def fidelity_record(circuit: np.ndarray, ref: np.ndarray, threshold: float) -> dict[str, Any]:
    nan = int(np.isnan(circuit).sum())
    ok = ~np.isnan(circuit)
    diff = np.abs(circuit[ok] - ref[ok])
    flips = int(((circuit[ok] > threshold) != (ref[ok] > threshold)).sum())
    return {
        "n": int(len(circuit)), "nan_outputs": nan,
        "max_abs": float(diff.max()) if diff.size else None, "mean_abs": float(diff.mean()) if diff.size else None,
        "decision_flips": flips, "decision_agreement": 1.0 - flips / max(int(ok.sum()), 1),
    }


def run_variant(model: str, scale: int, cfg: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    run_dir = ctx["base_dir"] / f"{model}_s{scale}"
    run_dir.mkdir(parents=True, exist_ok=True)
    fw = EzklFramework(run_dir, mem_gb=cfg["memory"]["mem_gb"], enforce_limit=ctx["enforce"])
    run_args = dict(cfg["run_args"]) | {"input_scale": None, "param_scale": None, "logrows": None}
    art = fw.setup(ctx["models"][model], {
        "out_dir": str(run_dir), "calibration_data": str(ctx["calib_path"]), "calibration_target": cfg["calibration"]["target"],
        "calibration_scales": [scale], "run_args": run_args, "srs_mode": ctx["srs_mode"],
    })
    s = art.setup_result
    ra = art.settings["run_args"]
    print(f"  setup {s.core_seconds:.1f}s | rows {art.settings['num_rows']} | logrows {ra['logrows']} | scale {ra['input_scale']}/{ra['param_scale']} "
          f"| pk {s.details['sizes']['pk'] / 1e6:.0f} MB | valid {s.valid}")
    if not s.valid:
        raise RuntimeError(f"setup not valid: {s.guard['invalid_reasons']}")

    n = len(ctx["X"])
    print(f"  evaluating the circuit on {n} test rows ...", flush=True)
    circuit = fw.quantized_logits(art, ctx["X"], progress_every=4000)
    fid = fidelity_record(circuit, ctx["ref"][model], ctx["threshold"])
    print(f"  fidelity: max |err| {fid['max_abs']:.2e}, mean |err| {fid['mean_abs']:.2e}, decision flips {fid['decision_flips']}/{n}")

    common = {
        "framework": "ezkl", "framework_version": fw.version, "model": model, "dataset": cfg["dataset"],
        "visibility_mode": "in:{input_visibility}/out:{output_visibility}/params:{param_visibility}".format(**cfg["run_args"]),
        "scale/bit_width": f"input_scale={ra['input_scale']};param_scale={ra['param_scale']}",
        "calibration_settings": json.dumps({"target": cfg["calibration"]["target"], "scales": [scale], "logrows": ra["logrows"],
                                            "num_rows": art.settings["num_rows"], "total_assignments": art.settings["total_assignments"]}),
        "run_id": ctx["run_id"], "srs_mode": ctx["srs_mode"], "memory_limit_enforced": ctx["enforce"],
        "setup_time": round(s.core_seconds, 4), "pk_size_bytes": s.details["sizes"]["pk"],
        "vk_size_bytes": s.details["sizes"]["vk"], "circuit_size": art.settings["num_rows"],
    }
    rows, ok_flags, prove_t, verify_t, proof_b, rss = [], [], [], [], [], []
    for idx in ctx["proof_rows"]:
        inp = run_dir / f"input_{idx}.json"
        inp.write_text(json.dumps({"input_data": [ctx["X"][idx].astype(float).tolist()]}))
        proof_path, pr = fw.prove(art, inp, tag=f"s{scale}_{idx}")
        verified, vr = fw.verify(art, proof_path)
        outs = pr.details.get("rescaled_outputs") or []
        q = outs[0][0] if outs else float("nan")
        ref_i = float(ctx["ref"][model][idx])
        valid = bool(pr.valid and vr.valid and verified)
        reasons = pr.guard["invalid_reasons"] + vr.guard["invalid_reasons"] + ([] if verified else ["verifier did not accept the proof"])
        row = p2.base_row(common | {
            "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "prove_time": round(pr.details.get("timings", {}).get("prove", float("nan")), 4),
            "verify_time": round(vr.details.get("timings", {}).get("verify", float("nan")), 4),
            "peak_rss_mb": max(pr.guard["peak_rss_mb"], vr.guard["peak_rss_mb"]),
            "proof_size_bytes": pr.details.get("proof_bytes", ""),
            "logit_max_abs_err": abs(q - ref_i), "logit_mean_abs_err": abs(q - ref_i),
            "top1_agreement": int((q > ctx["threshold"]) == (ref_i > ctx["threshold"])) if outs else "",
            "cpu_temp_c": pr.guard["cpu_temp_max_c"], "swap_increase_mb": max(pr.guard["swap_increase_mb"], vr.guard["swap_increase_mb"]),
            "sample_idx": idx, "valid": valid, "invalid_reasons": "; ".join(reasons),
            "notes": f"phase5 sweep model={model} scale={scale}; fp32 reference = onnxruntime logit",
        })
        rows.append(row)
        ok_flags.append(valid)
        if valid:
            prove_t.append(float(row["prove_time"]))
            verify_t.append(float(row["verify_time"]))
            proof_b.append(float(row["proof_size_bytes"]))
            rss.append(float(row["peak_rss_mb"]))
    p2.append_rows(repo_path("results/results.csv"), rows)
    print(f"  {sum(ok_flags)}/{len(ok_flags)} proofs valid | prove median {statistics.median(prove_t) if prove_t else float('nan'):.2f}s")

    update_hash_log([art.paths["settings"], art.paths["compiled"], art.paths["vk"], art.paths["pk"], art.paths["srs"]])
    np.save(ctx["files"][(model, scale)]["logits"], circuit)
    return {
        "model": model, "scale": scale, "ezkl_version": fw.version, "srs_mode": ctx["srs_mode"],
        "srs_sha256": s.details["srs_sha256"], "run_id": ctx["run_id"],
        "circuit_rows": art.settings["num_rows"], "total_assignments": art.settings["total_assignments"], "logrows": ra["logrows"],
        "setup_s": s.core_seconds, "setup_stage_s": s.details["timings"], "setup_peak_rss_mb": s.guard["peak_rss_mb"],
        "pk_bytes": s.details["sizes"]["pk"], "vk_bytes": s.details["sizes"]["vk"], "srs_bytes": s.details["sizes"]["srs"],
        "proofs": len(ok_flags), "valid_proofs": sum(ok_flags),
        "prove_s": stats(prove_t), "verify_s": stats(verify_t), "proof_bytes": stats(proof_b), "peak_rss_mb": stats(rss),
        "fidelity": fid, "settings_run_args": ra,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/phase5_sweep.yaml")
    ap.add_argument("--models", nargs="+")
    ap.add_argument("--scales", nargs="+", type=int)
    ap.add_argument("--force", action="store_true", help="redo pairs that already have results")
    ap.add_argument("--rows", type=int, help="evaluate only the first N test rows (quick trial; writes to results/phase5_trial)")
    ap.add_argument("--srs-mode", choices=["download", "insecure_local"])
    ap.add_argument("--no-memory-limit", action="store_true")
    args = ap.parse_args()

    with open(repo_path(args.config)) as fh:
        cfg = yaml.safe_load(fh)
    p1 = load_config(cfg["phase1_config"])
    srs_mode = args.srs_mode or cfg["srs_mode"]
    if srs_mode == "insecure_local":
        print("WARNING: insecure_local SRS is for tests only. Do NOT report these results.")
    models = args.models or list(cfg["models"])
    scales = args.scales or cfg["scales"]
    out_dir = repo_path("results/phase5_trial" if args.rows else cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    run_id = start_run("phase5_scale_sweep")
    print(f"run_id: {run_id} | models {models} | scales {scales} | output {out_dir.relative_to(REPO_ROOT)}")
    processed = repo_path(p1["data"]["processed_dir"])
    X = np.load(processed / "test.npz", allow_pickle=False)["X"].astype(np.float32)
    if args.rows:
        X = X[: args.rows]
    calib_rows = np.load(processed / f"{cfg['calibration']['source_split']}.npz", allow_pickle=False)["X"][: cfg["calibration"]["rows"]].astype(float)
    base_dir = repo_path(cfg["artifacts_dir"]) / run_id
    base_dir.mkdir(parents=True, exist_ok=True)
    calib_path = base_dir / "calibration.json"
    calib_path.write_text(json.dumps({"input_data": [calib_rows.reshape(-1).tolist()]}))

    from export_onnx import onnx_logits_per_sample
    ref: dict[str, np.ndarray] = {}
    model_paths = {m: repo_path(cfg["models"][m]) for m in models}
    for m in models:
        f = out_dir / f"fp32_{m}.npy"
        if f.exists() and len(np.load(f)) == len(X):
            ref[m] = np.load(f)
        else:
            ref[m] = onnx_logits_per_sample(str(model_paths[m]), X).astype(np.float64)
            np.save(f, ref[m])
    rng = np.random.default_rng(cfg["runs"]["seed"])
    proof_rows = [int(i) for i in rng.choice(len(X), size=min(cfg["runs"]["proofs_per_variant"], len(X)), replace=False)]
    print(f"proof rows (same in every variant): {proof_rows}")

    ctx = {"base_dir": base_dir, "models": model_paths, "calib_path": calib_path, "run_id": run_id, "srs_mode": srs_mode,
           "enforce": cfg["memory"]["enforce_limit"] and not args.no_memory_limit, "X": X, "ref": ref,
           "proof_rows": proof_rows, "threshold": p1["train"]["threshold_logit"],
           "files": {(m, s): variant_files(out_dir, m, s) for m in models for s in scales}}
    failures = []
    for m in models:
        for s in scales:
            tag = f"{m} scale {s}"
            if is_done(out_dir, m, s) and not args.force:
                print(f"\n[skip] {tag} already done")
                continue
            print(f"\n=== {tag} ===")
            try:
                record = run_variant(m, s, cfg, ctx)
                ctx["files"][(m, s)]["cost"].write_text(json.dumps(record, indent=2) + "\n")
                ctx["files"][(m, s)]["failed"].unlink(missing_ok=True)
            except Exception as exc:  # a failing pair is a finding; keep sweeping
                print(f"  FAILED: {exc!r}")
                ctx["files"][(m, s)]["failed"].write_text(json.dumps({"model": m, "scale": s, "error": repr(exc), "run_id": run_id}, indent=2) + "\n")
                failures.append(tag)
    print("\n=== Sweep finished ===")
    print("failed pairs:", failures or "none")
    print(f"results in {out_dir.relative_to(REPO_ROOT)}; next: python analysis/phase5_analysis.py (ML environment)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
