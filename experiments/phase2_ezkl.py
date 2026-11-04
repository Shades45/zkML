#!/usr/bin/env python3
"""Phase 2: run EZKL end to end on the logistic regression model and log the results.

Usage (from the repository root, with the EZKL environment active):
    python experiments/phase2_ezkl.py [--config configs/phase2_ezkl.yaml]
    options for quick tests only: --samples N, --srs-mode insecure_local, --no-memory-limit

What it does
  1. setup: gen_settings, calibrate_settings, compile_circuit, SRS, keys (one guarded subprocess)
  2. one proof on a single test row (prove, then verify)
  3. fidelity on EVERY test row: circuit (quantized) logit vs FP32 logit, witness generation only
  4. `runs.proof_sample` more proofs on randomly chosen test rows (seeded), each verified
  5. one row per proof, plus one full-test fidelity row, appended to results/results.csv

A valid proof shows that the QUANTIZED circuit was executed correctly on the stated statement.
It does not show that the model is accurate, fair, or equal to the floating-point model.
"""
from __future__ import annotations

import argparse
import csv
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

import guard  # noqa: E402
from frameworks.ezkl_wrapper import EzklFramework  # noqa: E402
from thesis_common import load_config, repo_path, start_run, update_hash_log  # noqa: E402

CSV_COLUMNS = [
    "timestamp", "framework", "framework_version", "model", "dataset", "visibility_mode",
    "scale/bit_width", "calibration_settings", "run_id", "setup_time", "prove_time", "verify_time",
    "peak_rss_mb", "proof_size_bytes", "pk_size_bytes", "vk_size_bytes", "circuit_size",
    "logit_max_abs_err", "logit_mean_abs_err", "top1_agreement", "cpu_temp_c", "notes",
    # extra columns, appended after the required ones:
    "sample_idx", "valid", "invalid_reasons", "swap_increase_mb", "srs_mode", "memory_limit_enforced",
]


def append_rows(csv_path: Path, rows: list[dict[str, Any]]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    new = not csv_path.exists()
    with open(csv_path, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_COLUMNS, extrasaction="raise")
        if new:
            w.writeheader()
        w.writerows(rows)


def describe_settings(settings: dict[str, Any]) -> tuple[str, str, str]:
    """(visibility_mode, scale/bit_width, calibration_settings) strings from the EZKL settings summary."""
    ra = settings["run_args"]
    vis = f"in:{ra['input_visibility']}/out:{ra['output_visibility']}/params:{ra['param_visibility']}"
    scale = f"input_scale={ra['input_scale']};param_scale={ra['param_scale']}"
    calib = json.dumps({"logrows": ra["logrows"], "num_rows": settings["num_rows"],
                        "total_assignments": settings["total_assignments"]})
    return vis, scale, calib


def fidelity(circuit_logits: np.ndarray, ref_logits: np.ndarray, threshold: float) -> dict[str, float]:
    diff = np.abs(circuit_logits - ref_logits)
    return {
        "max_abs": float(diff.max()),
        "mean_abs": float(diff.mean()),
        "top1": float(((circuit_logits > threshold) == (ref_logits > threshold)).mean()),
    }


def base_row(common: dict[str, Any]) -> dict[str, Any]:
    """A results.csv row. The power state when the row is built is appended to `notes` (power=AC|battery|unknown);
    the columns stay unchanged so existing results.csv files keep their header. Whether the measured steps ran
    on battery is decided by the guard (invalid_reasons), which samples power during every step."""
    row = {c: "" for c in CSV_COLUMNS} | common
    power = f"power={guard.power_label(guard.ac_online())}"
    row["notes"] = f"{row['notes']}; {power}" if row["notes"] else power
    return row


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/phase2_ezkl.yaml")
    ap.add_argument("--samples", type=int, help="override runs.proof_sample (tests)")
    ap.add_argument("--srs-mode", choices=["download", "insecure_local"], help="override srs_mode (tests)")
    ap.add_argument("--no-memory-limit", action="store_true", help="do not enforce the memory limit (tests)")
    args = ap.parse_args()

    with open(repo_path(args.config)) as fh:
        cfg = yaml.safe_load(fh)
    p1 = load_config(cfg["phase1_config"])
    threshold = p1["train"]["threshold_logit"]
    srs_mode = args.srs_mode or cfg["srs_mode"]
    enforce = cfg["memory"]["enforce_limit"] and not args.no_memory_limit
    n_samples = cfg["runs"]["proof_sample"] if args.samples is None else args.samples
    if srs_mode == "insecure_local":
        print("WARNING: insecure_local SRS is for tests only. Do NOT report these results.")

    run_id = start_run("phase2_ezkl")
    print(f"run_id: {run_id}")
    processed = repo_path(p1["data"]["processed_dir"])
    test = np.load(processed / "test.npz", allow_pickle=False)
    calib_split = np.load(processed / f"{cfg['calibration']['source_split']}.npz", allow_pickle=False)
    Xtest = test["X"].astype(np.float32)

    run_dir = repo_path(cfg["artifacts_dir"]) / cfg["model_name"] / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    calib_rows = calib_split["X"][: cfg["calibration"]["rows"]].astype(float)
    calib_path = run_dir / "calibration.json"
    calib_path.write_text(json.dumps({"input_data": [calib_rows.reshape(-1).tolist()]}))

    fw = EzklFramework(run_dir, mem_gb=cfg["memory"]["mem_gb"], enforce_limit=enforce)
    model_path = repo_path(cfg["model_onnx"])
    print(f"ezkl {fw.version} | model {model_path.name} | calibration rows {len(calib_rows)} | srs {srs_mode}")

    print("\n[1/4] setup (settings, calibration, compile, SRS, keys) ...")
    art = fw.setup(model_path, {
        "out_dir": str(run_dir), "calibration_data": str(calib_path),
        "calibration_target": cfg["calibration"]["target"], "run_args": cfg["run_args"], "srs_mode": srs_mode,
    })
    s = art.setup_result
    vis, scale, calib_desc = describe_settings(art.settings)
    calib_desc = json.dumps({"target": cfg["calibration"]["target"], "rows": len(calib_rows),
                             **json.loads(calib_desc)})
    print(f"  setup {s.core_seconds:.1f}s | peak RSS {s.guard['peak_rss_mb']:.0f} MB | {vis} | {scale}")
    print(f"  stage timings: { {k: round(v, 2) for k, v in s.details['timings'].items()} }")
    print(f"  sizes (bytes): {s.details['sizes']} | srs sha256 {s.details['srs_sha256'][:16]}...")
    print(f"  setup valid: {s.valid} {s.guard['invalid_reasons']}")

    print("\n[2/4] FP32 reference logits via onnxruntime (batch size 1, same as Phase 1) ...")
    from export_onnx import onnx_logits_per_sample
    ref = onnx_logits_per_sample(str(model_path), Xtest)

    common = {
        "framework": "ezkl", "framework_version": fw.version, "model": cfg["model_name"],
        "dataset": cfg["dataset"], "visibility_mode": vis, "scale/bit_width": scale,
        "calibration_settings": calib_desc, "run_id": run_id, "srs_mode": srs_mode,
        "memory_limit_enforced": enforce,
        "setup_time": round(s.core_seconds, 4), "pk_size_bytes": s.details["sizes"]["pk"],
        "vk_size_bytes": s.details["sizes"]["vk"], "circuit_size": art.settings["num_rows"],
    }
    rows: list[dict[str, Any]] = []

    def prove_and_verify(idx: int, label: str) -> dict[str, Any]:
        inp = run_dir / f"input_{idx}.json"
        inp.write_text(json.dumps({"input_data": [Xtest[idx].astype(float).tolist()]}))
        proof_path, pr = fw.prove(art, inp, tag=f"{label}_{idx}")
        verified, vr = fw.verify(art, proof_path)
        q = pr.details["rescaled_outputs"][0][0] if pr.ok else float("nan")
        err = abs(q - float(ref[idx])) if pr.ok else float("nan")
        reasons = pr.guard["invalid_reasons"] + vr.guard["invalid_reasons"]
        if not verified:
            reasons.append("verifier did not accept the proof")
        row = base_row(common | {
            "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "prove_time": round(pr.details.get("timings", {}).get("prove", float("nan")), 4),
            "verify_time": round(vr.details.get("timings", {}).get("verify", float("nan")), 4),
            "peak_rss_mb": max(pr.guard["peak_rss_mb"], vr.guard["peak_rss_mb"]),
            "proof_size_bytes": pr.details.get("proof_bytes", ""),
            "logit_max_abs_err": err, "logit_mean_abs_err": err,
            "top1_agreement": int((q > threshold) == (float(ref[idx]) > threshold)) if pr.ok else "",
            "cpu_temp_c": pr.guard["cpu_temp_max_c"], "swap_increase_mb": max(pr.guard["swap_increase_mb"], vr.guard["swap_increase_mb"]),
            "sample_idx": idx, "valid": bool(pr.valid and vr.valid and verified),
            "invalid_reasons": "; ".join(reasons),
            "notes": f"{label}; 1 proof; fp32 reference = onnxruntime logit",
        })
        rows.append(row)
        return row

    print("\n[3/4] single-input run: prove + verify ...")
    first = cfg["runs"]["first_sample_index"]
    r0 = prove_and_verify(first, "single")
    print(f"  row {first}: prove {r0['prove_time']}s | verify {r0['verify_time']}s | proof {r0['proof_size_bytes']} B | "
          f"peak RSS {r0['peak_rss_mb']:.0f} MB | |logit err| {r0['logit_max_abs_err']:.2e} | valid {r0['valid']}")
    if not r0["valid"]:
        append_rows(repo_path("results/results.csv"), rows)
        print(f"STOP: the first proof is not valid ({r0['invalid_reasons']}). Not continuing.")
        return 1

    fid = None
    if cfg["runs"]["full_test_fidelity"]:
        print(f"\n[4/4a] fidelity on all {len(Xtest)} test rows (witness generation only) ...")
        circ = fw.quantized_logits(art, Xtest)
        fid = fidelity(circ, ref.astype(np.float64), threshold)
        print(f"  max |err| {fid['max_abs']:.3e} | mean |err| {fid['mean_abs']:.3e} | decision agreement {fid['top1']:.6f}")
        rows.append(base_row(common | {
            "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "logit_max_abs_err": fid["max_abs"], "logit_mean_abs_err": fid["mean_abs"], "top1_agreement": fid["top1"],
            "sample_idx": "ALL", "valid": True, "invalid_reasons": "",
            "notes": f"FULL-TEST fidelity over {len(Xtest)} rows (witness only, no proofs); timing columns are setup-only",
        }))

    print(f"\n[4/4b] {n_samples} additional proofs on random test rows (seed {cfg['runs']['seed']}) ...")
    rng = np.random.default_rng(cfg["runs"]["seed"])
    pool = [i for i in range(len(Xtest)) if i != first]
    picks = rng.choice(pool, size=min(n_samples, len(pool)), replace=False).tolist()
    for k, idx in enumerate(picks, 1):
        r = prove_and_verify(int(idx), "sample")
        print(f"  [{k}/{len(picks)}] row {idx}: prove {r['prove_time']}s verify {r['verify_time']}s valid {r['valid']}")

    append_rows(repo_path("results/results.csv"), rows)

    proofs = [r for r in rows if r["sample_idx"] != "ALL"]
    ok = [r for r in proofs if r["valid"]]
    summary: dict[str, Any] = {
        "run_id": run_id, "ezkl_version": fw.version, "srs_mode": srs_mode, "proofs": len(proofs), "valid_proofs": len(ok),
        "visibility_mode": vis, "scale": scale, "full_test_fidelity": fid,
    }
    if ok:
        for key in ("prove_time", "verify_time", "peak_rss_mb", "proof_size_bytes"):
            vals = [float(r[key]) for r in ok]
            summary[key] = {"median": statistics.median(vals), "min": min(vals), "max": max(vals)}
    out = repo_path(f"results/runs/{run_id}/phase2_summary.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2) + "\n")
    update_hash_log([run_dir / "settings.json", run_dir / "model.compiled", run_dir / "vk.key", run_dir / "pk.key", run_dir / "kzg.srs"])

    print("\n=== Summary ===")
    print(json.dumps(summary, indent=2))
    print(f"\nrows appended to results/results.csv; summary in {out.relative_to(REPO_ROOT)}")
    print("Reminder: a valid proof shows the QUANTIZED circuit ran correctly; it does not show the model is accurate or fair.")
    return 0 if len(ok) == len(proofs) else 1


if __name__ == "__main__":
    sys.exit(main())
