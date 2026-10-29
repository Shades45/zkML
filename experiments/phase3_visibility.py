#!/usr/bin/env python3
"""Phase 3: run the same logistic regression under different EZKL visibility settings.

Usage (from the repository root, with the EZKL environment active):
    python experiments/phase3_visibility.py [--config configs/phase3_modes.yaml]
    options for quick tests only: --proofs N, --fidelity-rows N, --srs-mode insecure_local,
                                  --no-memory-limit, --only NAME [NAME ...]

For every mode it measures cost (setup, prove, verify, sizes, circuit rows, peak RSS), fidelity of the
quantized circuit against FP32 on a fixed subset, and what a verifier can actually read in the proof
(counted from the proof's public inputs, not copied from documentation).

Outputs: rows in results/results.csv, plus in results/runs/<run_id>/:
    phase3_matrix.json            full per-mode record
    phase3_visibility_table.md    table to paste into docs/security_matrix.md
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

VISIBILITY_KEYS = {"input": "input_visibility", "output": "output_visibility", "params": "param_visibility"}


def mode_label(mode: dict[str, Any]) -> str:
    return f"in:{mode['input']}/out:{mode['output']}/params:{mode['params']}"


def describe_exposure(summary: dict[str, int] | None, mode: dict[str, Any]) -> str:
    """What a verifier can read, from the COUNTS observed in the proof's public inputs."""
    if not summary:
        return "unknown (no public summary recorded)"
    parts = []
    if summary.get("rescaled_inputs", 0):
        parts.append(f"inputs ({summary['rescaled_inputs']} values)")
    if summary.get("processed_inputs", 0):
        parts.append("hash of inputs")
    if summary.get("processed_params", 0):
        parts.append("hash of weights")
    if summary.get("rescaled_outputs", 0):
        parts.append(f"outputs ({summary['rescaled_outputs']})")
    if summary.get("processed_outputs", 0):
        parts.append("hash of outputs")
    if mode["params"] == "polycommit":
        parts.append("weight commitment carried in the proof (how to check it: UNVERIFIED)")
    return "; ".join(parts) if parts else "nothing readable"


def summarize(values: list[float]) -> dict[str, float] | None:
    return {"median": statistics.median(values), "min": min(values), "max": max(values)} if values else None


def markdown_table(records: list[dict[str, Any]]) -> str:
    head = ("| mode | input | weights | output | verifier can read | circuit rows | setup s | prove s (median) | "
            "verify ms (median) | proof KB | pk MB | vk KB | peak RSS MB | max logit err | valid |\n"
            "|" + "---|" * 15)
    lines = [head]
    for r in records:
        m = r["mode"]
        c = r["cost"]
        f = lambda key, scale=1.0, nd=2: "n/a" if c.get(key) is None else f"{c[key]['median'] * scale:.{nd}f}"
        lines.append(
            f"| {m['name']} | {m['input']} | {m['params']} | {m['output']} | {r['exposure']} | {r['circuit_rows']} | "
            f"{r['setup_s']:.1f} | {f('prove')} | {f('verify', 1000, 1)} | {f('proof_bytes', 1 / 1000, 1)} | "
            f"{r['pk_bytes'] / 1e6:.0f} | {r['vk_bytes'] / 1e3:.0f} | {f('peak_rss_mb', 1, 0)} | "
            f"{'n/a' if r['fidelity'] is None else format(r['fidelity']['max_abs'], '.2e')} | "
            f"{r['valid_proofs']}/{r['proofs']} |"
        )
    return "\n".join(lines) + "\n"


def run_mode(mode: dict[str, Any], cfg: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    run_dir = ctx["base_dir"] / mode["name"]
    run_dir.mkdir(parents=True, exist_ok=True)
    fw = EzklFramework(run_dir, mem_gb=cfg["memory"]["mem_gb"], enforce_limit=ctx["enforce"])
    run_args = {VISIBILITY_KEYS[k]: mode[k] for k in VISIBILITY_KEYS} | {"input_scale": None, "param_scale": None, "logrows": None}
    art = fw.setup(ctx["model_path"], {
        "out_dir": str(run_dir), "calibration_data": str(ctx["calib_path"]), "calibration_target": cfg["calibration"]["target"],
        "calibration_scales": cfg["calibration"].get("scales"), "run_args": run_args, "srs_mode": ctx["srs_mode"],
    })
    s = art.setup_result
    ra = art.settings["run_args"]
    common = {
        "framework": "ezkl", "framework_version": fw.version, "model": cfg["model_name"], "dataset": cfg["dataset"],
        "visibility_mode": mode_label(mode), "scale/bit_width": f"input_scale={ra['input_scale']};param_scale={ra['param_scale']}",
        "calibration_settings": json.dumps({"target": cfg["calibration"]["target"], "scales": cfg["calibration"].get("scales"),
                                            "logrows": ra["logrows"], "num_rows": art.settings["num_rows"],
                                            "total_assignments": art.settings["total_assignments"]}),
        "run_id": ctx["run_id"], "srs_mode": ctx["srs_mode"], "memory_limit_enforced": ctx["enforce"],
        "setup_time": round(s.core_seconds, 4), "pk_size_bytes": s.details["sizes"]["pk"],
        "vk_size_bytes": s.details["sizes"]["vk"], "circuit_size": art.settings["num_rows"],
    }
    print(f"  setup {s.core_seconds:.1f}s | rows {art.settings['num_rows']} | logrows {ra['logrows']} | "
          f"pk {s.details['sizes']['pk'] / 1e6:.0f} MB | vk {s.details['sizes']['vk'] / 1e3:.0f} KB | valid {s.valid}")

    # fidelity on a fixed prefix of the test set (witness only)
    fid = None
    n_fid = min(ctx["fidelity_rows"], len(ctx["X"]))
    if n_fid:
        circ = fw.quantized_logits(art, ctx["X"][:n_fid], progress_every=0)
        if not np.isnan(circ).any():
            fid = p2.fidelity(circ, ctx["ref"][:n_fid].astype(np.float64), ctx["threshold"])
            print(f"  fidelity on first {n_fid} rows: max |err| {fid['max_abs']:.2e}, decision agreement {fid['top1']:.4f}")
        else:
            print("  fidelity: circuit output not readable in the witness for this mode")

    rows, times, sizes, rss, verified_all = [], [], [], [], []
    public_summary = None
    for idx in ctx["indices"]:
        inp = run_dir / f"input_{idx}.json"
        inp.write_text(json.dumps({"input_data": [ctx["X"][idx].astype(float).tolist()]}))
        proof_path, pr = fw.prove(art, inp, tag=f"{mode['name']}_{idx}")
        verified, vr = fw.verify(art, proof_path)
        public_summary = vr.details.get("public_summary", public_summary)
        outs = pr.details.get("rescaled_outputs") or []
        q = outs[0][0] if outs else float("nan")
        err = abs(q - float(ctx["ref"][idx])) if outs else float("nan")
        reasons = pr.guard["invalid_reasons"] + vr.guard["invalid_reasons"] + ([] if verified else ["verifier did not accept the proof"])
        valid = bool(pr.valid and vr.valid and verified)
        row = p2.base_row(common | {
            "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "prove_time": round(pr.details.get("timings", {}).get("prove", float("nan")), 4),
            "verify_time": round(vr.details.get("timings", {}).get("verify", float("nan")), 4),
            "peak_rss_mb": max(pr.guard["peak_rss_mb"], vr.guard["peak_rss_mb"]),
            "proof_size_bytes": pr.details.get("proof_bytes", ""),
            "logit_max_abs_err": err, "logit_mean_abs_err": err,
            "top1_agreement": int((q > ctx["threshold"]) == (float(ctx["ref"][idx]) > ctx["threshold"])) if outs else "",
            "cpu_temp_c": pr.guard["cpu_temp_max_c"],
            "swap_increase_mb": max(pr.guard["swap_increase_mb"], vr.guard["swap_increase_mb"]),
            "sample_idx": idx, "valid": valid, "invalid_reasons": "; ".join(reasons),
            "notes": f"phase3 mode={mode['name']}; fp32 reference = onnxruntime logit",
        })
        rows.append(row)
        verified_all.append(valid)
        if valid:
            times.append((row["prove_time"], row["verify_time"]))
            sizes.append(float(row["proof_size_bytes"]))
            rss.append(float(row["peak_rss_mb"]))
    p2.append_rows(repo_path("results/results.csv"), rows)

    cost = {
        "prove": summarize([t[0] for t in times]), "verify": summarize([t[1] for t in times]),
        "proof_bytes": summarize(sizes), "peak_rss_mb": summarize(rss),
    }
    exposure = describe_exposure(public_summary, mode)
    print(f"  {sum(verified_all)}/{len(verified_all)} proofs valid | verifier can read: {exposure}")
    update_hash_log([art.paths["settings"], art.paths["compiled"], art.paths["vk"], art.paths["pk"], art.paths["srs"]])
    return {
        "mode": mode, "exposure": exposure, "public_summary": public_summary, "settings_run_args": ra,
        "circuit_rows": art.settings["num_rows"], "setup_s": s.core_seconds, "setup_stage_s": s.details["timings"],
        "pk_bytes": s.details["sizes"]["pk"], "vk_bytes": s.details["sizes"]["vk"], "srs_bytes": s.details["sizes"]["srs"],
        "srs_sha256": s.details["srs_sha256"], "fidelity": fid, "cost": cost,
        "proofs": len(verified_all), "valid_proofs": sum(verified_all),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/phase3_modes.yaml")
    ap.add_argument("--proofs", type=int, help="override runs.proofs_per_mode (tests)")
    ap.add_argument("--fidelity-rows", type=int, help="override runs.fidelity_rows (tests)")
    ap.add_argument("--srs-mode", choices=["download", "insecure_local"])
    ap.add_argument("--no-memory-limit", action="store_true")
    ap.add_argument("--only", nargs="+", help="run only the named modes")
    args = ap.parse_args()

    with open(repo_path(args.config)) as fh:
        cfg = yaml.safe_load(fh)
    p1 = load_config(cfg["phase1_config"])
    srs_mode = args.srs_mode or cfg["srs_mode"]
    if srs_mode == "insecure_local":
        print("WARNING: insecure_local SRS is for tests only. Do NOT report these results.")
    modes = [m for m in cfg["modes"] if not args.only or m["name"] in args.only]
    n_proofs = args.proofs if args.proofs is not None else cfg["runs"]["proofs_per_mode"]
    fidelity_rows = args.fidelity_rows if args.fidelity_rows is not None else cfg["runs"]["fidelity_rows"]

    run_id = start_run("phase3_visibility")
    print(f"run_id: {run_id} | modes: {[m['name'] for m in modes]}")
    processed = repo_path(p1["data"]["processed_dir"])
    X = np.load(processed / "test.npz", allow_pickle=False)["X"].astype(np.float32)
    calib_rows = np.load(processed / f"{cfg['calibration']['source_split']}.npz", allow_pickle=False)["X"][: cfg["calibration"]["rows"]].astype(float)
    base_dir = repo_path(cfg["artifacts_dir"]) / cfg["model_name"] / run_id
    base_dir.mkdir(parents=True, exist_ok=True)
    calib_path = base_dir / "calibration.json"
    calib_path.write_text(json.dumps({"input_data": [calib_rows.reshape(-1).tolist()]}))

    model_path = repo_path(cfg["model_onnx"])
    from export_onnx import onnx_logits_per_sample
    ref = onnx_logits_per_sample(str(model_path), X)
    rng = np.random.default_rng(cfg["runs"]["seed"])
    indices = [int(i) for i in rng.choice(len(X), size=min(n_proofs, len(X)), replace=False)]
    print(f"proof rows (same in every mode): {indices}")

    ctx = {"base_dir": base_dir, "model_path": model_path, "calib_path": calib_path, "run_id": run_id, "srs_mode": srs_mode,
           "enforce": cfg["memory"]["enforce_limit"] and not args.no_memory_limit, "X": X, "ref": ref, "indices": indices,
           "fidelity_rows": fidelity_rows, "threshold": p1["train"]["threshold_logit"]}
    records = []
    for k, mode in enumerate(modes, 1):
        print(f"\n[{k}/{len(modes)}] {mode['name']}  ({mode_label(mode)})")
        try:
            records.append(run_mode(mode, cfg, ctx))
        except Exception as exc:  # one failing mode must not hide the others; record it as a finding
            print(f"  FAILED: {exc!r}")
            records.append({"mode": mode, "failed": repr(exc)})

    out_dir = repo_path(f"results/runs/{run_id}")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "phase3_matrix.json").write_text(json.dumps(records, indent=2) + "\n")
    good = [r for r in records if "failed" not in r]
    table = markdown_table(good)
    (out_dir / "phase3_visibility_table.md").write_text(table)
    print("\n=== Visibility modes ===\n" + table)
    for r in records:
        if "failed" in r:
            print(f"FAILED MODE {r['mode']['name']}: {r['failed']}")
    print(f"saved: results/runs/{run_id}/phase3_matrix.json and phase3_visibility_table.md")
    print("Reminder: 'private' hides a value from the verifier only; whoever holds the compiled circuit still has the weights.")
    return 0 if all("failed" not in r and r["valid_proofs"] == r["proofs"] for r in records) else 1


if __name__ == "__main__":
    sys.exit(main())
