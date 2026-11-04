#!/usr/bin/env python3
"""Phase 6 (EZKL only): how large a CNN can EZKL prove on this laptop?

Usage (from the repository root, with the EZKL environment active; models come from models/mnist_cnn.py):
    python experiments/phase6_cnn_scaling.py [--config configs/phase6_cnn.yaml]
    options: --sizes 1 2 4   --force   --srs-mode insecure_local (tests only)   --no-memory-limit (tests only)

For each size k (ascending) it
  1. builds the circuit (setup, under the memory guard and a per-step timeout),
  2. evaluates the quantized circuit on `fidelity_rows` MNIST test images (witness only, also guarded),
  3. proves and verifies `proofs_per_size` images.
If a step runs out of memory (killed), exceeds the timeout, or fails, the size is recorded as a FINDING with the step
and the reason, and (by default) larger sizes are not attempted. Finished sizes are skipped on re-runs;
sizes are re-run only with --force. With --force, the previous cnn_k<k>.json is moved to results/phase6/replaced/
(never deleted), so an overwritten result can always be compared or restored.

cnn_summary.md is always rebuilt from ALL recorded sizes (every cnn_k<k>.json), not only the sizes of this run,
and lists the run each size comes from. Rebuild it without running anything:
    python experiments/phase6_cnn_scaling.py --summary-only

Outputs: results/phase6/cnn_k<k>.json, results/phase6/cnn_summary.md, rows in results/results.csv.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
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
from frameworks.base import StepResult  # noqa: E402
from frameworks.ezkl_wrapper import EzklFramework  # noqa: E402
from thesis_common import repo_path, start_run, update_hash_log  # noqa: E402


def classify_failure(step: StepResult) -> str:
    """Why a guarded step did not finish cleanly."""
    g = step.guard
    if g.get("timed_out"):
        return "timeout"
    if g.get("killed_suspected"):
        return "killed (memory limit or out-of-memory)"
    if "not downloading" in (step.details.get("error") or ""):
        return "SRS too large (download refused)"
    return "error"


def failure_record(k: int, stage: str, step: StepResult, extra: dict[str, Any]) -> dict[str, Any]:
    return {
        "k": k, "status": classify_failure(step), "failed_stage": stage,
        "reasons": step.guard.get("invalid_reasons", []), "error": (step.details.get("error") or "")[:300],
        "peak_rss_mb": step.guard.get("peak_rss_mb"), "wall_s": step.guard.get("wall_s"), **extra,
    }


def top1_stats(circuit: np.ndarray, ref: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    """Output-level fidelity and accuracy on the evaluated rows (10-class outputs)."""
    c, r = circuit.argmax(axis=1), ref.argmax(axis=1)
    return {
        "max_abs_logit_err": float(np.nanmax(np.abs(circuit - ref))), "mean_abs_logit_err": float(np.nanmean(np.abs(circuit - ref))),
        "top1_agreement": float((c == r).mean()), "circuit_accuracy": float((c == labels).mean()), "fp32_accuracy": float((r == labels).mean()),
    }


def summary_table(records: list[dict[str, Any]]) -> str:
    head = ("| k | parameters | FP32 test acc | status | circuit rows | logrows | setup s | pk MB | prove s | verify ms | proof KB | "
            "peak RSS MB | top-1 agreement | circuit acc (n rows) |\n|" + "---|" * 14)
    lines = [head]
    for r in records:
        if r["status"] != "ok":
            lines.append(f"| {r['k']} | {r['parameters']} | {100 * r['fp32_test_accuracy']:.2f}% | **{r['status']} at {r['failed_stage']}** | | | | | | | | "
                         f"{'' if r.get('peak_rss_mb') is None else format(r['peak_rss_mb'], '.0f')} | | |")
            continue
        c = r["cost"]
        f = r["fidelity"]
        lines.append(f"| {r['k']} | {r['parameters']} | {100 * r['fp32_test_accuracy']:.2f}% | ok | {r['circuit_rows']} | {r['logrows']} | {r['setup_s']:.1f} | "
                     f"{r['pk_bytes'] / 1e6:.0f} | {c['prove_s']['median']:.2f} | {1000 * c['verify_s']['median']:.1f} | {c['proof_bytes']['median'] / 1000:.1f} | "
                     f"{max(r['setup_peak_rss_mb'], c['peak_rss_mb']['median']):.0f} | {f['top1_agreement']:.3f} | {100 * f['circuit_accuracy']:.1f}% ({f['n']}) |")
    return "\n".join(lines) + "\n"


SIZE_FILE = re.compile(r"cnn_k(\d+)\.json")


def load_records(out_dir: Path) -> list[dict[str, Any]]:
    """Every recorded size (cnn_k<k>.json directly in out_dir), sorted by k. Files in replaced/ are not read."""
    files = [f for f in out_dir.glob("cnn_k*.json") if SIZE_FILE.fullmatch(f.name)]
    return sorted((json.loads(f.read_text()) for f in files), key=lambda r: r["k"])


def summary_text(records: list[dict[str, Any]]) -> str:
    ok = [r["k"] for r in records if r["status"] == "ok"]
    bad = [r for r in records if r["status"] != "ok"]
    finding = (f"Largest size proven: k={max(ok)}." if ok else "No size was proven.") + (
        f" First failure: k={bad[0]['k']} ({bad[0]['status']} at {bad[0]['failed_stage']})." if bad else " No failure within the sizes tried.")
    sources = "\n".join(f"- k={r['k']}: {r.get('run_id', 'run id not recorded')}" for r in records)
    return f"# Phase 6: CNN scaling with EZKL\n\n{summary_table(records)}\n{finding}\n\nSource run per size:\n{sources}\n"


def write_summary(out_dir: Path) -> str:
    text = summary_text(load_records(out_dir))
    (out_dir / "cnn_summary.md").write_text(text)
    return text


def keep_replaced(f: Path) -> Path | None:
    """Move an existing size file to out_dir/replaced/ before it is overwritten; returns the new path."""
    if not f.exists():
        return None
    old = json.loads(f.read_text())
    dest_dir = f.parent / "replaced"
    dest_dir.mkdir(exist_ok=True)
    dest = dest_dir / f"{f.stem}.{old.get('run_id', 'unknown-run')}.json"
    n = 1
    while dest.exists():
        dest = dest_dir / f"{f.stem}.{old.get('run_id', 'unknown-run')}.{n}.json"
        n += 1
    f.rename(dest)
    return dest


def run_size(k: int, cfg: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    metrics = json.loads((ctx["models_dir"] / f"metrics_mnist_cnn_k{k}.json").read_text())
    base = {"k": k, "parameters": metrics["parameters"], "fp32_test_accuracy": metrics["test_accuracy"], "run_id": ctx["run_id"],
            "ezkl_version": None, "scale": cfg["ezkl"]["scale"]}
    run_dir = ctx["base_dir"] / f"k{k}"
    fw = EzklFramework(run_dir, mem_gb=cfg["limits"]["mem_gb"], enforce_limit=ctx["enforce"], timeout_s=cfg["limits"]["step_timeout_s"])
    base["ezkl_version"] = fw.version
    run_args = dict(cfg["ezkl"]["run_args"]) | {"input_scale": None, "param_scale": None, "logrows": None}

    try:
        art = fw.setup(ctx["models_dir"] / f"mnist_cnn_k{k}.onnx", {
            "out_dir": str(run_dir), "calibration_data": str(ctx["calib_path"]), "calibration_target": cfg["ezkl"]["calibration"]["target"],
            "calibration_scales": [cfg["ezkl"]["scale"]], "run_args": run_args, "srs_mode": ctx["srs_mode"]})
    except RuntimeError as exc:
        step = fw._last.get("setup")
        rec = failure_record(k, "setup", step, base) if step else {**base, "status": "error", "failed_stage": "setup", "error": str(exc)[:300]}
        print(f"  setup FAILED: {rec['status']} | {rec.get('reasons')} | {rec.get('error', '')[:120]}")
        return rec
    s = art.setup_result
    ra = art.settings["run_args"]
    print(f"  setup {s.core_seconds:.1f}s | rows {art.settings['num_rows']} | logrows {ra['logrows']} | pk {s.details['sizes']['pk'] / 1e6:.0f} MB "
          f"| peak RSS {s.guard['peak_rss_mb']:.0f} MB | valid {s.valid}")
    base |= {"circuit_rows": art.settings["num_rows"], "total_assignments": art.settings["total_assignments"], "logrows": ra["logrows"],
             "setup_s": s.core_seconds, "setup_peak_rss_mb": s.guard["peak_rss_mb"], "pk_bytes": s.details["sizes"]["pk"],
             "vk_bytes": s.details["sizes"]["vk"], "srs_sha256": s.details["srs_sha256"], "settings_run_args": ra}

    n = len(ctx["X"])
    out, fres = fw.fidelity_guarded(art, ctx["X"], tag=f"fid_k{k}")
    if out is None or np.isnan(out).any():
        rec = failure_record(k, "fidelity (witness generation)", fres, base)
        print(f"  fidelity FAILED: {rec['status']} | {rec.get('reasons')}")
        return rec
    fid = top1_stats(out, ctx["ref"], ctx["labels"]) | {"n": n}
    print(f"  fidelity on {n} test images: top-1 agreement {fid['top1_agreement']:.3f}, max |logit err| {fid['max_abs_logit_err']:.2e}, "
          f"circuit accuracy {100 * fid['circuit_accuracy']:.1f}% (FP32 {100 * fid['fp32_accuracy']:.1f}%)")

    common = {
        "framework": "ezkl", "framework_version": fw.version, "model": f"mnist_cnn_k{k}", "dataset": "mnist",
        "visibility_mode": "in:{input_visibility}/out:{output_visibility}/params:{param_visibility}".format(**cfg["ezkl"]["run_args"]),
        "scale/bit_width": f"input_scale={ra['input_scale']};param_scale={ra['param_scale']}",
        "calibration_settings": json.dumps({"target": cfg["ezkl"]["calibration"]["target"], "scales": [cfg["ezkl"]["scale"]], "logrows": ra["logrows"],
                                            "num_rows": art.settings["num_rows"], "total_assignments": art.settings["total_assignments"]}),
        "run_id": ctx["run_id"], "srs_mode": ctx["srs_mode"], "memory_limit_enforced": ctx["enforce"], "setup_time": round(s.core_seconds, 4),
        "pk_size_bytes": s.details["sizes"]["pk"], "vk_size_bytes": s.details["sizes"]["vk"], "circuit_size": art.settings["num_rows"],
    }
    rows, prove_t, verify_t, proof_b, rss, flags = [], [], [], [], [], []
    for i in range(min(cfg["runs"]["proofs_per_size"], n)):
        inp = run_dir / f"input_{i}.json"
        inp.write_text(json.dumps({"input_data": [ctx["X"][i].astype(float).reshape(-1).tolist()]}))
        proof_path, pr = fw.prove(art, inp, tag=f"k{k}_{i}")
        if not pr.ok:
            rec = failure_record(k, f"prove (image {i})", pr, base) | {"fidelity": fid}
            print(f"  prove FAILED: {rec['status']} | {rec.get('reasons')}")
            if rows:
                p2.append_rows(repo_path("results/results.csv"), rows)
            return rec
        verified, vr = fw.verify(art, proof_path)
        valid = bool(pr.valid and vr.valid and verified)
        reasons = pr.guard["invalid_reasons"] + vr.guard["invalid_reasons"] + ([] if verified else ["verifier did not accept the proof"])
        q = np.array(pr.details["rescaled_outputs"][0])
        err = float(np.abs(q - ctx["ref"][i]).max())
        rows.append(p2.base_row(common | {
            "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "prove_time": round(pr.details["timings"]["prove"], 4), "verify_time": round(vr.details["timings"]["verify"], 4),
            "peak_rss_mb": max(pr.guard["peak_rss_mb"], vr.guard["peak_rss_mb"]), "proof_size_bytes": pr.details["proof_bytes"],
            "logit_max_abs_err": err, "logit_mean_abs_err": float(np.abs(q - ctx["ref"][i]).mean()),
            "top1_agreement": int(q.argmax() == ctx["ref"][i].argmax()), "cpu_temp_c": pr.guard["cpu_temp_max_c"],
            "swap_increase_mb": max(pr.guard["swap_increase_mb"], vr.guard["swap_increase_mb"]),
            "sample_idx": i, "valid": valid, "invalid_reasons": "; ".join(reasons),
            "notes": f"phase6 cnn k={k}; top1 = argmax of the 10 logits; fp32 reference = onnxruntime"}))
        flags.append(valid)
        if valid:
            prove_t.append(pr.details["timings"]["prove"]); verify_t.append(vr.details["timings"]["verify"])
            proof_b.append(float(pr.details["proof_bytes"])); rss.append(max(pr.guard["peak_rss_mb"], vr.guard["peak_rss_mb"]))
    p2.append_rows(repo_path("results/results.csv"), rows)
    print(f"  {sum(flags)}/{len(flags)} proofs valid" + (f" | prove median {statistics.median(prove_t):.1f}s" if prove_t else ""))
    update_hash_log([art.paths["settings"], art.paths["compiled"], art.paths["vk"], art.paths["pk"], art.paths["srs"]])
    if not prove_t:
        # Proofs were produced but none passed the measurement rules (verifier acceptance, no swap growth, no kill, no throttling).
        reasons = sorted({x for r in rows for x in str(r["invalid_reasons"]).split("; ") if x})
        print(f"  no valid measurement: {reasons}")
        return {**base, "status": "invalid measurement", "failed_stage": "proofs not valid", "reasons": reasons, "fidelity": fid,
                "unvalidated_prove_s": [float(r["prove_time"]) for r in rows], "unvalidated_verify_s": [float(r["verify_time"]) for r in rows],
                "peak_rss_mb": max(float(r["peak_rss_mb"]) for r in rows)}
    st = lambda v: {"median": statistics.median(v), "min": min(v), "max": max(v)}
    return {**base, "status": "ok", "fidelity": fid, "proofs": len(flags), "valid_proofs": sum(flags),
            "cost": {"prove_s": st(prove_t), "verify_s": st(verify_t), "proof_bytes": st(proof_b), "peak_rss_mb": st(rss)}}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/phase6_cnn.yaml")
    ap.add_argument("--sizes", nargs="+", type=int)
    ap.add_argument("--force", action="store_true", help="re-run sizes that are already recorded (old files go to replaced/)")
    ap.add_argument("--summary-only", action="store_true", help="rebuild cnn_summary.md from the recorded sizes; run nothing")
    ap.add_argument("--srs-mode", choices=["download", "insecure_local"])
    ap.add_argument("--no-memory-limit", action="store_true")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(repo_path(args.config)))
    out_dir = repo_path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.summary_only:
        print(write_summary(out_dir))
        return 0
    srs_mode = args.srs_mode or cfg["ezkl"]["srs_mode"]
    if srs_mode == "insecure_local":
        print("WARNING: insecure_local SRS is for tests only. Do NOT report these results.")
    sizes = args.sizes or cfg["cnn"]["sizes"]

    run_id = start_run("phase6_cnn_scaling")
    print(f"run_id: {run_id} | sizes {sizes} | step timeout {cfg['limits']['step_timeout_s']}s | memory limit {cfg['limits']['mem_gb']} GiB")
    proc = repo_path(cfg["data"]["processed_dir"])
    test = np.load(proc / "test.npz", allow_pickle=False)
    n = cfg["runs"]["fidelity_rows"]
    X, labels = test["X"][:n].astype(np.float32), test["y"][:n].astype(int)
    val = np.load(proc / "val.npz", allow_pickle=False)["X"][: cfg["ezkl"]["calibration"]["rows"]].astype(float)
    base_dir = repo_path(cfg["artifacts_dir"]) / run_id
    base_dir.mkdir(parents=True, exist_ok=True)
    calib_path = base_dir / "calibration.json"
    calib_path.write_text(json.dumps({"input_data": [val.reshape(-1).tolist()]}))

    from mnist_cnn import onnx_outputs_per_sample
    models_dir = repo_path(cfg["cnn"]["out_dir"])
    ctx: dict[str, Any] = {"models_dir": models_dir, "base_dir": base_dir, "calib_path": calib_path, "run_id": run_id, "srs_mode": srs_mode,
                           "enforce": cfg["limits"]["enforce_limit"] and not args.no_memory_limit, "X": X, "labels": labels}
    records: list[dict[str, Any]] = []
    stopped = False
    for k in sizes:
        f = out_dir / f"cnn_k{k}.json"
        if f.exists() and not args.force:
            rec = json.loads(f.read_text())
            print(f"\n[skip] k={k} already recorded: {rec['status']}")
            records.append(rec)
            stopped = stopped or (rec["status"] != "ok" and cfg["limits"]["stop_after_failure"])
            continue
        if stopped:
            print(f"\n[not attempted] k={k}: a smaller size already failed")
            continue
        print(f"\n=== CNN k={k} ===")
        ctx["ref"] = onnx_outputs_per_sample(str(models_dir / f"mnist_cnn_k{k}.onnx"), X)
        rec = run_size(k, cfg, ctx)
        moved = keep_replaced(f)
        if moved is not None:
            print(f"  previous result for k={k} kept as {moved.relative_to(out_dir)}")
        f.write_text(json.dumps(rec, indent=2, default=float) + "\n")
        records.append(rec)
        if rec["status"] != "ok" and cfg["limits"]["stop_after_failure"]:
            stopped = True

    # The summary covers every recorded size, including sizes not run in this invocation.
    print("\n=== Summary (all recorded sizes) ===\n" + write_summary(out_dir))
    return 0


if __name__ == "__main__":
    sys.exit(main())
