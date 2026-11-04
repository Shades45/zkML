#!/usr/bin/env python3
"""Live demo (about a minute): prove and verify one private-ML inference, then try to cheat.

Usage (from the repository root, EZKL environment; or simply `python run_project.py demo`):
    python experiments/demo.py [--row 0] [--srs-mode insecure_local] [--no-memory-limit]

Setting: logistic regression on UCI Adult, EZKL, input public, output public, weights HASHED
(a public hash identifies the model without revealing the weights).
  1. Build the circuit, prove one test row, verify: the verifier accepts.
  2. Show exactly what the verifier can read (decoded from the proof's public instances).
  3. Cheat four ways; every attempt is rejected (by the verifier or by the claim check).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
for sub in ("", "models", "experiments", "security_tests"):
    sys.path.insert(0, str(REPO_ROOT / sub) if sub else str(REPO_ROOT))

import security_helpers as sh  # noqa: E402
from frameworks.ezkl_wrapper import EzklFramework  # noqa: E402
from thesis_common import load_config, repo_path, start_run  # noqa: E402


def line(text: str = "") -> None:
    print(text, flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--row", type=int, default=0, help="test row to prove")
    ap.add_argument("--srs-mode", choices=["download", "insecure_local"], default="download")
    ap.add_argument("--no-memory-limit", action="store_true", help="tests only")
    args = ap.parse_args()
    if args.srs_mode == "insecure_local":
        line("WARNING: insecure_local SRS is for tests only.")

    import ezkl

    p1 = load_config("configs/phase1.yaml")
    processed = repo_path(p1["data"]["processed_dir"])
    X = np.load(processed / "test.npz", allow_pickle=False)["X"].astype(np.float32)
    val = np.load(processed / "val.npz", allow_pickle=False)["X"][:100].astype(float)
    model = repo_path("models/saved/logreg.onnx")
    run_id = start_run("demo")
    base = repo_path("artifacts/ezkl/demo") / run_id
    base.mkdir(parents=True, exist_ok=True)
    calib = base / "calibration.json"
    calib.write_text(json.dumps({"input_data": [val.reshape(-1).tolist()]}))

    line("=" * 72)
    line("DEMO: verifiable private ML inference with zero-knowledge proofs (EZKL)")
    line("=" * 72)
    line("Model : logistic regression trained on UCI Adult (income > 50K)")
    line("Mode  : input PUBLIC, output PUBLIC, weights HASHED (public hash identifies the model)\n")

    fw = EzklFramework(base, mem_gb=20, enforce_limit=not args.no_memory_limit, timeout_s=900)
    line("[1/4] Building the circuit and keys (settings, calibration, compile, SRS, setup) ...")
    art = fw.setup(model, {
        "out_dir": str(base), "calibration_data": str(calib), "calibration_target": "resources", "calibration_scales": [13],
        "run_args": {"input_visibility": "public", "output_visibility": "public", "param_visibility": "hashed/public",
                     "input_scale": None, "param_scale": None, "logrows": None},
        "srs_mode": args.srs_mode})
    scale = int(art.settings["run_args"]["input_scale"])
    line(f"      done in {art.setup_result.core_seconds:.1f}s | circuit rows {art.settings['num_rows']} | quantization scale {scale}\n")

    line(f"[2/4] Proving test row {args.row} and verifying ...")
    inp = base / "input.json"
    inp.write_text(json.dumps({"input_data": [X[args.row].astype(float).tolist()]}))
    proof_path, pr = fw.prove(art, inp, tag="demo")
    verified, vr = fw.verify(art, proof_path)
    if not (pr.ok and verified):
        line(f"      FAILED: {pr.details.get('error') or vr.details.get('error')}")
        return 1
    proof = sh.load_json(proof_path)
    lay = sh.layout("hashed_weights", X.shape[1])
    inst = proof["instances"][0]
    out_scale = int(art.settings["model_output_scales"][0])  # the output can sit at a different scale than the input
    out = ezkl.felt_to_float(inst[lay["output"]], out_scale)
    try:  # the FP32 reference needs onnxruntime, which the EZKL environment may not have
        from export_onnx import onnx_logits_per_sample
        ref = float(onnx_logits_per_sample(str(model), X[args.row:args.row + 1])[0])
    except ImportError:
        ref = None
    line(f"      proof size {pr.details['proof_bytes'] / 1000:.1f} KB | prove {pr.details['timings']['prove']:.2f}s | verify {vr.details['timings']['verify'] * 1000:.0f} ms")
    line("      VERIFIER ACCEPTS THE PROOF\n")
    line("      What the verifier can read (decoded from the proof's public instances):")
    line(f"        model identity : hash of the weights {inst[lay['hash']][:16]}...  (the weights themselves are not revealed)")
    line(f"        input          : {len(lay['inputs'])} public values, first three {[round(ezkl.felt_to_float(inst[i], scale), 3) for i in lay['inputs'][:3]]}")
    line(f"        output (logit) : {out:+.4f}  ->  predicted class {'> 50K' if out > 0 else '<= 50K'}   {'(FP32 model: %+.4f, difference %.1e)' % (ref, abs(out - ref)) if ref is not None else '(FP32 comparison skipped: onnxruntime not installed here)'}\n")

    witness = sh.load_json(art.directory / "witness_demo.json")
    claim = {"input": [float(x) for x in X[args.row]], "output": out,
             "weights_hash": witness["processed_params"]["poseidon_hash"][0]}
    ok, why = sh.check_claim(proof, claim, lay, scale, output_scale=out_scale)
    line(f"      Claim check against the trusted model hash, the intended input and the output: {'PASSES' if ok else 'FAILS ' + str(why)}\n")

    line("[3/4] Now try to cheat. Each attempt must be rejected.")
    other_input = dict(claim, input=[float(x) for x in X[args.row + 1]])
    cases = [
        ("change the output by +0.01", sh.set_instance(proof, lay["output"], ezkl.float_to_felt(out + 0.01, out_scale)), claim),
        ("flip one byte of the proof", sh.flip_proof_byte(proof), claim),
        ("replace the weight hash (pretend it is another model)", sh.set_instance(proof, lay["hash"], ezkl.float_to_felt(0.5, 0)), claim),
        ("present the honest proof for a different input than was proven", proof, other_input),
    ]
    rejected = 0
    (base / "cases").mkdir(exist_ok=True)
    for i, (name, tampered, case_claim) in enumerate(cases, 1):
        accepted, step = fw.verify(art, sh.save_json(tampered, base / "cases" / f"case{i}.json"))
        claim_ok, reasons = sh.check_claim(tampered, case_claim, lay, scale, output_scale=out_scale)
        stopped_by = []
        if not accepted:
            stopped_by.append("verifier: " + sh.classify_error(step.details.get("error")))
        if not claim_ok:
            stopped_by.append("claim check: " + reasons[0])
        caught = bool(stopped_by)
        rejected += caught
        line(f"      {i}. {name}\n         -> {'REJECTED' if caught else 'ACCEPTED (!)'} ({'; '.join(stopped_by) or 'nothing stopped it'})")
    line(f"\n[4/4] Result: {rejected}/{len(cases)} cheating attempts rejected.\n")
    line("What this shows : the quantized circuit really ran on the stated public values, and tampering is caught.")
    line("What it does not: that the model is accurate or fair, that hidden values stay hidden (zero-knowledge is not tested here),")
    line("                  or where the downloaded SRS (trusted setup) comes from. EZKL is third-party software; see docs/RUNNING.md.")
    return 0 if rejected == len(cases) else 1


if __name__ == "__main__":
    sys.exit(main())
