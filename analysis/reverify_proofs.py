#!/usr/bin/env python3
"""Re-verify every saved proof of one run, independently of the harness (EZKL environment).

    python analysis/reverify_proofs.py                          # the Phase 2 run the thesis cites
    python analysis/reverify_proofs.py --run-id phase2_ezkl-20261106T115910Z
    python analysis/reverify_proofs.py --latest                 # the newest Phase 2 run on this machine
    python analysis/reverify_proofs.py --dir artifacts/ezkl/logreg/<run_id>

For each proof_*.json in the run's artifact folder it:
  1. calls ezkl.verify(proof, settings, vk, srs) again, with the exact files the run used
     (read from the run's setup_*_args.json), and reports ACCEPTED / REJECTED;
  2. decodes the proof's public output (the logit, from the authenticated `instances`) and the predicted class;
  3. when the input is public (Phase 2), decodes the input values inside the proof and checks they are the saved test row
     (input_<row>.json), so each proof is tied to one known test row;
  4. shows what the harness recorded for that proof in results/results.csv (valid flag, logit error vs FP32);
  5. prints the proof file's SHA-256, so the file can be identified later.
Control: one byte of a copy of the first proof is changed; that copy MUST be rejected, which shows the check is real.
Nothing in the run folder is modified. Output: a table on screen and results/tables/reverify_<run_id>.csv.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import re
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
from results_tables import Table, render_text  # noqa: E402


def run_paths(run_dir: Path) -> dict[str, str]:
    """The settings / vk / srs paths the run itself used (written by the harness at setup)."""
    args = sorted(run_dir.glob("setup_*_args.json"))
    if args:
        p = json.loads(args[0].read_text()).get("paths") or {}
        if all(k in p for k in ("settings", "vk", "srs")):
            return p
    # fallback: files directly in the run folder
    p = {"settings": run_dir / "settings.json", "vk": run_dir / "vk.key", "srs": run_dir / "kzg.srs"}
    return {k: str(v) for k, v in p.items()}


def verify(ezkl, proof: Path, P: dict[str, str]) -> tuple[bool, str]:
    try:
        return bool(ezkl.verify(str(proof), P["settings"], P["vk"], P["srs"])), ""
    except Exception as exc:  # EZKL raises on malformed proofs; that is a rejection
        return False, str(exc).splitlines()[0][:80]


def output_of(ezkl, proof: dict, out_scale: int) -> float | None:
    inst = proof.get("instances") or []
    if not inst or not inst[-1]:
        return None
    return float(ezkl.felt_to_float(inst[-1][-1], out_scale))


def input_check(ezkl, proof: dict, settings: dict, run_dir: Path, tag: str) -> str:
    """Does the public input inside the proof equal the saved test row? 'n/a' when the input is not public."""
    vis = settings.get("run_args", {}).get("input_visibility")
    inst = proof.get("instances") or []
    if vis != "Public" or len(inst) < 1:
        return "n/a (input not public)"
    m = re.search(r"_(\d+)$", tag)
    cand = [run_dir / f"input_{m.group(1)}.json"] if m else []
    cand += [run_dir / "in.json"]
    f = next((c for c in cand if c.exists()), None)
    if f is None:
        return "no input file"
    x = [float(v) for v in json.loads(f.read_text())["input_data"][0]]
    s_in = int((settings.get("model_input_scales") or [settings["run_args"]["input_scale"]])[0])
    flat = [h for group in inst for h in group]          # EZKL lists the public inputs first, then the outputs
    if len(flat) <= len(x):
        return f"too few public values ({len(flat)} for {len(x)} inputs)"
    got = [float(ezkl.felt_to_float(h, s_in)) for h in flat[:len(x)]]
    tol = 0.5 / 2 ** s_in + 1e-9                       # one rounding step at the input scale
    bad = sum(abs(a - b) > tol for a, b in zip(got, x))
    return f"yes ({len(x)} values)" if bad == 0 else f"NO ({bad} of {len(x)} values differ)"


def csv_rows(run_id: str) -> dict[str, dict]:
    f = ROOT / "results" / "results.csv"
    if not f.exists():
        return {}
    with f.open(newline="", encoding="utf-8") as fh:
        return {r["sample_idx"]: r for r in csv.DictReader(fh) if r.get("run_id") == run_id}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Re-verify every saved proof of a run")
    ap.add_argument("--run-id")
    ap.add_argument("--latest", action="store_true", help="the newest phase2_ezkl-* run in artifacts/ezkl/logreg")
    ap.add_argument("--dir", help="artifact folder of the run (default: artifacts/ezkl/logreg/<run-id>)")
    args = ap.parse_args(argv)
    import ezkl

    run_id = args.run_id
    if args.latest and not run_id and not args.dir:
        runs = sorted((ROOT / "artifacts" / "ezkl" / "logreg").glob("phase2_ezkl-*"))
        run_id = runs[-1].name if runs else None
    if not run_id and not args.dir:
        cfg = ROOT / "configs" / "thesis_runs.json"
        run_id = json.loads(cfg.read_text()).get("phase2") if cfg.exists() else None
    run_dir = Path(args.dir) if args.dir else ROOT / "artifacts" / "ezkl" / "logreg" / str(run_id)
    if not run_dir.is_absolute():
        run_dir = ROOT / run_dir
    proofs = sorted(run_dir.glob("proof_*.json"))
    if not proofs:
        print(f"No proof files found in {run_dir}. The artifacts folder is not in git: run this on the machine that made the proofs.")
        return 2
    P = run_paths(run_dir)
    settings = json.loads(Path(P["settings"]).read_text())
    out_scale = int((settings.get("model_output_scales") or [settings["run_args"]["input_scale"]])[0])

    recorded = csv_rows(run_dir.name)
    rows, accepted, inputs_ok = [], 0, 0
    for p in proofs:
        tag = p.stem.replace("proof_", "")
        m = re.search(r"_(\d+)$", tag)
        row_idx = m.group(1) if m else ""
        ok, err = verify(ezkl, p, P)
        accepted += ok
        proof = json.loads(p.read_text())
        logit = output_of(ezkl, proof, out_scale)
        inp = input_check(ezkl, proof, settings, run_dir, tag)
        inputs_ok += inp.startswith("yes")
        rec = recorded.get(row_idx, {})
        try:
            rec_err = f"{float(rec['logit_max_abs_err']):.1e}"
        except (KeyError, ValueError):
            rec_err = ""
        rows.append([tag, row_idx, "ACCEPTED" if ok else "REJECTED" + (f" ({err})" if err else ""), inp,
                     "" if logit is None else f"{logit:+.4f}", "" if logit is None else (">50K" if logit > 0 else "<=50K"),
                     rec.get("valid", "not in results.csv"), rec_err,
                     hashlib.sha256(p.read_bytes()).hexdigest()[:16]])

    # control: a damaged copy of the first proof must be rejected
    first = json.loads(proofs[0].read_text())
    damaged = dict(first)
    b = list(first["proof"])
    b[len(b) // 2] ^= 0x01
    damaged["proof"] = b
    with tempfile.TemporaryDirectory() as tmp:
        dp = Path(tmp) / "damaged_proof.json"
        dp.write_text(json.dumps(damaged))
        ctrl_ok, ctrl_err = verify(ezkl, dp, P)

    t = Table("reverify", f"Independent re-verification of {len(proofs)} saved proofs ({run_dir.name})",
              ["Proof", "Test row", "Re-verified now", "Input in proof = saved test row", "Public output (logit)", "Predicted class",
               "results.csv valid", "results.csv logit error", "Proof SHA-256 (first 16)"], rows,
              source=f"{run_dir.relative_to(ROOT) if run_dir.is_relative_to(ROOT) else run_dir} · settings, vk and SRS as used by the run",
              wrap={3: 22},
              notes=[f"{accepted} of {len(proofs)} proofs accepted by ezkl.verify just now; "
                     f"{inputs_ok} carry exactly their saved test row as public input.",
                     f"Control: a copy of '{proofs[0].stem}' with one byte changed was {'ACCEPTED (PROBLEM: stop and report)' if ctrl_ok else 'REJECTED, as it must be'}"
                     + (f" ({ctrl_err})" if ctrl_err else "") + ".",
                     f"Output decoded from the authenticated instances with output scale {out_scale}."])
    print(render_text(t))
    out = ROOT / "results" / "tables"
    out.mkdir(parents=True, exist_ok=True)
    with (out / f"reverify_{run_dir.name}.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(t.headers)
        w.writerows(t.rows)
    print(f"\nWritten: results/tables/reverify_{run_dir.name}.csv")
    if ctrl_ok:
        print("SERIOUS: a damaged proof was accepted. Stop, keep the files, and report it.")
        return 3
    return 0 if accepted == len(proofs) else 1  # an input mismatch is shown in the table and the note


if __name__ == "__main__":
    sys.exit(main())
