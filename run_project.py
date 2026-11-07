#!/usr/bin/env python3
"""Project launcher: one entry point for the whole thesis harness (standard library only).

    python run_project.py status            what is installed and which results exist
    python run_project.py list              all steps, their environment, rough duration, and what they need
    python run_project.py demo              status + headline results + a live proof/tamper demo (about 1 minute)
    python run_project.py run <step> [args] run one step with the right Python environment (extra args are passed on)
    python run_project.py tests             all unit tests, each group in its own environment

You can start it with any Python 3 (it only launches the project environments):
    .venv-ml     PyTorch, data preparation, training, analysis, plots
    .venv-ezkl   EZKL, proofs, security tests
Override the interpreters with the environment variables ZKML_PY_ML and ZKML_PY_EZKL if yours live elsewhere.
"""
from __future__ import annotations

import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = {
    "ml": Path(os.environ.get("ZKML_PY_ML", ROOT / ".venv-ml" / "bin" / "python")),
    "ezkl": Path(os.environ.get("ZKML_PY_EZKL", ROOT / ".venv-ezkl" / "bin" / "python")),
}

# name: (environment, command after the interpreter, description, rough duration, needs)
STEPS: dict[str, tuple[str, list[str], str, str, str]] = {
    "adult-prepare": ("ml", ["models/prepare_adult.py"], "Phase 1: download UCI Adult, verify hashes, preprocess, split", "1 min", "network"),
    "adult-train": ("ml", ["models/train.py", "--model", "all"], "Phase 1: train logistic regression and MLP (FP32)", "1 min", ""),
    "adult-export": ("ml", ["models/export_onnx.py", "--model", "all"], "Phase 1: export to ONNX and check against onnxruntime", "1 min", ""),
    "baseline": ("ezkl", ["experiments/phase2_ezkl.py"], "Phase 2: EZKL baseline: setup, proofs, fidelity on all test rows", "5 min", "network (SRS), 20 GiB RAM guard"),
    "visibility": ("ezkl", ["experiments/phase3_visibility.py"], "Phase 3: eight visibility modes (private/hashed/committed inputs, weights, outputs)", "15 min", "network (SRS), ~2 GB disk"),
    "security": ("ezkl", ["-m", "pytest", "security_tests", "-x", "-q", "-s"], "Phase 4: tampering and substitution tests (19 cases)", "2 min", "network (SRS), ~2 GB disk"),
    "sweep": ("ezkl", ["experiments/phase5_scale_sweep.py"], "Phase 5: quantization scale sweep 7-17, both models (resumable)", "40-90 min", "network (SRS), ~2 GB disk"),
    "analysis": ("ml", ["analysis/phase5_analysis.py"], "Phase 5: per-group metrics, paired bootstrap, plots", "1 min", "sweep results"),
    "flips": ("ml", ["analysis/phase5_flips.py"], "Phase 5: which rows change decision under quantization", "seconds", "sweep results"),
    "mnist-train": ("ml", ["models/mnist_cnn.py", "--sizes", "1", "2", "4", "8", "16"], "Phase 6: download MNIST, train CNNs k=1..16, export ONNX", "10-30 min", "network"),
    "cnn-scaling": ("ezkl", ["experiments/phase6_cnn_scaling.py"], "Phase 6: how large a CNN can EZKL prove? (stops at the first failure)", "30-90 min", "network (SRS), up to ~10 GB disk, AC power, close other programs"),
    "cnn-summary": ("ezkl", ["experiments/phase6_cnn_scaling.py", "--summary-only"], "Phase 6: rebuild cnn_summary.md from all recorded sizes (runs nothing)", "seconds", "cnn-scaling results"),
    "leakage": ("ezkl", ["experiments/phase8_leakage.py"], "Phase 8: leak tests (proof randomness, private values in verifier files, hash guessing, output linkage)", "5-10 min", "network (SRS), Adult data + logreg"),
    "guard-selftest": ("ezkl", ["experiments/guard.py", "--selftest"], "Check that the memory guard really enforces its limit", "20 s", "desktop session (systemd --user)"),
}

TEST_GROUPS = {
    "ml": ["tests/test_adult_data.py", "tests/test_metrics.py", "tests/test_guard.py", "tests/test_flips.py", "tests/test_run_project.py"],
    "ezkl": ["tests/test_phase2.py", "tests/test_ezkl_worker.py", "tests/test_phase3.py", "tests/test_security_helpers.py",
             "tests/test_phase5.py", "tests/test_phase6_infra.py", "tests/test_phase6_cnn.py", "tests/test_power_and_summary.py",
             "tests/test_phase8.py"],
}

# (label, path or glob relative to ROOT) used by `status`
ARTIFACTS = [
    ("Adult data prepared", "data/adult/processed/test.npz"),
    ("Adult models + ONNX", "models/saved/mlp.onnx"),
    ("Phase 2 baseline results", "results/results.csv"),
    ("Phase 3 visibility table", "results/runs/phase3_visibility-*/phase3_visibility_table.md"),
    ("Phase 4 security log", "results/security_tests.csv"),
    ("Phase 5 sweep summary", "results/phase5/summary.md"),
    ("Phase 5 flip report", "results/phase5/flips.md"),
    ("MNIST CNN models", "models/saved/mnist_cnn_k8.onnx"),
    ("Phase 6 CNN summary", "results/phase6/cnn_summary.md"),
    ("Phase 8 leakage report", "results/phase8/leakage_report.md"),
    ("SRS cache", "artifacts/srs_cache/kzg*.srs"),
]


def interpreter(env: str) -> Path:
    return PY[env]


def build_command(env: str, args: list[str], extra: list[str] | None = None) -> list[str]:
    return [str(interpreter(env)), *args, *(extra or [])]


def find(pattern: str) -> list[Path]:
    return sorted(ROOT.glob(pattern))


def call(cmd: list[str]) -> int:
    """Run a child process. Our own output is flushed first, so it stays in order when piped (e.g. to tee)."""
    sys.stdout.flush()
    sys.stderr.flush()
    return subprocess.call(cmd, cwd=ROOT)


def status() -> int:
    print(f"Project folder: {ROOT}\n")
    ok = True
    for env, path in PY.items():
        exists = path.exists()
        ok &= exists
        print(f"  [{'ok' if exists else 'MISSING'}] environment {env}: {path}")
    print()
    for label, pattern in ARTIFACTS:
        hits = find(pattern)
        if hits:
            newest = max(hits, key=lambda p: p.stat().st_mtime)
            when = datetime.fromtimestamp(newest.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
            print(f"  [ok]      {label:<28} {newest.relative_to(ROOT)}  ({when}{', ' + str(len(hits)) + ' files' if len(hits) > 1 else ''})")
        else:
            print(f"  [not yet] {label:<28} {pattern}")
    print("\nA step that shows [not yet] has not been run on this machine. `python run_project.py list` shows how.")
    return 0 if ok else 1


def list_steps() -> int:
    print(f"{'step':<16}{'env':<6}{'time':<11}description")
    for name, (env, _cmd, desc, dur, needs) in STEPS.items():
        print(f"{name:<16}{env:<6}{dur:<11}{desc}" + (f"  [needs: {needs}]" if needs else ""))
    print("\nrun one with:  python run_project.py run <step>   (extra arguments are passed on, e.g. run cnn-scaling --sizes 1)")
    return 0


def run_step(name: str, extra: list[str]) -> int:
    if name not in STEPS:
        print(f"unknown step {name!r}. Steps: {', '.join(STEPS)}")
        return 2
    env, cmd, desc, dur, needs = STEPS[name]
    if not interpreter(env).exists():
        print(f"the {env} environment is missing: {interpreter(env)}")
        return 1
    full = build_command(env, cmd, extra)
    print(f"== {name} ({env} environment, about {dur}): {desc}\n   $ {' '.join(full)}\n", flush=True)
    return call(full)


def run_tests() -> int:
    code = 0
    for env, files in TEST_GROUPS.items():
        present = [f for f in files if (ROOT / f).exists()]
        if not present:
            continue
        if not interpreter(env).exists():
            print(f"skipping {env} tests: environment missing")
            code = 1
            continue
        print(f"== unit tests in the {env} environment ({len(present)} files)")
        code |= call(build_command(env, ["-m", "pytest", *present, "-q"]))
    return code


def show_headlines() -> None:
    print("\n== Headline results already on disk")
    for label, rel, stop in (("Scale sweep and fairness (Phase 5)", "results/phase5/summary.md", None),
                             ("CNN scaling limit (Phase 6)", "results/phase6/cnn_summary.md", "Largest size proven")):
        p = ROOT / rel
        if p.exists():
            lines = [ln for ln in p.read_text().splitlines() if ln.strip()]
            if stop:   # the whole table, up to and including the finding line
                end = next((i for i, ln in enumerate(lines) if ln.startswith(stop)), len(lines) - 1)
                lines = lines[: end + 1]
            else:
                lines = lines[:6]
            print(f"\n-- {label}: {rel}" + ("" if stop else " (first lines)"))
            print("\n".join(lines))
    reports = find("results/runs/phase4_security-*/security_report.md")
    if reports:
        head = [ln for ln in reports[-1].read_text().splitlines() if ln.startswith("- ")]
        print(f"\n-- Verification security (Phase 4): {reports[-1].relative_to(ROOT)}")
        print("\n".join(head))
    leak = ROOT / "results/phase8/leakage_report.md"
    if leak.exists():
        lines = leak.read_text().splitlines()
        start = lines.index("## Verdict") if "## Verdict" in lines else None
        verdict = []
        for ln in (lines[start + 1:] if start is not None else []):
            if ln.startswith("## "):
                break
            if ln.startswith("- "):
                verdict.append(ln)
        bullets = [ln for ln in lines if ln.startswith("- (a)") or ln.startswith("- (b)")]
        print(f"\n-- Leakage tests (Phase 8): results/phase8/leakage_report.md")
        print("\n".join(verdict + bullets))


def demo(extra: list[str]) -> int:
    status()
    show_headlines()
    print("\n== Live demo: prove one inference, verify it, then try to cheat\n")
    return run_step("demo-live", extra) if "demo-live" in STEPS else call(
        build_command("ezkl", ["experiments/demo.py"], extra))


def main(argv: list[str]) -> int:
    if not argv or argv[0] in ("-h", "--help", "help"):
        print(__doc__)
        return 0
    cmd, rest = argv[0], argv[1:]
    if cmd == "status":
        return status()
    if cmd == "list":
        return list_steps()
    if cmd == "tests":
        return run_tests()
    if cmd == "demo":
        return demo(rest)
    if cmd == "run":
        if not rest:
            return list_steps()
        return run_step(rest[0], rest[1:])
    print(f"unknown command {cmd!r}\n")
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
