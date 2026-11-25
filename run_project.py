#!/usr/bin/env python3
"""Project launcher: one entry point for the whole thesis harness (standard library only).

    python run_project.py status            what is installed and which results exist
    python run_project.py list              all steps, their environment, rough duration, and what they need
    python run_project.py demo              status + headline results + a live proof/tamper demo (about 1 minute)
    python run_project.py run <step> [args] run one step with the right Python environment (extra args are passed on)
    python run_project.py tests             all unit tests, each group in its own environment
    python run_project.py all               one command: tests + guard self-test + security + leakage + CNN summary + demo (~20-25 min)
    python run_project.py all --full        reproduce EVERYTHING from scratch, in order (~3-4 h, AC power, close other programs)
        options: --dry-run (show the plan only)  --from <step> (resume)  --keep-going (do not stop at a failure)
                 --allow-battery (run --full anyway; timings will be marked invalid)
        output:  results/run_all/run_all-<time>.log (everything printed) and run_all-<time>.md (summary table)

You can start it with any Python 3 (it only launches the project environments):
    .venv-ml     PyTorch, data preparation, training, analysis, plots
    .venv-ezkl   EZKL, proofs, security tests
Override the interpreters with the environment variables ZKML_PY_ML and ZKML_PY_EZKL if yours live elsewhere.
"""
from __future__ import annotations

import os
import subprocess
import sys
from datetime import datetime, timezone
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
    "cnn-k16": ("ezkl", ["experiments/phase6_cnn_scaling.py", "--config", "configs/phase6_cnn_27g.yaml", "--sizes", "16"], "Phase 6: CNN k=16 with a 27 GiB memory cap (needs ~23.2 GiB)", "10-20 min", "about 26 GiB free RAM, AC power, close other programs"),
    "reverify": ("ezkl", ["analysis/reverify_proofs.py"], "Phase 2: re-verify every saved proof independently and show each proof's test row and output", "1 min", "Phase 2 proof files on this machine"),
    "guard-selftest": ("ezkl", ["experiments/guard.py", "--selftest"], "Check that the memory guard really enforces its limit", "20 s", "desktop session (systemd --user)"),
}

# ---------------------------------------------------------------- `all`: one command for everything
# Each entry: (label, kind, step name or None, extra args, rough minutes for the plan display)
CHECK_PLAN = [
    ("unit tests", "tests", None, [], 1),
    ("guard-selftest", "step", "guard-selftest", [], 1),
    ("reverify", "step", "reverify", [], 1),
    ("security", "step", "security", [], 3),
    ("leakage", "step", "leakage", [], 8),
    ("cnn-summary", "step", "cnn-summary", [], 1),
    ("demo", "demo", None, [], 2),
]
FULL_PLAN = [
    ("unit tests", "tests", None, [], 1),
    ("guard-selftest", "step", "guard-selftest", [], 1),
    ("adult-prepare", "step", "adult-prepare", [], 1),
    ("adult-train", "step", "adult-train", [], 1),
    ("adult-export", "step", "adult-export", [], 1),
    ("baseline", "step", "baseline", [], 5),
    ("reverify", "step", "reverify", ["--latest"], 1),
    ("visibility", "step", "visibility", [], 15),
    ("security", "step", "security", [], 3),
    ("sweep", "step", "sweep", ["--force"], 60),
    ("analysis", "step", "analysis", [], 1),
    ("flips", "step", "flips", [], 1),
    ("mnist-train", "step", "mnist-train", [], 20),
    ("cnn-scaling", "step", "cnn-scaling", ["--sizes", "1", "2", "4", "8", "--force"], 45),
    ("cnn-k16", "step", "cnn-k16", ["--force"], 15),
    ("cnn-summary", "step", "cnn-summary", [], 1),
    ("leakage", "step", "leakage", [], 8),
    ("demo", "demo", None, [], 2),
]
CONFIG_20G, CONFIG_27G = "configs/phase6_cnn.yaml", "configs/phase6_cnn_27g.yaml"
POWER_SUPPLY_DIR = Path("/sys/class/power_supply")

TEST_GROUPS = {
    "ml": ["tests/test_adult_data.py", "tests/test_metrics.py", "tests/test_guard.py", "tests/test_flips.py", "tests/test_run_project.py", "tests/test_run_all.py"],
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


class Tee:
    """Write to the terminal and the log file at the same time."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, s: str) -> int:
        for st in self.streams:
            st.write(s)
        return len(s)

    def flush(self) -> None:
        for st in self.streams:
            st.flush()


def ac_online() -> bool | None:
    """True on AC, False on battery, None if no mains supply is reported (same rule as experiments/guard.py)."""
    found = None
    for p in sorted(POWER_SUPPLY_DIR.glob("*")):
        try:
            if (p / "type").read_text().strip() != "Mains":
                continue
            online = (p / "online").read_text().strip() == "1"
        except OSError:
            continue
        found = online or bool(found)
    return found


def meminfo_gib() -> dict[str, float]:
    out = {}
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            key, val = line.split(":", 1)
            if key in ("MemTotal", "MemAvailable", "SwapTotal", "SwapFree"):
                out[key] = int(val.split()[0]) / 2**20   # kB -> GiB
    except OSError:
        pass
    return out


def preflight(full: bool, allow_battery: bool) -> tuple[list[str], list[str]]:
    """Checks before a long run. Returns (problems that stop the run, warnings)."""
    import shutil

    stop, warn = [], []
    for env, path in PY.items():
        if not path.exists():
            stop.append(f"the {env} environment is missing: {path}")
    power = ac_online()
    if power is False:
        msg = "the laptop is on battery: timing steps will be marked invalid by the guard"
        (warn if (allow_battery or not full) else stop).append(msg + ("" if (allow_battery or not full) else " (plug in, or pass --allow-battery)"))
    elif power is None:
        warn.append("could not read the power state (no mains supply reported)")
    mem = meminfo_gib()
    if mem:
        swap_used = mem.get("SwapTotal", 0) - mem.get("SwapFree", 0)
        if swap_used > 0.0625:
            warn.append(f"{swap_used:.1f} GiB of swap is already in use: close programs, or a step may be marked invalid")
        need = 26 if full else 4
        if mem.get("MemAvailable", need) < need:
            warn.append(f"only {mem['MemAvailable']:.1f} GiB RAM available; {'k=16 needs about 26 GiB' if full else 'about 4 GiB is enough'}: close other programs")
    free = shutil.disk_usage(ROOT).free / 2**30
    if free < (40 if full else 5):
        warn.append(f"only {free:.0f} GiB free disk (proving keys need up to ~10 GiB at once)")
    return stop, warn


def ensure_27g_config(out) -> bool:
    """configs/phase6_cnn_27g.yaml = configs/phase6_cnn.yaml with mem_gb 27. Create it if it is missing."""
    target = ROOT / CONFIG_27G
    if target.exists():
        return True
    src = ROOT / CONFIG_20G
    if not src.exists():
        out.write(f"   cannot create {CONFIG_27G}: {CONFIG_20G} is missing\n")
        return False
    text = src.read_text()
    if text.count("  mem_gb: 20\n") != 1:
        out.write(f"   cannot create {CONFIG_27G}: expected exactly one line '  mem_gb: 20' in {CONFIG_20G}\n")
        return False
    target.write_text(text.replace("  mem_gb: 20\n", "  mem_gb: 27\n"))
    out.write(f"   created {CONFIG_27G} from {CONFIG_20G} (mem_gb 20 -> 27)\n")
    return True


def run_logged(cmd: list[str], out) -> int:
    """Run a child process and copy every line it prints to `out` (terminal + log)."""
    out.flush()
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace", env=env)
    assert proc.stdout is not None
    for line in proc.stdout:
        out.write(line)
        out.flush()
    return proc.wait()


def plan_commands(entry) -> list[list[str]]:
    label, kind, step, extra, _mins = entry
    if kind == "tests":
        return [build_command(env, ["-m", "pytest", *[f for f in files if (ROOT / f).exists()], "-q"]) for env, files in TEST_GROUPS.items()]
    if kind == "demo":
        return [build_command("ezkl", ["experiments/demo.py"])]
    env, cmd, *_ = STEPS[step]
    return [build_command(env, cmd, extra)]


def run_entry(entry, out) -> int:
    label, kind, step, extra, _mins = entry
    if kind == "step" and step == "cnn-k16" and not ensure_27g_config(out):
        return 1
    code = 0
    for cmd in plan_commands(entry):
        out.write(f"   $ {' '.join(cmd)}\n")
        code |= run_logged(cmd, out)
        if code:
            break
    return code


def run_all(args: list[str]) -> int:
    import time

    opts = {"--full": False, "--dry-run": False, "--keep-going": False, "--allow-battery": False}
    start_from = None
    it = iter(args)
    for a in it:
        if a in opts:
            opts[a] = True
        elif a == "--from":
            start_from = next(it, None)
        else:
            print(f"unknown option {a!r} for `all`. Options: {', '.join(opts)}, --from <step>")
            return 2
    plan = FULL_PLAN if opts["--full"] else CHECK_PLAN
    labels = [p[0] for p in plan]
    if start_from is not None:
        if start_from not in labels:
            print(f"--from {start_from!r} is not in this plan. Steps: {', '.join(labels)}")
            return 2
        plan = plan[labels.index(start_from):]

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    mode = "full reproduction" if opts["--full"] else "check"
    header = [f"== run_project.py all ({mode}), {len(plan)} steps, about {sum(p[4] for p in plan)} min",
              *[f"   {i + 1:>2}. {p[0]:<15} ~{p[4]} min" for i, p in enumerate(plan)]]
    stop, warn = preflight(opts["--full"], opts["--allow-battery"])
    checks = [f"   STOP: {s}" for s in stop] + [f"   warning: {w}" for w in warn] or ["   all checks passed"]
    if opts["--dry-run"]:
        print("\n".join(header + ["\n== Checks before the run"] + checks + ["\n== Commands (nothing is run with --dry-run)"]))
        for p in plan:
            for cmd in plan_commands(p):
                print(f"   [{p[0]}] {' '.join(cmd)}")
        return 1 if stop else 0
    if stop:
        print("\n".join(header + ["\n== Checks before the run"] + checks + ["\nNothing was run."]))
        return 1

    log_dir = ROOT / "results" / "run_all"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path, md_path = log_dir / f"run_all-{stamp}.log", log_dir / f"run_all-{stamp}.md"
    results: list[tuple[str, str, float]] = []
    with open(log_path, "w", encoding="utf-8") as logf:
        out = Tee(sys.stdout, logf)
        out.write("\n".join(header + ["\n== Checks before the run"] + checks) + "\n")
        failed = False
        try:
            for i, entry in enumerate(plan):
                if failed and not opts["--keep-going"]:
                    results.append((entry[0], "not run", 0.0))
                    continue
                out.write(f"\n{'=' * 78}\n== [{i + 1}/{len(plan)}] {entry[0]}  ({datetime.now().strftime('%H:%M:%S')})\n")
                t0 = time.monotonic()
                code = run_entry(entry, out)
                mins = (time.monotonic() - t0) / 60
                results.append((entry[0], "ok" if code == 0 else f"FAILED (exit {code})", mins))
                out.write(f"== {entry[0]}: {'ok' if code == 0 else f'FAILED (exit {code})'} in {mins:.1f} min\n")
                failed |= code != 0
        except KeyboardInterrupt:
            out.write("\n== interrupted by the user (Ctrl+C)\n")
            rest = [p[0] for p in plan[len(results):]]
            results += [(name, "interrupted" if k == 0 else "not run", 0.0) for k, name in enumerate(rest)]
        summary = [f"# run_project.py all ({mode}), {stamp}", "", "| # | step | status | minutes |", "|---|---|---|---|",
                   *[f"| {i + 1} | {s} | {st} | {m:.1f} |" for i, (s, st, m) in enumerate(results)], "",
                   f"Full output: {log_path.relative_to(ROOT)}"]
        if warn:
            summary += ["", "Warnings before the run:", *[f"- {w}" for w in warn]]
        md_path.write_text("\n".join(summary) + "\n")
        out.write("\n" + "\n".join(summary) + "\n")
        if opts["--full"] or any(r[0] == "demo" and r[1] == "ok" for r in results):
            with __import__("contextlib").redirect_stdout(out):
                show_headlines()
    bad = [r[0] for r in results if r[1] not in ("ok", "not run")]
    skipped = [r[0] for r in results if r[1] == "not run"]
    if not bad and not skipped:
        print("\nAll steps passed.")
    else:
        print(f"\nFailed: {', '.join(bad) or 'none'}" + (f" | not run: {', '.join(skipped)}" if skipped else "")
              + (f"\nAfter fixing, resume with:  python run_project.py all{' --full' if opts['--full'] else ''} --from {bad[0]}" if bad else ""))
    return 0 if not bad and not skipped else 1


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
    if cmd == "all":
        return run_all(rest)
    if cmd == "run":
        if not rest:
            return list_steps()
        return run_step(rest[0], rest[1:])
    print(f"unknown command {cmd!r}\n")
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
