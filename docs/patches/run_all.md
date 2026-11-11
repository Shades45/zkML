# run_all bundle (2026-11-11): one command for everything

- run_project.py: new command `all`.
  - `all` (check, ~20 min): unit tests, guard self-test, security tests, leakage tests, CNN summary, demo.
  - `all --full` (~3 h): adult-prepare, adult-train, adult-export, baseline, visibility, security, sweep --force, analysis, flips,
    mnist-train, cnn-scaling (k = 1-8) --force, cnn-k16 --force (27 GiB cap), cnn-summary, leakage, demo; unit tests and guard first.
  - Checks before running: environments, AC power (--full refuses battery unless --allow-battery), free RAM, swap, disk.
  - Stops at the first failure (--keep-going), resumes with --from <step>, --dry-run shows the plan.
  - Log and summary: results/run_all/run_all-<time>.log and .md.
  - New step `cnn-k16`; configs/phase6_cnn_27g.yaml is created from configs/phase6_cnn.yaml if missing (never overwritten).
- tests/test_run_all.py: 15 tests (fake steps; no EZKL or PyTorch needed); added to the ml test group.
- docs/RUNNING.md: section "One command for everything".
