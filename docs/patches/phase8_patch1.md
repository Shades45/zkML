# phase8_patch1 (2026-11-04)

Why: on 2026-11-03 a k=8 CNN run on battery (about 1.5x slower) passed every validity rule and, with
--sizes 8 16 --force, overwrote cnn_k8.json and cnn_summary.md (the summary then listed only k=8 and k=16).

Changes
- experiments/guard.py: samples AC power (same source as record_environment: /sys/class/power_supply, type Mains)
  at start, during and at the end of every step; a step during which battery is seen is INVALID
  ("ran on battery power ..."). New result fields: power_start, battery_seen, ac_required. A machine with no mains
  supply entry gives "unknown" and is not marked invalid. --allow-battery switches the rule off; the self-test
  (memory limit check) does not use it.
- experiments/phase2_ezkl.py: base_row appends "power=AC|battery|unknown" to notes. No new column, so the
  existing results.csv header stays valid. Used by phases 2, 3, 5 and 6.
- experiments/phase6_cnn_scaling.py: cnn_summary.md is always built from every cnn_k<k>.json and lists the source
  run per size; --force moves the old file to results/phase6/replaced/ instead of overwriting it;
  --summary-only rebuilds the summary and runs nothing (no run folder is created).
- run_project.py: flushes its own output before starting a child process (order stays correct with tee);
  new step cnn-summary; cnn-scaling lists "AC power" as a requirement.
- tests/test_guard.py: import fixed ("import guard"; the local version failed with ImportError).
- tests/test_power_and_summary.py: new, 17 tests (simulated power supplies; no EZKL, PyTorch or battery needed).
- docs/RUNNING.md: timing runs need the charger; power note; cnn-summary.

Not affected: security tests and the demo (they do not use the validity flag); results already on disk.
