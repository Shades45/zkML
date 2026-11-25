# Answers to your questions before Chapter 1

**1. Result files.** They are attached as `thesis_feed_<date>.zip`, made by `tools/gather_thesis_feed.sh`. Start with `MANIFEST.txt`, which lists every file. Also attached: `zkml_thesis_handoff_2026-11-11.txt`, a full project summary with all cited numbers. Where to find things:
- Phase 2 summary: `results/runs/phase2_ezkl-20261106T115910Z/phase2_summary.json`. Per-proof rows are in `results/results.csv` (filter by run_id).
- Phase 3, the eight visibility modes: `results/runs/phase3_visibility-20261106T120321Z/phase3_visibility_table.md` and `phase3_matrix.json`.
- Phase 4: `results/security_tests.csv` and `results/runs/phase4_security-20261030T034429Z/security_report.md`.
- Phase 5: `results/phase5/summary.md` and `flips.md` (bootstrap intervals), `metrics_long.csv`, `cost_*.json`, `figures/`.
- Phase 6: `results/phase6/cnn_k*.json` (parameters, accuracy, cost) and `cnn_summary.md`.
- Phase 8: `results/phase8/leakage_report.md` and `leakage.json`.
- All phases as readable tables: `results/tables/results_tables.html` and `*.csv`.
- Re-verification of the 21 Phase 2 proofs: `results/tables/reverify_phase2_ezkl-20261106T115910Z.csv`.
- Run ids to cite: `configs/thesis_runs.json`.

One correction to the fixed facts: the Phase 2 proof size is 23,647 to 23,795 bytes, median 23,753 bytes. Write it as **about 23.8 KB**, not 23.7 KB.

**2. Page target.** [FILL IN: follow 55 to 60 pages / keep about 36 pages / the university limit is ...]

**3. Related work.** [FILL IN: titles, authors and years, or attach the papers list]

**4. Second framework wording.** Name them, factually and without judgement: *"A second framework was planned. JSTprove was excluded because its licence grants no use rights without written permission. DeepProve was excluded because its licence restricts modification and sharing and contains indemnity and revocation terms that were not cleared for this use. The study therefore uses one framework (EZKL 23.0.5)."* Put this in 4.4 and repeat it briefly in 6.3 (Limitations). [EDIT if your supervisor prefers generic wording.]

**5. Phase 7.** There was a Phase 7: an engineering phase with no new measurements. It produced the launcher `run_project.py`, the live demo (proves one hashed-weights row; the verifier accepts it and rejects 4/4 cheating attempts) and `docs/RUNNING.md`. All unit tests passed on the laptop. Describe it in 3.2 (Harness and reproducibility) and Appendix A, not in Chapter 5. No gap needs explaining.

**6. University details.** [FILL IN: university, department, supervisor, submission year, citation style, template]

**7. Output format.** [FILL IN: LaTeX / Word-ready text]

**8. AI-assistance statement.** [FILL IN: paste the university rules, or write "none found, use a neutral statement"]. Fact to state: the harness code, tests and documentation were written with AI assistance; the experiments were run, checked and interpreted by me.

**9. Data splits and preprocessing** (from `models/mnist_cnn.py`, `configs/phase6_cnn.yaml`, `configs/phase1.yaml`):
- **MNIST:** the official 60,000 training images, split stratified with seed 20261027 into 90% training and 10% validation (`val_fraction: 0.1`); the official 10,000 test images form the test set. Preprocessing: pixels / 255 → float32 in [0, 1], shape (N, 1, 28, 28), with no mean/std normalization, which keeps the circuit simple. Circuit fidelity is checked on 100 test images (witness only).
- **Adult:** the official training file is split stratified by label with seed 20261027 into 80% training and 20% validation (`val_fraction: 0.2`); the official test file (16,281 rows) is the test set. Sex and race are dropped from the model inputs and kept only for fairness metrics. See `models/prepare_adult.py` and `models/adult_data.py` for the encoding.
