# zkML: Cryptographic Verifiability in Privacy-Preserving Machine Learning

Experiment harness for the Master's thesis **"Cryptographic Verifiability in Privacy-Preserving Machine Learning: A Zero-Knowledge Proof Approach"**.

The harness proves machine-learning inferences with [EZKL](https://github.com/zkonduit/ezkl) 23.0.5 (Halo2-based zk-SNARKs) and measures:

- proving cost (setup, prove and verify time, peak memory, key and proof sizes, circuit rows);
- quantization fidelity (logit error, decision flips) and its effect on group fairness;
- what verification does and does not protect (tampering, model substitution, unauthenticated proof fields);
- what the "private" and "hashed" visibility modes leak.

All cryptography comes from EZKL. Nothing in this repository implements a proof system.

> **What a valid proof shows:** the *quantized circuit* was computed correctly on the committed or public values.
> It does **not** show that the model is accurate or fair, or that the input is true.

---

## 1. Requirements

- Linux with `systemd --user` (the memory guard uses `systemd-run --user --scope`). Tested on Ubuntu 26.04.1 LTS.
- About 30 GiB of RAM for the largest CNN (`k = 16`); everything else needs less than 2 GiB.
- [uv](https://github.com/astral-sh/uv) and Python 3.12.
- Network access for the first run (datasets and the EZKL SRS files are downloaded, then cached).
- Mains (AC) power for timing runs: runs on battery are marked invalid.
- Windows and macOS are not supported: the memory guard and the system sampling depend on Linux and systemd. Other Linux distributions with a `systemd --user` session should work but were not tested. Running under WSL was not tested.

The thesis results were produced on one laptop (Intel Core i7-14650HX, 32 GB RAM, CPU only). Exact versions are in `results/environment.json` and in the lock files under `env/`.

## 2. Setup (two Python environments)

```bash
git clone https://github.com/Shades45/zkML.git
cd zkML

# ML environment: data, training, ONNX export, analysis, plots
uv venv --python 3.12 .venv-ml && source .venv-ml/bin/activate
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu132
uv pip install scikit-learn onnx onnxscript onnxruntime numpy pandas fairlearn matplotlib pytest psutil pyyaml
deactivate

# EZKL environment: setup, proving, verification (EZKL is hash-pinned)
uv venv --python 3.12 .venv-ezkl && source .venv-ezkl/bin/activate
uv pip install --require-hashes -r frameworks/ezkl/requirements.txt
uv pip install numpy pyyaml psutil onnx onnxruntime pytest
deactivate
```

The exact package versions used for the thesis are recorded in `env/ml.lock.txt` and `env/ezkl.lock.txt`.

Check that the memory guard works (run from a normal desktop terminal):

```bash
python run_project.py run guard-selftest
```

## 3. Quick check (about 20 minutes)

```bash
python run_project.py status        # what is installed and which results exist
python run_project.py demo          # one live proof, the verifier's view, four cheating attempts rejected
python run_project.py all           # unit tests, guard self-test, security tests, leakage tests, CNN summary, demo
```

`python run_project.py list` shows every step with its environment, duration and requirements.

## 4. Reproducing all results

One command runs everything from scratch, in order (about 3 hours, AC power, about 26 GiB free RAM):

```bash
python run_project.py all --dry-run   # show the plan and the checks; runs nothing
python run_project.py all --full      # reproduce everything
python run_project.py all --from sweep --full   # resume from one step after a failure
```

`all --full` checks the environments, AC power, free memory, swap and disk before it starts, refuses to start on battery, stops at the first failed step, and writes a log to `results/run_all/`. It re-runs with `--force`, so commit your results first.

To run the steps one by one, use `python run_project.py run <step>` in this order:

| Step | What it does | Thesis section |
|---|---|---|
| `adult-prepare` | download UCI Adult, verify hashes, preprocess, split | 4.1 |
| `adult-train` | train logistic regression and MLP (FP32) | 4.2 |
| `adult-export` | export to ONNX and check against onnxruntime | 4.2.3 |
| `baseline` | EZKL baseline: setup, 21 proofs, fidelity on all 16,281 test rows | 5.1 |
| `reverify` | re-verify every saved baseline proof independently | 5.1, App. A |
| `visibility` | eight visibility modes | 4.3, 5.2 |
| `security` | tampering and substitution tests | 3.4.1, 5.3, App. B |
| `sweep` | quantization scale sweep 7 to 17, both models | 5.5 |
| `analysis` | per-group metrics, paired bootstrap, plots | 5.5 |
| `flips` | which rows change decision under quantization | 5.5 |
| `mnist-train` | download MNIST, train CNNs k = 1 to 16, export ONNX | 4.2.2 |
| `cnn-scaling` | prove CNNs k = 1 to 8 (20 GiB memory limit) | 5.6 |
| `cnn-k16` | prove CNN k = 16 with a 27 GiB memory limit | 5.6 |
| `cnn-summary` | rebuild `results/phase6/cnn_summary.md` (runs nothing) | 5.6 |
| `leakage` | proof randomness, private values in verifier files, hash guessing, output linkage | 3.4.2, 5.4 |

Then run all unit tests:

```bash
python run_project.py tests
```

## 5. Results cited in the thesis

The thesis cites one run per experiment. The run identifiers are listed in `configs/thesis_runs.json`:

| Experiment | Run identifier |
|---|---|
| Baseline | `phase2_ezkl-20261106T115910Z` |
| Visibility modes | `phase3_visibility-20261106T120321Z` |
| Security tests | `phase4_security-20261030T034429Z` |
| Scale sweep | `phase5_scale_sweep-20261106T120748Z` |
| CNN k = 1, 2, 4, 8 | `phase6_cnn_scaling-20261106T131353Z` |
| CNN k = 16 | `phase6_cnn_scaling-20261106T132343Z` |
| Leakage tests | `phase8_leakage-20261105T024418Z` |

All timings come from the AC-power runs of 2026-11-06. The security and leakage tests measure no time.

Where the results are:

- `results/results.csv`: one row per proof (filter by `run_id`), with times, sizes, validity and power state;
- `results/security_tests.csv`: every security case from every security run;
- `results/phase5/`: per-group metrics (`metrics_long.csv`), flip analysis, summaries and figures;
- `results/phase6/cnn_summary.md`: CNN scaling table;
- `results/phase8/leakage_report.md`: leakage tests;
- `results/runs/<run_id>/environment.json`: hardware, software, power state and Git commit of each run;
- `results/tables/`: all results as readable tables.

Results are written by the code and never edited by hand.

## 6. How measurements are made valid

Every EZKL step (setup, prove, verify, fidelity) runs in its own process under `systemd-run --user --scope` with a hard memory limit and swap disabled. The guard samples memory, swap, CPU temperature and power every 0.5 s. A step is **invalid** if it

1. ends with an error code;
2. is killed (memory limit);
3. exceeds a configured time limit (1,800 s per step for the CNNs);
4. makes system swap grow by more than 64 MB;
5. reaches a CPU package temperature of 95 °C or more;
6. runs on battery power in any sample.

Every result row records `power=AC`, `power=battery` or `power=unknown`.

## 7. What is not in this repository

Keys, SRS files, proofs, witnesses and datasets are git-ignored (`artifacts/`, `data/`): they are large, and keys and witnesses can contain private values. Their SHA-256 hashes are recorded instead:

- `configs/adult_sha256.json`: dataset files;
- `configs/srs_sha256.json`: SRS files. The SRS is downloaded from the EZKL host, whose trusted-setup provenance is unverified. The hash is recorded on first download and checked before every later use;
- `results/phase1_hashes.json`: model and other files.

The baseline proofs therefore exist only on the machine that ran the baseline. `run reverify` checks them there; on a fresh clone, run `baseline` first.

## 8. Folder map

| Folder | Content |
|---|---|
| `models/` | data preparation, training, ONNX export (Adult and MNIST) |
| `frameworks/` | the framework-independent interface and the EZKL wrapper |
| `experiments/` | one runner per experiment, the memory guard (`guard.py`), the environment recorder, the demo |
| `security_tests/` | tampering and substitution tests (pytest) |
| `analysis/` | bootstrap metrics, plots, flip analysis, result tables, proof re-verification |
| `configs/` | one YAML file per experiment; nothing is configured by editing code |
| `results/` | raw results (CSV, JSON, figures) |
| `docs/` | run guide, threat model, security matrix, lab notebook |
| `env/` | exact package versions of both environments |

## 9. Limits

- One framework (EZKL 23.0.5, not the audited v21.0.0), one laptop, small models, two datasets.
- Zero-knowledge is a property of the proof system; the leakage tests only search for leaks.
- Not tested: side channels, private weights against substitution, how a polycommit value is checked, verification on a separate machine or on-chain.

See `docs/threat_model.md` and `docs/RUNNING.md` for details.

## 10. Data, software and AI assistance

- UCI Adult: Becker and Kohavi (1996), CC BY 4.0, doi:10.24432/C5XW20.
- MNIST: LeCun et al.
- EZKL 23.0.5, PyTorch, ONNX and onnxruntime, scikit-learn, NumPy, pandas, fairlearn (cross-checks only), PyYAML, psutil, pytest, uv, systemd.
- The harness code, tests and documentation were written with AI assistance. The experiments were run, checked and interpreted by the author.

## 11. Citing this repository

The thesis refers to the tagged version `thesis-final`. To get exactly that version:

```bash
git checkout thesis-final
```
