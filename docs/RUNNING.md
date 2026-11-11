# Running the project

Thesis: **Cryptographic Verifiability in Privacy-Preserving Machine Learning: A Zero-Knowledge Proof Approach.**
This repository is the experiment harness. It proves machine-learning inferences in zero knowledge with EZKL, measures cost, quantization
fidelity and per-group fairness effects, and tests that verification rejects tampering. All cryptography comes from existing tools (see
"Third-party software"); nothing here implements a proof system.

## Entry point

There is no single script that does everything, because the steps need two Python environments and some take hours.
`run_project.py` (standard library only) is the entry point and runs every step with the right environment:

```bash
python run_project.py status        # what is installed and which results exist
python run_project.py list          # all steps, environment, rough duration, requirements
python run_project.py demo          # status + headline results + a live proof/tamper demo (about 1 minute)
python run_project.py run <step>    # run one step; extra arguments are passed on (e.g. run cnn-scaling --sizes 1)
python run_project.py tests         # all unit tests, each group in its own environment
```

## Folder map

| Folder | Content |
|---|---|
| `models/` | data preparation, training, ONNX export (Adult and MNIST); shared helpers (`thesis_common.py`) |
| `frameworks/` | the common interface and the EZKL wrapper; each step runs in its own memory-guarded subprocess |
| `experiments/` | one runner per phase, the memory guard (`guard.py`), the environment recorder, the live demo |
| `security_tests/` | tampering and substitution tests (pytest) |
| `analysis/` | bootstrap metrics, plots, flip analysis |
| `configs/` | one YAML per experiment; nothing is configured by editing code |
| `results/` | raw results (CSV, JSON, figures); never edited by hand |
| `docs/` | this guide, threat model, security matrix, lab notebook |
| `artifacts/`, `data/` | keys, SRS files, proofs, datasets (git-ignored; hashes are logged instead) |

## One-time setup (Ubuntu, NVIDIA laptop GPU)

```bash
uv venv --python 3.12 .venv-ml && source .venv-ml/bin/activate
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu132   # the command PyTorch's selector gave for this laptop
uv pip install scikit-learn onnx onnxscript onnxruntime numpy pandas fairlearn matplotlib pytest psutil pyyaml
deactivate
uv venv --python 3.12 .venv-ezkl && source .venv-ezkl/bin/activate
uv pip install --require-hashes -r frameworks/ezkl/requirements.txt          # ezkl 23.0.5, hash-pinned
uv pip install numpy pyyaml psutil onnx onnxruntime pytest
```
The memory guard uses `systemd-run --user`; start jobs from a normal desktop terminal. Check it with `python run_project.py run guard-selftest`.

## Reproducing everything from scratch (in this order)

`adult-prepare`, `adult-train`, `adult-export`, `baseline`, `visibility`, `security`, `sweep`, `analysis`, `flips`, `mnist-train`, `cnn-scaling`, `leakage`,
then `tests`. Run timing-sensitive steps (`baseline`, `visibility`, `sweep`, `cnn-scaling`) from a plain terminal with other programs closed
and the charger connected: swap growth or battery power during a run makes the measurement invalid by design (the guard records both;
a k=8 CNN run on battery was about 1.5x slower). Every new `results.csv` row ends its `notes` with `power=AC|battery|unknown`.
`cnn_summary.md` always covers every recorded CNN size; `python run_project.py run cnn-summary` rebuilds it without running anything,
and `--force` keeps the replaced result in `results/phase6/replaced/`.

## Suggested 15-20 minute walk-through for a supervisor

1. (2 min) Research question and threat model: who proves, who verifies, what is hidden, what a proof does and does not show.
2. (2 min) `python run_project.py status`: which phases have results on this machine.
3. (3 min) `python run_project.py demo`: a proof is accepted, the verifier's view is shown, four cheating attempts are rejected.
4. (8 min) Findings below, with the figures in `results/phase5/figures/`.
5. (3 min) Limits and decisions needed: licenses for a second framework, scope.
Run the demo once before the meeting so the SRS is cached and nothing downloads live.

## One command for everything

```bash
python run_project.py all --dry-run     # show the plan and the checks; runs nothing
python run_project.py all               # check run, ~20 min: unit tests, guard self-test, security, leakage, CNN summary, demo
python run_project.py all --full        # reproduce everything from scratch in order, ~3 h (AC power, ~26 GiB free RAM)
python run_project.py all --from sweep --full   # resume a full run from one step after fixing a failure
```

Before running, `all` checks the environments, AC power, free memory, swap and disk. `--full` refuses to start on battery
(timings would be invalid; `--allow-battery` overrides). It stops at the first failed step (`--keep-going` continues), and writes
everything to `results/run_all/run_all-<time>.log` plus a summary table in `run_all-<time>.md`.
`--full` re-runs with `--force` (sweep and CNN): old CNN files go to `results/phase6/replaced/`, old sweep files are overwritten,
so commit first. The k = 16 step uses `configs/phase6_cnn_27g.yaml`, created from `configs/phase6_cnn.yaml` if it is missing.

## Key findings (all on one laptop; EZKL 23.0.5)

Timings below are from the AC-power re-run of 2026-11-06 (every row valid and marked `power=AC`); fidelity, flips and fairness were identical to the earlier runs.

- **Models:** logistic regression 85.26% and MLP 85.79% test accuracy on UCI Adult (sex and race excluded from the inputs).
- **Baseline:** 21/21 proofs valid; prove median 0.84 s, verify about 18 ms, proof about 23.7 KB; quantization changed no decision on 16,281 test rows (max logit error 5.25e-4).
- **Units:** peak memory (RSS) is reported in MiB/GiB (2^20 / 2^30 bytes); proving-key and proof sizes in MB/KB (10^6 / 10^3 bytes).
- **Visibility modes:** public, private and fixed settings cost nothing extra; hashing adds about 35 circuit rows per hashed value (about 1.6x proving time: 0.87 to 1.39 s; 138 to 329 MB proving key; about 2.3x memory). Private weights give the verifier no model binding; hashed weights do.
- **Security tests:** 11/11 tampering cases rejected by the verifier; 4/4 substitution cases rejected by verifier plus claim check. With hashed weights an honest proof of a different model verifies; only the public weight hash tells them apart, so a claim check on it is required. Some proof fields (`hex_proof`, `pretty_public_inputs`, `timestamp`) are not authenticated; claim checks must decode `instances`.
- **Scale sweep (7 to 17):** no decision changes at scale 13 or higher. At low scales at most 0.21% of rows flip; the small demographic-parity shifts (-0.12 pp for sex) equal 13 of 10,860 male rows flipping. Cost is flat across scales (prove 0.84-0.87 s logistic regression, 0.88-0.91 s MLP, on AC; the earlier runs had 30-40% slower settings from battery or background load).
- **CNN scaling (MNIST, scale 7):** k = 1, 2, 4, 8, 16 proven (47.7k to 954k circuit rows; prove 3.6 to 57.8 s; verify 46 to 597 ms; proof 134.7 KB at every size;
  peak memory about 2.7x the proving key: 11.6 GiB at k=8, 23.2 GiB at k=16). k=16 needs a 27 GiB cap (`configs/phase6_cnn_27g.yaml`); it was killed
  under the original 20 GiB cap. k=32 was not attempted: the same pattern predicts about 50 GB, more than this laptop's 30 GiB of RAM (estimate).
- **Leakage (Phase 8):** proofs are randomized and no private input or weight was found in the proof, `vk.key` or `settings.json` (positive control 10/10).
  A hashed input was recovered from its public hash every time, using only `settings.json` and `ezkl.poseidon_hash` (4.8 ms per guess): hashing binds,
  it does not hide guessable data. The public logit was unique for 68.3% of test rows.

## Limits and open points

- One zkML framework. A second one is blocked on license review (JSTprove grants no use rights without written permission; DeepProve's license restricts modification and sharing and carries indemnity and revocation terms).
- EZKL's own license for v23.0.5 still has to be confirmed from its repository. The SRS is downloaded from the EZKL host; its trusted-setup provenance is unverified. Upstream reports an audit of v21.0.0 only; we use v23.0.5.
- Zero-knowledge itself is not something tests can show: it is a property of the proof system (cite it). Phase 8 (`leakage`) only searches
  for leaks: proof randomness, private values in the verifier's files (with a positive control), guessing a hashed input, and what the public
  output reveals. Passing those tests means no leak was found, not that none exists.
- Not tested: side channels (time or file size depending on private values), the `private_weights` mode against substitution, how a polycommit
  value is checked, verification on a separate machine.
- One dataset family (UCI Adult, MNIST), small models. Small race groups (n=135 and 159) give very wide intervals.

## Third-party software and data (cite with versions; exact versions are in `results/environment.json`)

EZKL 23.0.5, PyTorch, ONNX and onnxruntime, scikit-learn, NumPy, pandas, fairlearn (cross-checks only), PyYAML, psutil, pytest, torchvision (MNIST download),
uv, systemd. Data: UCI Adult (Becker and Kohavi, 1996, CC BY 4.0, doi:10.24432/C5XW20) and MNIST.
The harness code, tests and documentation were written with AI assistance; check your university's disclosure rules.
