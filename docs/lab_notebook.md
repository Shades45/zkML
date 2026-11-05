# Lab notebook

## 2026-10-27: Phase 0
- Ubuntu 26.04.1 LTS, kernel 7.0.0-38, i7-14650HX, RTX 5070 Laptop (8 GB), driver 595.99.02
- Installed: rustup 1.29.2, rustc 1.99.1, cargo 1.99.1, uv 0.13.5, Python 3.12.15 (uv-managed)
- Power state at start: governor powersave (intel_pstate active), turbo enabled, platform profile balanced
- System Python is 3.14.4; not used for experiments

## 2026-10-27: Phase 0 verification
- ML env (.venv-ml, Python 3.12): torch 2.14.1+cu132, built for CUDA 13.2; GPU capability (12, 0), sm_120 in arch list; 2048x2048 matmul OK
- Memory guard self-test: PASS (limit-enforced kill rc=-9 at ~445 MB under a 0.5 GB limit, no swap growth); pytest 5 passed

## 2026-10-27: Phase 1
- Adult (UCI, CC BY 4.0): 26,048 train / 6,513 val / 16,281 test, 45 features, sex and race excluded from inputs
- logreg: 46 params, test acc 0.8526, TPR 0.601, FPR 0.070; MLP (32,16): 2,017 params, test acc 0.8579, TPR 0.606, FPR 0.064
- Sex demographic-parity difference ~0.17 (both); race groups "Other" (n=135) and "Amer-Indian-Eskimo" (n=159) too small for reliable gaps
- ONNX (opset 18, batch 1): max |logit diff| 7.6e-06 (logreg), 1.9e-06 (mlp); 0 decision mismatches on 16,281 rows

## 2026-10-28: Phase 2 (EZKL 23.0.5 baseline, logistic regression)
- Visibility: input public, output public, params fixed (EZKL defaults); calibrated scale 13/13; SRS downloaded from kzg.ezkl.xyz (4,194,564 B)
- 21/21 proofs valid. Prove median 0.915 s, verify median 18.7 ms, proof ~23.7 KB, peak RSS ~283 MB, pk 138 MB, vk 66.8 KB
- Fidelity over 16,281 test rows: max |logit err| 5.25e-4, mean 1.21e-4, decision agreement 100%
- Bug found and fixed: get_srs is async in 23.0.5 (needs a running event loop); earlier sandbox tests had used a local SRS and missed it

## 2026-10-29: Phase 3 (visibility modes, ezkl 23.0.5, logistic regression, scale 13)
- 8 modes, 5 proofs each, same 5 test rows: 40/40 valid. Max logit error 3.78e-4 (3.80e-4 hashed output) on 1,000 rows, 100% decision agreement
- Public/private/fixed/polycommit: 282 rows. Hashing adds ~35 rows per hashed value (1,565 for 45 inputs, 1,606 for 46 weights, +43 for 1 output)
- Hashed modes vs baseline: prove 0.89 s -> ~1.45 s, verify 18.5 -> ~25 ms, pk 138 -> 329 MB, peak RSS ~280 -> ~650-720 MB
- polycommit: +7 MB pk, +0.8 KB proof; how a verifier checks the commitment is UNVERIFIED

## 2026-10-30: Phase 4 (verification security tests, ezkl 23.0.5)
- 19/19 tests passed. Tampered artifacts rejected by the cryptographic verifier: 11/11; substitution and claim cases rejected by the full pipeline: 4/4; honest proofs accepted: 2/2
- Hashed weights: model B's honest proof was ACCEPTED by the cryptographic verifier under model A's key (identical vk, also in identical settings); only the public weight hash (claim check) distinguishes the models
- Fixed weights: model B's proof was rejected under model A's key (the key carries the model)
- Unauthenticated fields (observed): hex_proof, pretty_public_inputs, timestamp edits do not change verification; claim checks must read instances
- Label bug: truncate_proof classified "other" (message "Multi-opening proof was invalid" is a cryptographic rejection); fix in next bundle

## 2026-10-31: Phase 5 (scale sweep 7-17, logreg and MLP, ezkl 23.0.5, baseline visibility)
- First full run lost 5 MLP setups to a network failure while downloading the SRS; the resumable re-run completed them (no partial results)
- Scale >= 13: 0 decision flips in 16,281 rows for both models; all group metrics identical to FP32. Flips: logreg s7 13; mlp s7 34, s9 15, s11 3
- Paired bootstrap (1,000 resamples, 95%): accuracy change at most -0.03 pp; DPD (sex) change -0.12 pp at logreg s7 and mlp s9 (intervals exclude 0, tiny, no multiple-comparison correction); race intervals include 0; groups Other (n=135) and Amer-Indian-Eskimo (n=159) too small
- Cost flat across scales (pk 138 MB, proof 23.7 KB; circuit rows 259-282 logreg, 2,771 mlp); prove 0.85-1.49 s and verify 18-30 ms vary with machine state (verify varies too), not scale
- results.csv rows with run id phase5_scale_sweep-20261030T104424Z are a --rows 300 trial; exclude them

## 2026-10-31: Phase 5 (scale sweep 7-17, logreg and MLP, ezkl 23.0.5, baseline visibility)
- First full run lost 5 MLP setups to a network failure while downloading the SRS; the resumable re-run completed them (no partial results)
- Scale >= 13: 0 decision flips in 16,281 rows for both models; all group metrics identical to FP32. Flips: logreg s7 13; mlp s7 34, s9 15, s11 3
- Paired bootstrap (1,000 resamples, 95%): accuracy change at most -0.03 pp; DPD (sex) change -0.12 pp at logreg s7 and mlp s9 (intervals exclude 0, tiny, no multiple-comparison correction); race intervals include 0; groups Other (n=135) and Amer-Indian-Eskimo (n=159) too small
- Cost flat across scales (pk 138 MB, proof 23.7 KB; circuit rows 259-282 logreg, 2,771 mlp); prove 0.85-1.49 s and verify 18-30 ms vary with machine state (verify varies too), not scale
- results.csv rows with run id phase5_scale_sweep-20261030T104424Z are a --rows 300 trial; exclude them

## 2026-11-02: Phase 6 part 1 (EZKL only)
- Flip analysis: logreg s7 13 flips, all Male and positive-to-negative (9 broken, 4 fixed, net -0.031 pp); mlp s7 34, s9 15 (14 pos-to-neg), s11 3. The earlier DPD(sex) shifts of -0.12 pp equal 13/10,860 male rows flipping: counting effect
- MNIST CNN (k=1..16): test accuracy 94.53, 96.69, 98.11, 98.43, 98.77 %; ONNX ops Conv, Gemm, MaxPool, Relu, Reshape; onnx vs torch <= 1.1e-5
- EZKL scale 7: k=1,2,4 proven (rows 47.7k, 92.7k, 189k; logrows 16-18; pk 575, 1150, 2299 MB; prove 4.0, 7.7, 15.0 s; proof 134.7 KB; verify 46-176 ms). k=8 (409k rows, logrows 19, pk 4.6 GB): proofs generated but 0/3 valid, reason pending
- SRS cache added; 26 logged downloads have 5 distinct hashes (logrows 15-19)

## 2026-11-02: Phase 6 EZKL-only complete
- CNN scale 7: k=1,2,4,8 proven; k=16 (954k rows, logrows 20, pk 9.2 GB) killed at prove under the 20 GiB cap (setup peak 16.0 GB, last prove sample 19.0 GB)
- k=8 clean re-runs: prove 27.63 and 27.61 s, verify 280-290 ms, RSS ~12.0 GB, 3/3 valid twice. Earlier k=8 runs with swap growth (desktop open) were invalid and 10-25% slower
- Scaling: pk doubles per logrows step; prove ~2x per doubling of k; RSS ~2.6-2.8x pk; proof 134.7 KB constant; verify 46 -> 290 ms
- Fidelity (100 images): top-1 agreement 1.000 except k=4 (0.990); EZKL warns scale 7 is low. Larger sample and scale sweep for the CNN not done
- results.csv: k=8 has 3 invalid + 6 valid rows; CNN used 3 proofs per size

## 2026-11-04: Phase 6 results corrected; exclusions
- 2026-11-03 run phase6_cnn_scaling-20261103T020341Z (--sizes 8 16 --force) ran on BATTERY (environment.json: ac_online 0) and overwrote cnn_k8.json, cnn_k16.json and cnn_summary.md
- k=8 on battery: prove 41.67 s, verify 502 ms, setup 49.6 s, vs 27.61 s / 290 ms / 33.3-38.5 s on AC (about 1.5x slower); it passed the swap/kill/temperature rules, which do not check power
- Restored the committed AC results (k=8 from phase6_cnn_scaling-20261102T093437Z) with git checkout; rebuilt cnn_summary.md from all cnn_k*.json (no proofs re-run)
- results.csv: rows of phase6_cnn_scaling-20261103T020341Z are a battery measurement; exclude from timing results, report separately as a power-state observation
- Runs with an environment record but no results (stopped early, cause not recorded): phase2_ezkl-20261103T013744Z, -014409Z, -015339Z; phase6_cnn_scaling-20261103T015429Z
- Until the validity check covers power: run timing experiments on AC power only

## 2026-11-05: Phase 8 leakage tests (run phase8_leakage-20261105T024418Z, ezkl 23.0.5, logreg, scale 13)
- Unit tests: 27 (ml) + 93 (ezkl) passed
- T1: same input proved 3x (private_input, hashed_input): 3/3 distinct proofs each, all verified, public values identical
- T2: 10 non-zero private inputs and 46 weights not found in proof / vk.key / settings.json (hex both orders, raw 32 B both orders, decimal);
  positive control 10/10 found in baseline proof; input encoding = witness; weight quantization reproduces EZKL weight hash
- T3 (attacker: settings.json + ezkl.poseidon_hash, 4.8 ms/guess): dictionary of 16,281 test rows recovers 5/5 targets;
  one unknown feature recovered 5/5 for age (74 guesses), hours-per-week (99), education-num (16)
- Test set has 14,528 distinct feature vectors in 16,281 rows (duplicates; row 4 matched 4 identical rows)
- T4: public logit unique for 68.3% of test rows; 97.8% in sets of size <= 5; class only: 2 sets
- Conclusion: no leak found (not a proof of ZK); hashed visibility = binding, not hiding, for low-entropy inputs