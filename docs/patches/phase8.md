# Phase 8 bundle (2026-11-05): leakage tests

Question: does anything the verifier receives (proof file, vk.key, settings.json) leak private values?
Tests can FIND leaks; they cannot PROVE zero-knowledge, which is a property of the proof system (cite it).

New
- experiments/phase8_leakage.py, configs/phase8_leakage.yaml, tests/test_phase8.py (21 tests, no EZKL needed)
  - T1 proof randomness: same input proved 3 times in private_input and hashed_input; proof bytes must all differ
    (identical proofs = SERIOUS: the proving key is public, so a verifier could prove a guess and compare)
  - T2 plaintext search: private inputs (private_input) and weights (private_weights; baseline vk) searched in the
    verifier's files as hex (both byte orders), raw 32 bytes (both orders) and the rescaled decimal string; each value
    has a control (next representable value). Checks before any conclusion: input encoding equals the witness;
    weight quantization reproduces EZKL's own weight hash; POSITIVE CONTROL: the same inputs are found in the
    baseline proof, where they are public
  - T3 hash guessing (hashed_input): the attacker uses only settings.json (scale) and ezkl.poseidon_hash;
    (a) dictionary = all test rows; (b) one unknown feature (age 17-90, hours-per-week 1-99, education-num 1-16)
  - T4 output linkage: anonymity-set sizes of the public logit over all test rows (and of the class, for reference)
  - Exit codes: 0 ok, 1 inconclusive or a test failed, 3 SERIOUS finding (artifacts kept)
- run_project.py: step `leakage`; status line; demo headlines show the Phase 8 verdict and the WHOLE CNN table
  (it used to print only the first 6 lines, which now cut off k=8 and k=16); tests/test_run_project.py and
  tests/test_phase8.py are now part of `python run_project.py tests`
- docs/RUNNING.md: reproduction order includes `leakage`; limits section says what Phase 8 can and cannot show

Observed in the sandbox (stand-in random data and model, insecure local SRS; NOT results):
the API names and witness fields used here exist in ezkl 23.0.5 (poseidon_hash, felt_to_int, felt_to_float,
processed_inputs.poseidon_hash, processed_params.poseidon_hash); weights are hashed in ONNX initializer order
at param_scale; instances of hashed_input are [input hash, output].
