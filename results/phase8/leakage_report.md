# Phase 8: leakage tests (phase8_leakage-20261125T004342Z, ezkl 23.0.5)

SRS mode: download. Model: models/saved/logreg.onnx. These tests can find leaks; they cannot prove zero-knowledge.

## Verdict

- No leak of private values found in the verifier's files (T1, T2), and the search was shown to work (positive control).

## T1 proof randomness (same input proved repeatedly)

| circuit | repeats | distinct proofs | all verified | public values identical |
|---|---|---|---|---|
| private_input | 3 | 3 | True | True |
| hashed_input | 3 | 3 | True | True |

## T2 private values in the verifier's files (proof, vk.key, settings.json)

Inputs: encoding check against the witness: True. Weights: quantization cross-check against EZKL's weight hash: True. Positive control (same input values searched where they are public, baseline_public proof): 10/10 found.

| what    | searched in                                           | values searched (zeros skipped) | found in any form | flagged |
| ------- | ----------------------------------------------------- | ------------------------------- | ----------------- | ------- |
| inputs  | private_input: proof_t2.json, settings.json, vk.key   | 10 (35)                         | 0                 | 0       |
| weights | private_weights: proof_t2.json, settings.json, vk.key | 46 (0)                          | 0                 | 0       |
| weights | baseline_public: settings.json, vk.key                | 46 (0)                          | 0                 | 0       |

## T3 guessing a hashed input (attacker uses only settings.json and ezkl.poseidon_hash)

Attacker model check (recomputed hash equals the proof's public hash): True. 4.861 ms per guess.

- (a) dictionary of 16281 'test' rows (14528 distinct hashes): input recovered for **5/5** target rows.
- (b) one unknown feature `age` (74 guesses each): recovered for **5/5** (true value in guessed range for 5)
- (b) one unknown feature `hours-per-week` (99 guesses each): recovered for **5/5** (true value in guessed range for 5)
- (b) one unknown feature `education-num` (16 guesses each): recovered for **5/5** (true value in guessed range for 5)

Meaning: a public hash of a low-entropy input is a commitment, not hiding. Whoever can list candidate inputs recovers the true one.

## T4 what the public output reveals (not a zero-knowledge question)

| public output | rows | distinct values | rows with a unique value | median set size | rows in sets of size <= 5 |
|---|---|---|---|---|---|
| logit (scale 13) | 16281 | 13237 | 68.3% | 1 | 97.8% |
| class only (reference) | 16281 | 2 | 0.0% | 13101 | 0.0% |

Meaning: someone who knows the model and holds a candidate list can link a public logit to a row this often. Publishing only the class (not tested as a circuit here) would reduce this.

## Not tested

- Zero-knowledge itself (a property of the proof system; cite it, do not claim it from these tests).
- Side channels (proving time or proof-file size depending on the private input).
- Polycommit and private-weights substitution; separate-machine verification.
