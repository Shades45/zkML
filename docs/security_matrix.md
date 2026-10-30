# Security matrix (one section per framework)

Rule: describe only what the documentation or my own observation confirms. Mark anything else "UNVERIFIED".

## <framework name and pinned version>
- Proof system:
- Commitment scheme:
- Trusted setup (source and SHA-256 of any SRS):
- How the verification key is obtained:
- Bound as public input:
- Independent verifier available:
- Post-quantum plausibility (cite the framework's paper):
- What the verifier learns / what the prover learns, per visibility mode:

## ezkl 23.0.5 (baseline: input public, output public, params fixed)
- Proof system: UNVERIFIED here; to be confirmed from EZKL's documentation (the SRS files are named "kzg", so a KZG-based commitment is likely)
- Trusted setup / SRS: downloaded by get_srs from kzg.ezkl.xyz (observed in a failed request), not generated locally; file size 4,194,564 B; SHA-256 recorded in results/phase1_hashes.json; ceremony provenance UNVERIFIED
- Verification key: generated locally by setup() from the compiled circuit and the SRS (66,823 B); this run did not test an independent verifier
- Bound as public input: input and output (baseline setting). Phase 3 will confirm this by reading the public inputs of real proofs
- Post-quantum plausibility: UNVERIFIED for EZKL specifically; KZG-style pairing-based schemes are generally not considered post-quantum, so cite the framework's paper once confirmed
- Upstream describes the software as unaudited beta, and says circuit outputs can differ slightly from Python outputs (measured: max 5.25e-4 logits on 16,281 rows)

## ezkl 23.0.5: visibility modes (observed 2026-10-29, run phase3_visibility-20261029T104835Z)
"Verifier can read" is counted from the public inputs of real proofs. It does not test zero-knowledge, which rests on the proof system.
Weight binding: fixed modes rely on the verification key (expected, to be tested in Phase 4); private weights give no binding; hashed weights publish a hash; polycommit carries a commitment whose checking method is UNVERIFIED.

| mode | input | weights | output | verifier can read | circuit rows | setup s | prove s (median) | verify ms (median) | proof KB | pk MB | vk KB | peak RSS MB | max logit err | valid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline_public | public | fixed | public | inputs (45 values); outputs (1) | 282 | 2.2 | 0.89 | 18.5 | 23.7 | 138 | 67 | 278 | 3.78e-04 | 5/5 |
| private_input | private | fixed | public | outputs (1) | 282 | 2.1 | 0.88 | 18.7 | 17.4 | 138 | 67 | 285 | 3.78e-04 | 5/5 |
| hashed_input | hashed/public | fixed | public | hash of inputs; outputs (1) | 1847 | 3.3 | 1.50 | 26.9 | 21.8 | 329 | 80 | 720 | 3.78e-04 | 5/5 |
| private_weights | public | private | public | inputs (45 values); outputs (1) | 282 | 1.7 | 0.95 | 19.4 | 23.7 | 138 | 67 | 282 | 3.78e-04 | 5/5 |
| hashed_weights | public | hashed/public | public | inputs (45 values); hash of weights; outputs (1) | 1888 | 3.4 | 1.45 | 24.6 | 28.2 | 329 | 80 | 654 | 3.78e-04 | 5/5 |
| private_input_hashed_weights | private | hashed/public | public | hash of weights; outputs (1) | 1888 | 3.3 | 1.42 | 24.1 | 21.8 | 329 | 80 | 635 | 3.78e-04 | 5/5 |
| polycommit_weights | public | polycommit | public | inputs (45 values); outputs (1); weight commitment carried in the proof (how to check it: UNVERIFIED) | 282 | 1.5 | 0.88 | 18.3 | 24.5 | 145 | 67 | 293 | 3.78e-04 | 5/5 |
| hashed_output_private_input | private | hashed/public | hashed/public | hash of weights; hash of outputs | 1931 | 4.0 | 1.44 | 25.5 | 21.8 | 329 | 80 | 646 | 3.80e-04 | 5/5 |

## ezkl 23.0.5: what verification checks (observed 2026-10-30, run phase4_security-20261030T034429Z)
- Authenticated: the proof bytes and the public instances (inputs, outputs, weight hash where present), under the given verification key, settings and SRS
- Not authenticated (editing them did not change the result): hex_proof, pretty_public_inputs, timestamp. A claim check must decode `instances`
- Model binding: fixed weights, the verification key differs per model (proof of another model rejected). Hashed weights, the key was identical for two different models, so only the public weight hash identifies the model. Private weights: no binding value exists in the public inputs (not tested here)
- Tampering rejected by the cryptographic verifier: 11/11 cases (changed output, changed input, flipped byte, truncated proof, swapped or junk weight hash, two wrong keys, requantized circuit, other model's proof under a fixed-weights key, reused proof with other input)
- Not tested: zero-knowledge of hidden values, polycommit checking, SRS provenance, separate-machine verification
