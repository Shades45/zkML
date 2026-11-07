# Security matrix (one section per framework)

Rule: describe only what the documentation or my own observation confirms. Mark anything else "UNVERIFIED".
Sources: EZKL README (github.com/zkonduit/ezkl), EZKL docs page "Visibility: What is Private?" (docs.ezkl.xyz/visibility_what_is_private),
and the runs named below. Documentation pages are not versioned; re-check them against 23.0.5 before citing.

## Template (copy for another framework)
- Proof system:
- Commitment scheme:
- Trusted setup (source and SHA-256 of any SRS):
- How the verification key is obtained:
- Bound as public input:
- Independent verifier available:
- Post-quantum plausibility (cite the framework's paper):
- What the verifier learns / what the prover learns, per visibility mode:

## ezkl 23.0.5

### Summary

| Item | What is known | Source |
|---|---|---|
| Proof system | Halo2 ("In the backend we use the collaboratively-developed Halo2 as a proof system") | EZKL README |
| Commitment scheme | KZG likely: SRS files are named `kzg*.srs`, `get_srs` downloads from kzg.ezkl.xyz, the API has `kzg_commit`, the docs name a "kzgcommit" visibility. Not stated as the proof's commitment scheme in the pages read: **UNVERIFIED** | observation, API listing |
| Zero-knowledge | Not stated in the README or the visibility page. The docs say of private input with public output that "the verifier learns only z". **UNVERIFIED** for 23.0.5; cite the Halo2 literature, not these tests | EZKL docs, Phase 8 |
| Trusted setup / SRS | downloaded by `get_srs` from kzg.ezkl.xyz (observed in a failed request), not generated locally. Ceremony provenance **UNVERIFIED** | Phase 2 |
| SRS SHA-256 (stable across all runs) | logrows 15: `90807800a1c3b248…3ebb45` (4,194,564 B); 16: `2a1a4946…b161d3`; 17: `41509f38…655db7`; 18: `d0148475…1c7034`; 19: `d1a1655b…3a204d`; 20: `54ef7591…add963` (full values in the files named) | `results/phase1_hashes.json`, `configs/srs_sha256.json` |
| Verification key | generated locally by `setup()` from the compiled circuit and the SRS (66,823 B baseline; 80 KB hashed modes) | Phases 2, 3 |
| Independent verifier | an EVM verifier exists in the API (`create_evm_verifier`, `verify_evm`); not used. Separate-machine verification not tested | API listing |
| Audit | "v21.0.0 has been audited by Trail of Bits". We use 23.0.5, which is not the audited version | EZKL README |
| Upstream caveats | unaudited beta; circuit outputs can differ slightly from Python (measured: max 5.25e-4 logits on 16,281 rows at scale 13) | INSTALL notes, Phase 2 |
| Post-quantum | UNVERIFIED for EZKL specifically. Pairing-based (KZG-style) commitments are generally not considered post-quantum; cite a paper before stating it | general literature (to cite) |
| License | the README states "Copyright (c) 2026 Zkonduit Inc." and a CLA for contributions, but names no license; check the LICENSE file at the pinned commit | EZKL README (open item) |
| Naming | the 23.0.5 API calls a visibility `polycommit`; the docs page calls it "kzgcommit". `hashed` alone is invalid in 23.0.5 (`hashed/public` or `hashed/private`) | observation |

### What verification checks (observed 2026-10-30, run phase4_security-20261030T034429Z)

- Authenticated: the proof bytes (`proof`) and the public values (`instances`), under the given verification key, settings and SRS.
- Not authenticated (editing them did not change the result): `hex_proof`, `pretty_public_inputs`, `timestamp`. A claim check must decode `instances`.
- Rejected by the cryptographic verifier, 11/11: changed output, changed input, flipped proof byte, truncated proof, swapped weight hash, junk
  weight hash, wrong key (other compatible circuit), wrong key (other model, fixed), requantized circuit with an old proof, other model's
  proof under a fixed-weights key, proof reused with another input.
- Rejected only by verifier + claim check, 4/4: honest proof of another model under hashed weights (identical vk), the same in identical
  circuit settings, a different claimed input, a different claimed output.

### Model binding

| Weights | Binding | Evidence |
|---|---|---|
| fixed | the verification key differs per model; another model's proof is rejected | Phase 4 |
| hashed/public | the verification key was **identical** for two different models; only the public weight hash identifies the model | Phase 4 |
| private | no binding value in the public inputs | Phase 3 (not tested against substitution) |
| polycommit | a commitment is carried in the proof; how a verifier checks it is UNVERIFIED | Phase 3 |

### Visibility modes: cost and what the verifier can read (run phase3_visibility-20261106T120321Z, AC power, logistic regression, scale 13)

| mode | input | weights | output | verifier can read | circuit rows | prove s (median) | verify ms (median) | proof KB | pk MB | valid |
|---|---|---|---|---|---|---|---|---|---|---|
| baseline_public | public | fixed | public | inputs (45), output (1) | 282 | 0.87 | 18.0 | 23.8 | 138 | 5/5 |
| private_input | private | fixed | public | output (1) | 282 | 0.85 | 17.4 | 17.4 | 138 | 5/5 |
| hashed_input | hashed/public | fixed | public | hash of inputs, output | 1847 | 1.39 | 24.9 | 21.8 | 329 | 5/5 |
| private_weights | public | private | public | inputs (45), output | 282 | 0.85 | 17.2 | 23.8 | 138 | 5/5 |
| hashed_weights | public | hashed/public | public | inputs (45), hash of weights, output | 1888 | 1.40 | 24.7 | 28.2 | 329 | 5/5 |
| private_input_hashed_weights | private | hashed/public | public | hash of weights, output | 1888 | 1.39 | 24.3 | 21.8 | 329 | 5/5 |
| polycommit_weights | public | polycommit | public | inputs (45), output, commitment in proof | 282 | 0.88 | 19.1 | 24.4 | 145 | 5/5 |
| hashed_output_private_input | private | hashed/public | hashed/public | hash of weights, hash of outputs | 1931 | 1.40 | 23.5 | 21.8 | 329 | 5/5 |

Hashing adds about 35 circuit rows per hashed value. Timings are from one laptop; every row of this run was on AC power (the guard checks power during each step since 2026-11-04).

### Leakage toward the verifier (observed 2026-11-05, run phase8_leakage-20261105T024418Z)

Tests can find leaks; they cannot prove zero-knowledge.

| Test | Result |
|---|---|
| T1 proof randomness | the same input proved 3 times gave 3 distinct proofs (private_input and hashed_input), all verified, identical public values |
| T2 private values in proof, vk.key, settings.json | 10 non-zero private inputs and 46 weights: not found as hex (both byte orders), raw 32 bytes (both orders) or decimal. Positive control 10/10 found where public. Input encoding equals the witness; weight encoding reproduces EZKL's weight hash |
| T3 guessing a hashed input | attacker uses only `settings.json` and `ezkl.poseidon_hash` (4.8 ms per guess): full dictionary of 16,281 test rows recovered 5/5 inputs; one unknown feature recovered 5/5 for age (74 guesses), hours-per-week (99), education-num (16). Matches the docs' warning "beware of dictionary attacks" and quantifies it |
| T4 public output | logit unique for 68.3% of test rows, 97.8% in sets of at most 5; the class alone gives 2 sets |
| Data note | the 16,281 test rows have 14,528 distinct feature vectors, so a recovered input can match several identical rows |

### Documented but not tested here

- Fixed weights are "fully visible in the proving key" (docs): the proving key must stay with the prover when weights are secret.
- Fixed weights are "not part of the verifying key, proof, settings, or srs" (docs): consistent with T2 (not found in vk or settings).
