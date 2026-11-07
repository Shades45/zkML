# Threat model

Scope: verifiable inference with EZKL 23.0.5 on the models of this harness (UCI Adult logistic regression and MLP, MNIST CNNs).
Every claim below points to the experiment that supports it, or is marked as an ASSUMPTION or UNVERIFIED.

## 1. Setting

A **prover** runs a machine-learning model on an input and produces an output plus a proof. A **verifier** checks the proof and
decides whether to accept the output. EZKL turns the quantized model into a circuit; the proof shows that this circuit, run on the
committed or public values, produced the public output.

| Object | Made by | Held by the prover | Held by the verifier |
|---|---|---|---|
| ONNX model (FP32 weights) | model owner | yes | no (unless published) |
| `settings.json` (scales, visibility, circuit size) | `gen_settings`, `calibrate_settings` | yes | yes (needed to verify) |
| compiled circuit (`model.compiled`) | `compile_circuit` | yes | no |
| SRS (`kzg*.srs`) | downloaded by `get_srs` | yes | yes |
| proving key (`pk.key`) | `setup` | yes | **must not**, if weights are secret (EZKL docs: fixed weights are "fully visible in the proving key") |
| verification key (`vk.key`) | `setup` | yes | yes |
| witness (inputs, outputs, intermediate values) | `gen_witness` | yes | **never** |
| proof file (`proof`, `instances`, plus unauthenticated copies) | `prove` | yes | yes |

## 2. Parties and what they want

| Party | Goal | Tested in |
|---|---|---|
| **Honest prover, honest verifier** | an accepted proof for a correct quantized inference | Phase 2 (21/21 valid), Phase 3 (40/40), Phase 6 (k = 1-16) |
| **Malicious prover** | make the verifier accept a wrong output, a different input, a different model, or a tampered proof | Phase 4 (11/11 tampering cases rejected by the verifier; 4/4 substitution cases rejected by verifier + claim check) |
| **Curious verifier** | learn private inputs or private weights from what it receives | Phase 8 (T1-T3) |
| **Party with a candidate list** (verifier or anyone who sees public values) | link a public value to a person in a list they already hold | Phase 8 (T3, T4) |
| **Network attacker** | alter a proof or its public values in transit | covered by the malicious-prover cases (same checks apply) |
| **Setup adversary** | knows the SRS trapdoor and could forge proofs | NOT tested; see assumption A2 |

## 3. Security goals and non-goals

| ID | Goal | Status in this harness |
|---|---|---|
| G1 | **Integrity**: an accepted proof means the quantized circuit ran on the stated public values | supported by Phase 4 (all tampering rejected) |
| G2 | **Model binding**: the verifier knows which model produced the output | depends on the mode, see section 4. Fixed: the key carries the model. Hashed: only the public weight hash identifies the model (two different models had an identical verification key). Private: no binding |
| G3 | **Input binding**: the proof cannot be reused for another input | supported by Phase 4 (changed or reused input rejected); for public and hashed inputs only |
| G4 | **Confidentiality of private values** toward the verifier | no leak FOUND (Phase 8 T1, T2). Zero-knowledge itself is a property of the proof system and is NOT shown by tests |

Non-goals (a valid proof says nothing about these):
- that the model is accurate or fair, or equal to the FP32 model. The quantization gap is reported next to every proof result (Phases 2, 5, 6);
- that the input is true (a prover can prove a false but well-formed input, unless the input is bound to a trusted source);
- that the public output does not reveal information (Phase 8 T4).

## 4. What the verifier learns, per visibility mode (logistic regression, 45 inputs)

Observed from real proofs (Phase 3; "verifier can read" counts the public instances) and from the EZKL documentation page "Visibility: What is Private?".

| Mode (input / weights / output) | Verifier reads | Model binding (G2) | Leak findings (Phase 8) |
|---|---|---|---|
| public / fixed / public (baseline) | 45 inputs, 1 output | verification key | weights not found in vk or settings (T2) |
| private / fixed / public | 1 output | verification key | inputs not found in proof, vk, settings (T2); proofs randomized (T1) |
| hashed / fixed / public | hash of inputs, 1 output | verification key | **input recovered from its hash** by dictionary search and by guessing one unknown feature (T3) |
| public / private / public | 45 inputs, 1 output | **none** | weights not found in proof, vk, settings (T2) |
| public / hashed / public | 45 inputs, hash of weights, 1 output | weight hash only (claim check required) | weights are high-entropy; a candidate model can be confirmed by its hash (Phase 4) |
| private / hashed / public | hash of weights, 1 output | weight hash only | as above |
| public / polycommit / public | 45 inputs, 1 output, commitment in the proof | UNVERIFIED (how a verifier checks it is not tested) | not tested |
| private / hashed / hashed | hash of weights, hash of output | weight hash only | output hash not tested for guessing (expected to be at least as easy as T3, since it is one value; UNVERIFIED) |

In every mode the public **output** itself is information: the logit was unique for 68.3% of the 16,281 test rows (T4).

## 5. Assumptions

- **A1 Software.** EZKL 23.0.5 and its proof system (Halo2, per the EZKL README) are implemented correctly. Upstream reports an audit of
  v21.0.0 only (Trail of Bits); 23.0.5 is not the audited version.
- **A2 Trusted setup.** The SRS downloaded by `get_srs` comes from an honest setup ceremony. Its provenance is UNVERIFIED; SHA-256 per size is
  recorded in `configs/srs_sha256.json` and `results/phase1_hashes.json` and never changed across runs.
- **A3 Authentic verifier artifacts.** The verifier obtains `vk.key` and `settings.json` from a trusted source and pins their SHA-256. Phase 4
  shows that a WRONG key is rejected, but a verifier handed an attacker's key and settings would verify the attacker's circuit.
- **A4 Claim check.** The verifier decodes the authenticated `instances` (never `pretty_public_inputs`, `hex_proof` or `timestamp`, which
  are not authenticated, Phase 4) and compares them with the expected input, output and, for hashed weights, the published model hash.
- **A5 Key handling.** The proving key and the compiled circuit stay with the prover when weights are meant to be secret.
- **A6 Model hash distribution.** With hashed weights, the expected weight hash reaches the verifier through a trusted channel.

## 6. Out of scope

- Proving zero-knowledge (cited from the proof system, not tested).
- Side channels: proving time, memory or proof-file size depending on private values.
- Model extraction, membership inference or inversion through many queries (the outputs are public by design in most modes).
- Compromise of the prover's machine, denial of service, and bugs outside what Phases 2-8 exercise.
- Verification on a separate machine, the EVM verifier, and checking polycommit values.

## 7. Practical consequences for a deployment

1. Pin `vk.key` and `settings.json` by hash and run the claim check on `instances` before trusting a result (A3, A4).
2. Use fixed or hashed weights when the verifier must know WHICH model ran; private weights give no binding.
3. Do not rely on `hashed` visibility to hide low-entropy inputs such as tabular records: it binds them, it does not hide them (T3).
   Use `private` when the verifier must not learn the input. (A salted commitment is a possible alternative; not tested here.)
4. Publish as little output as the use case allows: the logit links to a row far more often than the class does (T4).
