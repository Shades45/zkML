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
