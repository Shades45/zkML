# Verification security report (phase4_security-20261125T004259Z, ezkl 23.0.5)

- Tampered or mismatched artifacts rejected by the cryptographic verifier: 11/11
- Substitution and claim cases rejected by the full pipeline (claim check + verifier): 4/4
- Valid proofs accepted: 2/2

| case | group | crypto verifier accepts | claim check passes | full pipeline accepts | why rejected |
|---|---|---|---|---|---|
| valid_hashed_weights | valid | True | True | True | none;  |
| valid_fixed_weights | valid | True | True | True | none;  |
| change_output_value | reject_crypto | False | False | False | cryptographic (constraint system not satisfied); public output -5.974609 differs from the claimed output -5.984619 |
| change_one_input_value | reject_crypto | False | False | False | cryptographic (constraint system not satisfied); public input differs from the intended input |
| flip_one_byte_in_proof | reject_crypto | False | True | False | malformed proof (transcript error);  |
| truncate_proof | reject_crypto | False | True | False | cryptographic (opening proof invalid);  |
| substitute_model_commitment | reject_crypto | False | False | False | cryptographic (constraint system not satisfied); weight hash differs from the expected model hash |
| junk_model_commitment | reject_crypto | False | False | False | cryptographic (constraint system not satisfied); weight hash differs from the expected model hash |
| wrong_vk_hashed_input_circuit | reject_crypto | False | False | False | cryptographic (constraint system not satisfied); verification key differs from the trusted key |
| wrong_vk_other_model_fixed | reject_crypto | False | False | False | cryptographic (constraint system not satisfied); verification key differs from the trusted key |
| requantized_circuit_old_proof | reject_crypto | False | False | False | cryptographic (constraint system not satisfied); verification key differs from the trusted key |
| fixed_weights_other_model_proof | reject_crypto | False | False | False | cryptographic (constraint system not satisfied); public output -5.690552 differs from the claimed output -5.984619 |
| reuse_proof_with_other_input | reject_crypto | False | False | False | cryptographic (constraint system not satisfied); public input differs from the intended input |
| hashed_weights_other_model_honest_proof | reject_pipeline | False | False | False | cryptographic (constraint system not satisfied); weight hash differs from the expected model hash; public output -5.690552 differs from the claimed output -5.984619; vk sha256 equal for model A and B circuits: False |
| hashed_weights_same_circuit_other_model | reject_pipeline | True | False | False | none; weight hash differs from the expected model hash; public output -5.690552 differs from the claimed output -5.984619; vk sha256 equal for model A and model B in identical settings: True |
| claimed_input_differs | reject_pipeline | True | False | False | none; public input differs from the intended input |
| claimed_output_differs | reject_pipeline | True | False | False | none; public output -5.984619 differs from the claimed output -5.484619 |
| info_edit_hex_proof_copy | informational | True | True | True | none; hex_proof is a redundant copy; observed to be ignored by the verifier |
| info_edit_pretty_fields | informational | True | True | True | none; pretty_public_inputs and timestamp edited; the claim check reads instances, so it still passes |
| info_claim_from_pretty_fields_fails | informational | True | False | False | none; public output -5.984619 differs from the claimed output 9.990000; a claim copied from the unauthenticated pretty field is rejected by the instance-based check |
