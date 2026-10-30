"""Does verification really reject tampering?

Run from the repository root, with the EZKL environment active, stopping at the first failure:
    pytest security_tests -x -q -s

Groups
  valid            honest proofs: the claim check passes BEFORE verification, then the verifier accepts
  reject_crypto    tampered or mismatched artifacts: the CRYPTOGRAPHIC verifier alone must reject
  reject_pipeline  substitution and claim cases: the full pipeline (claim check + verifier) must reject
  informational    fields the verifier does not authenticate; results are recorded, not asserted

If a reject_crypto case is ACCEPTED, the test saves evidence and fails loudly. Do not "fix" it silently.
A valid proof shows the quantized circuit ran correctly on the stated public values. It does not show
that the model is accurate, fair, or equal to the floating-point model.
"""
import security_helpers as sh


# ---------------------------------------------------------------- valid

def test_valid_hashed_weights_proof(lab):
    rec = lab.run_case("valid_hashed_weights", "valid", lab.proof["HA"], "HA", claim=lab.claim_hashed,
                       kind="hashed_weights", expected_vk_of="HA")
    assert rec["claim_ok"], rec["note"]
    assert rec["crypto_accepts"] and rec["full_accepts"]


def test_valid_fixed_weights_proof(lab):
    rec = lab.run_case("valid_fixed_weights", "valid", lab.proof["FA"], "FA", claim=lab.claim_fixed,
                       kind="fixed", expected_vk_of="FA")
    assert rec["claim_ok"], rec["note"]
    assert rec["crypto_accepts"] and rec["full_accepts"]


# ---------------------------------------------------------------- reject_crypto

def _reject(lab, case, proof_obj, circuit, **kw):
    rec = lab.run_case(case, "reject_crypto", proof_obj, circuit, **kw)
    if rec["crypto_accepts"]:
        lab.serious(rec, proof_obj)
    assert not rec["full_accepts"]


def test_output_value_changed(lab):
    scale = lab._scale("HA")
    lay = sh.layout("hashed_weights", lab.n_inputs)
    wrong = lab.ezkl.float_to_felt(lab.claim_hashed["output"] + 0.01, scale)
    _reject(lab, "change_output_value", sh.set_instance(lab.proof["HA"], lay["output"], wrong), "HA",
            claim=lab.claim_hashed, kind="hashed_weights")


def test_input_value_changed(lab):
    scale = lab._scale("HA")
    lay = sh.layout("hashed_weights", lab.n_inputs)
    wrong = lab.ezkl.float_to_felt(lab.claim_hashed["input"][0] + 0.01, scale)
    _reject(lab, "change_one_input_value", sh.set_instance(lab.proof["HA"], lay["inputs"][0], wrong), "HA",
            claim=lab.claim_hashed, kind="hashed_weights")


def test_proof_byte_flipped(lab):
    _reject(lab, "flip_one_byte_in_proof", sh.flip_proof_byte(lab.proof["HA"]), "HA",
            claim=lab.claim_hashed, kind="hashed_weights")


def test_proof_truncated(lab):
    _reject(lab, "truncate_proof", sh.truncate_proof(lab.proof["HA"]), "HA",
            claim=lab.claim_hashed, kind="hashed_weights")


def test_weight_hash_replaced_by_other_models_hash(lab):
    other_hash = lab.proof["HB"]["instances"][0][0]
    _reject(lab, "substitute_model_commitment", sh.set_instance(lab.proof["HA"], 0, other_hash), "HA",
            claim=lab.claim_hashed, kind="hashed_weights")


def test_weight_hash_replaced_by_junk(lab):
    junk = lab.ezkl.float_to_felt(0.5, 0)
    _reject(lab, "junk_model_commitment", sh.set_instance(lab.proof["HA"], 0, junk), "HA",
            claim=lab.claim_hashed, kind="hashed_weights")


def test_verification_key_of_a_different_compatible_circuit(lab):
    _reject(lab, "wrong_vk_hashed_input_circuit", lab.proof["HA"], "HA", vk_from="HC",
            claim=lab.claim_hashed, kind="hashed_weights", expected_vk_of="HA")


def test_verification_key_of_a_different_model(lab):
    _reject(lab, "wrong_vk_other_model_fixed", lab.proof["FA"], "FA", vk_from="FB",
            claim=lab.claim_fixed, kind="fixed", expected_vk_of="FA")


def test_requantized_circuit_with_old_proof(lab):
    _reject(lab, "requantized_circuit_old_proof", lab.proof["HA"], "HA", vk_from="HA11", settings_from="HA11",
            claim=lab.claim_hashed, kind="hashed_weights", expected_vk_of="HA")


def test_fixed_weights_proof_of_another_model(lab):
    """Honest proof of model B presented to model A's verifier (fixed weights: the key carries the model)."""
    _reject(lab, "fixed_weights_other_model_proof", lab.proof["FB"], "FA",
            claim=lab.claim_fixed, kind="fixed", claim_scale_from="FB", expected_vk_of="FA")


def test_proof_reused_with_other_input(lab):
    scale = lab._scale("HA")
    lay = sh.layout("hashed_weights", lab.n_inputs)
    other = lab.X[lab.rows["other"]]
    forged = lab.proof["HA"]
    for pos, x in zip(lay["inputs"], other):
        forged = sh.set_instance(forged, pos, lab.ezkl.float_to_felt(float(x), scale))
    _reject(lab, "reuse_proof_with_other_input", forged, "HA", claim=lab.claim_hashed, kind="hashed_weights")


# ---------------------------------------------------------------- reject_pipeline

def test_honest_proof_of_another_model_under_hashed_weights(lab):
    """The cryptographic verifier may ACCEPT this (both circuits share one verification key).
    The weight-hash claim check must catch it. That is a finding about what the key does and does not bind."""
    rec = lab.run_case("hashed_weights_other_model_honest_proof", "reject_pipeline", lab.proof["HB"], "HA",
                       claim=lab.claim_hashed, kind="hashed_weights", expected_vk_of="HA",
                       note=f"vk sha256 equal for model A and B circuits: {lab.vk_sha['HA'] == lab.vk_sha['HB']}")
    assert not rec["full_accepts"]


def test_honest_proof_of_another_model_in_identical_circuit_settings(lab):
    """Model B proved in EXACTLY model A's circuit settings (no separate calibration).
    Expected: identical verification key, so the cryptographic verifier accepts the proof of the wrong model;
    only the public weight hash tells the models apart. This is the binding gap, shown without calibration luck."""
    same_vk = lab.vk_sha["HBS"] == lab.vk_sha["HA"]
    rec = lab.run_case("hashed_weights_same_circuit_other_model", "reject_pipeline", lab.proof["HBS"], "HA",
                       claim=lab.claim_hashed, kind="hashed_weights", expected_vk_of="HA",
                       note=f"vk sha256 equal for model A and model B in identical settings: {same_vk}")
    assert not rec["full_accepts"]


def test_proof_presented_for_a_different_claimed_input(lab):
    claim = dict(lab.claim_hashed, input=[float(x) for x in lab.X[lab.rows["other"]]])
    rec = lab.run_case("claimed_input_differs", "reject_pipeline", lab.proof["HA"], "HA", claim=claim, kind="hashed_weights")
    assert not rec["full_accepts"]


def test_proof_presented_with_a_different_claimed_output(lab):
    claim = dict(lab.claim_hashed, output=lab.claim_hashed["output"] + 0.5)
    rec = lab.run_case("claimed_output_differs", "reject_pipeline", lab.proof["HA"], "HA", claim=claim, kind="hashed_weights")
    assert not rec["full_accepts"]


# ---------------------------------------------------------------- informational

def test_hex_proof_copy_is_not_authenticated(lab):
    rec = lab.run_case("info_edit_hex_proof_copy", "informational", sh.flip_hex_proof_byte(lab.proof["HA"]), "HA",
                       claim=lab.claim_hashed, kind="hashed_weights",
                       note="hex_proof is a redundant copy; observed to be ignored by the verifier")
    assert rec["claim_ok"]


def test_pretty_fields_are_not_authenticated(lab):
    fake = sh.set_pretty_output(lab.proof["HA"], "9.99")
    rec = lab.run_case("info_edit_pretty_fields", "informational", fake, "HA", claim=lab.claim_hashed, kind="hashed_weights",
                       note="pretty_public_inputs and timestamp edited; the claim check reads instances, so it still passes")
    assert rec["claim_ok"]
    lie = dict(lab.claim_hashed, output=9.99)
    rec2 = lab.run_case("info_claim_from_pretty_fields_fails", "informational", fake, "HA", claim=lie, kind="hashed_weights",
                        note="a claim copied from the unauthenticated pretty field is rejected by the instance-based check")
    assert not rec2["claim_ok"]
