"""Tests for the pure helpers in security_tests/security_helpers.py (no EZKL needed except where noted)."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "security_tests"))
import security_helpers as sh  # noqa: E402

PROOF = {"proof": list(range(200)), "hex_proof": "0x" + bytes(range(200)).hex(),
         "instances": [["aa", "bb", "cc"]], "pretty_public_inputs": {"rescaled_outputs": [["1.0"]]}, "timestamp": 5}


def test_flip_proof_byte_changes_only_the_proof():
    out = sh.flip_proof_byte(PROOF, 10)
    assert out["proof"][10] == PROOF["proof"][10] ^ 1
    assert out["hex_proof"] == PROOF["hex_proof"] and out["instances"] == PROOF["instances"]
    assert PROOF["proof"][10] == 10                      # the original is untouched


def test_flip_hex_proof_byte_changes_only_the_hex_copy():
    out = sh.flip_hex_proof_byte(PROOF, 10)
    assert out["hex_proof"] != PROOF["hex_proof"] and out["proof"] == PROOF["proof"]


def test_truncate_and_set_instance():
    assert len(sh.truncate_proof(PROOF, 32)["proof"]) == 168
    assert sh.set_instance(PROOF, 1, "zz")["instances"][0] == ["aa", "zz", "cc"]
    assert PROOF["instances"][0] == ["aa", "bb", "cc"]


def test_set_pretty_output_leaves_instances_alone():
    out = sh.set_pretty_output(PROOF, "9.99")
    assert out["pretty_public_inputs"]["rescaled_outputs"] == [["9.99"]] and out["instances"] == PROOF["instances"]


@pytest.mark.parametrize("text,expected", [
    (None, "none"),
    ("Failed to run verify: [halo2] The constraint system is not satisfied", "cryptographic (constraint system not satisfied)"),
    ("[halo2] Transcript error: Invalid elliptic curve", "malformed proof (transcript error)"),
    ("[halo2] Multi-opening proof was invalid", "cryptographic (opening proof invalid)"),
    ("[pfsys] failed to load vk from file", "incompatible verification key (could not be loaded)"),
    ("worker produced no result file (killed or crashed)", "verifier process crashed"),
    ("something else", "other"),
])
def test_classify_error(text, expected):
    assert sh.classify_error(text) == expected


def test_layouts():
    assert sh.layout("hashed_weights", 3) == {"hash": 0, "inputs": [1, 2, 3], "output": 4}
    assert sh.layout("fixed", 3) == {"hash": None, "inputs": [0, 1, 2], "output": 3}
    with pytest.raises(ValueError):
        sh.layout("nope", 3)


def test_check_claim_detects_each_mismatch():
    ezkl = pytest.importorskip("ezkl")
    scale = 13
    inst = [ "hashvalue", ezkl.float_to_felt(0.5, scale), ezkl.float_to_felt(-1.0, scale), ezkl.float_to_felt(0.25, scale)]
    proof = {"instances": [inst]}
    lay = sh.layout("hashed_weights", 2)
    good = {"weights_hash": "hashvalue", "input": [0.5, -1.0], "output": 0.25}
    assert sh.check_claim(proof, good, lay, scale) == (True, [])
    ok, why = sh.check_claim(proof, dict(good, weights_hash="other"), lay, scale)
    assert not ok and "weight hash" in why[0]
    ok, why = sh.check_claim(proof, dict(good, input=[0.5, 1.0]), lay, scale)
    assert not ok and "input" in why[0]
    ok, why = sh.check_claim(proof, dict(good, output=0.5), lay, scale)
    assert not ok and "output" in why[0]
    ok, why = sh.check_claim({"instances": [inst[:-1]]}, good, lay, scale)
    assert not ok and "number of public values" in why[0]
