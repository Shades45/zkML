"""Tests for the pure helpers of the Phase 8 leakage tests. They need no EZKL installation
(the hash function is replaced by a stand-in where needed)."""
import hashlib
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "models"), str(ROOT / "experiments")]
import phase8_leakage as lk  # noqa: E402

# 6867 = 0x1ad3, little-endian 32-byte hex (the form ezkl.float_to_felt returns; observed)
FELT = "d31a" + "00" * 30


def test_felt_patterns_cover_both_byte_orders_and_hex_forms():
    p = lk.felt_patterns(FELT, "0.8382568359375")
    assert p["raw_le"] == bytes.fromhex(FELT) and p["raw_be"] == bytes.fromhex(FELT)[::-1]
    assert p["hex_be"].endswith(b"1ad3") and p["hex_le"] == FELT.encode()
    assert p["decimal"] == b'"0.8382568359375"'


def test_felt_patterns_reject_wrong_length():
    with pytest.raises(ValueError):
        lk.felt_patterns("d31a")


def test_find_value_sees_every_form():
    be_hex = "0x" + bytes.fromhex(FELT)[::-1].hex()
    files = {
        "proof.json": b'{"instances": [["' + FELT.encode() + b'"]]}',
        "pretty.json": b'{"outputs": [["' + be_hex.encode() + b'"]]}',
        "vk.key": b"\x01\x02" + bytes.fromhex(FELT) + b"\x03",
        "hexproof.json": b'{"hex_proof": "0xabcd' + bytes.fromhex(FELT)[::-1].hex().encode() + b'ef"}',
        "settings.json": b'{"rescaled": ["0.8382568359375"]}',
        "clean.bin": b"\x00" * 64,
    }
    hits = lk.find_value(files, FELT, "0.8382568359375")
    assert "proof.json:hex_le" in hits and "pretty.json:hex_be" in hits and "vk.key:raw_le" in hits
    assert "hexproof.json:hex_be" in hits and "settings.json:decimal" in hits
    assert not any(h.startswith("clean.bin") for h in hits)


@pytest.mark.parametrize("found, control, nz, expected", [
    ([], [], 2, "not found"),
    (["a:raw_le"], ["a:raw_le"], 2, "found, control also found (coincidence)"),
    (["a:hex_le"], [], 32, "FOUND (high-entropy value)"),
    (["a:raw_le"], [], 2, "FOUND (low-entropy value, control not found: check by hand)"),
])
def test_classify_hit(found, control, nz, expected):
    assert lk.classify_hit(found, control, nz) == expected
    assert lk.is_flagged(expected) == expected.startswith("FOUND")


def test_nonzero_bytes():
    assert lk.nonzero_bytes(FELT) == 2
    assert lk.nonzero_bytes("ff" * 32) == 32


def test_group_stats_counts_anonymity_sets():
    s = lk.group_stats(np.array([0.5, 0.5, 0.25, 1.0, 1.0, 1.0, 2.0]))
    assert s["rows"] == 7 and s["distinct_values"] == 4
    assert s["rows_unique"] == 2 and s["max_set_size"] == 3
    assert s["median_set_size"] == 2.0
    assert s["fraction_rows_set_size_le_5"] == 1.0


def _h(x):
    return hashlib.sha256(np.asarray(x, dtype=np.float32).tobytes()).hexdigest()


def test_dictionary_lookup_recovers_and_handles_duplicate_rows():
    X = np.array([[1, 2], [3, 4], [1, 2]], dtype=np.float32)
    hashes = [_h(x) for x in X]
    r = lk.dictionary_lookup(_h([1, 2]), hashes, X, np.array([1, 2], dtype=np.float32))
    assert r["recovered"] and r["n_matches"] == 2 and r["matches"] == [0, 2]
    miss = lk.dictionary_lookup(_h([9, 9]), hashes, X, np.array([9, 9], dtype=np.float32))
    assert not miss["recovered"] and miss["n_matches"] == 0


def test_standardize_matches_the_phase1_transform():
    raw = np.array([39.0])
    expected = ((raw - 38.6) / 13.6).astype(np.float32)[0]       # models/adult_data.transform arithmetic
    assert lk.standardize(39, 38.6, 13.6) == expected


def test_guess_one_feature_recovers_the_true_value():
    mean, std = 38.6, 13.6
    x = np.array([lk.standardize(52, mean, std), 0.3, 1.0], dtype=np.float32)
    r = lk.guess_one_feature(x, 0, mean, std, 17, 90, _h(x), _h)
    assert r["recovered"] and r["hits"] == [52] and r["true_value"] == 52 and r["guesses"] == 74


def test_guess_one_feature_outside_range_is_not_recovered():
    mean, std = 38.6, 13.6
    x = np.array([lk.standardize(95, mean, std), 0.3], dtype=np.float32)
    r = lk.guess_one_feature(x, 0, mean, std, 17, 90, _h(x), _h)
    assert not r["recovered"] and not r["true_in_range"] and r["hits"] == []


def test_serious_findings_flag_identical_proofs_and_found_values():
    report = {"t1": {"circuits": {"private_input": {"repeats": 3, "distinct_proofs": 1}, "hashed_input": {"repeats": 3, "distinct_proofs": 3}}},
              "t2": {"inputs": {"searches": {"private_input": {"flagged": 2}}}, "weights": {"searches": {"private_weights": {"flagged": 0}}}}}
    out = lk.serious_findings(report)
    assert len(out) == 2 and "T1 private_input" in out[0] and "T2 inputs in private_input" in out[1]
    assert lk.serious_findings({}) == []


def _good_report():
    return {"errors": {}, "t2": {"inputs": {"encoding_matches_witness": True}, "positive_control": {"detector_works": True},
                                 "weights": {"quantization_cross_check": True}},
            "t3": {"attacker_model_valid": True}}


def test_inconclusive_is_empty_when_all_checks_hold():
    assert lk.inconclusive(_good_report()) == []


@pytest.mark.parametrize("path, text", [
    (("t2", "positive_control", "detector_works"), "positive control failed"),
    (("t2", "weights", "quantization_cross_check"), "quantization cross-check failed"),
    (("t2", "inputs", "encoding_matches_witness"), "encoding"),
    (("t3", "attacker_model_valid"), "T3"),
])
def test_inconclusive_names_each_failed_check(path, text):
    r = _good_report()
    d = r
    for key in path[:-1]:
        d = d[key]
    d[path[-1]] = False
    out = lk.inconclusive(r)
    assert len(out) == 1 and text in out[0]


def test_a_failed_test_is_inconclusive():
    r = _good_report()
    r["errors"]["t4"] = "RuntimeError('boom')"
    assert lk.inconclusive(r) == ["T4 did not finish: RuntimeError('boom')"]


def test_report_never_claims_no_leak_when_inconclusive():
    r = {"run_id": "x", "ezkl_version": "23.0.5", "srs_mode": "download", "model": "m", "serious_findings": [],
         "inconclusive": ["T2: positive control failed"],
         "t1": {"circuits": {}}, "t2": {"inputs": {"encoding_matches_witness": True, "searches": {}},
                                       "positive_control": {"circuit": "baseline_public", "found": 0, "values_searched": 3},
                                       "weights": {"quantization_cross_check": True, "searches": {}}}}
    md = lk.report_markdown(r)
    assert "INCONCLUSIVE" in md and "No leak of private values found" not in md
