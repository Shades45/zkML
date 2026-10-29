"""Tests for the pure helpers in experiments/phase3_visibility.py. They need no EZKL installation."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "models"), str(ROOT / "experiments")]
import phase3_visibility as p3  # noqa: E402

PUBLIC = {"input": "public", "output": "public", "params": "fixed"}
SUMMARY_BASE = {"rescaled_inputs": 45, "inputs": 45, "rescaled_outputs": 1, "outputs": 1,
                "processed_inputs": 0, "processed_params": 0, "processed_outputs": 0}


def test_mode_label():
    assert p3.mode_label(PUBLIC) == "in:public/out:public/params:fixed"


def test_exposure_baseline_shows_inputs_and_outputs():
    text = p3.describe_exposure(SUMMARY_BASE, PUBLIC)
    assert "inputs (45 values)" in text and "outputs (1)" in text and "hash" not in text


def test_exposure_private_input_hides_inputs():
    s = dict(SUMMARY_BASE, rescaled_inputs=0, inputs=0)
    text = p3.describe_exposure(s, {"input": "private", "output": "public", "params": "fixed"})
    assert "inputs" not in text and "outputs (1)" in text


def test_exposure_hashed_everything():
    s = dict(SUMMARY_BASE, rescaled_inputs=0, inputs=0, rescaled_outputs=0, outputs=0, processed_params=1, processed_outputs=1)
    text = p3.describe_exposure(s, {"input": "private", "output": "hashed/public", "params": "hashed/public"})
    assert "hash of weights" in text and "hash of outputs" in text and "inputs" not in text


def test_exposure_polycommit_is_flagged_unverified():
    text = p3.describe_exposure(SUMMARY_BASE, {"input": "public", "output": "public", "params": "polycommit"})
    assert "UNVERIFIED" in text


def test_exposure_without_summary():
    assert "unknown" in p3.describe_exposure(None, PUBLIC)


def test_markdown_table_has_header_and_rows():
    rec = {"mode": {"name": "m", "input": "public", "output": "public", "params": "fixed"}, "exposure": "inputs",
           "circuit_rows": 282, "setup_s": 4.4, "pk_bytes": 138479371, "vk_bytes": 66823,
           "fidelity": {"max_abs": 5e-4, "top1": 1.0}, "valid_proofs": 5, "proofs": 5,
           "cost": {"prove": {"median": 0.9}, "verify": {"median": 0.019}, "proof_bytes": {"median": 23700.0},
                    "peak_rss_mb": {"median": 283.0}}}
    table = p3.markdown_table([rec])
    lines = table.strip().splitlines()
    assert len(lines) == 3 and lines[0].startswith("| mode") and "| m |" in lines[2] and "5/5" in lines[2]


def test_summarize():
    assert p3.summarize([]) is None
    assert p3.summarize([1.0, 3.0, 2.0]) == {"median": 2.0, "min": 1.0, "max": 3.0}
