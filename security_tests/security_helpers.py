"""Helpers for the verification security tests.

Facts about ezkl 23.0.5 proof files that these helpers rely on (all observed, see lab_notebook):
  * the verifier reads `proof` (a list of bytes) and `instances` (the public values);
  * `hex_proof`, `pretty_public_inputs` and `timestamp` are NOT authenticated: editing them does not change
    the verification result, so a claim check must decode `instances`, never the pretty fields;
  * instance values are field elements written as hex strings; ezkl.float_to_felt / felt_to_float convert them.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any


def load_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text())


def save_json(obj: dict[str, Any], path: str | Path) -> Path:
    path = Path(path)
    path.write_text(json.dumps(obj))
    return path


# ------------------------------------------------------------------ tampering (all return copies)

def flip_proof_byte(proof: dict[str, Any], index: int = 100) -> dict[str, Any]:
    out = copy.deepcopy(proof)
    out["proof"][index] ^= 0x01
    return out


def flip_hex_proof_byte(proof: dict[str, Any], index: int = 100) -> dict[str, Any]:
    out = copy.deepcopy(proof)
    raw = bytearray.fromhex(out["hex_proof"][2:])
    raw[index] ^= 0x01
    out["hex_proof"] = "0x" + raw.hex()
    return out


def truncate_proof(proof: dict[str, Any], n_bytes: int = 32) -> dict[str, Any]:
    out = copy.deepcopy(proof)
    out["proof"] = out["proof"][:-n_bytes]
    return out


def set_instance(proof: dict[str, Any], index: int, felt_hex: str) -> dict[str, Any]:
    out = copy.deepcopy(proof)
    out["instances"][0][index] = felt_hex
    return out


def set_pretty_output(proof: dict[str, Any], value: str) -> dict[str, Any]:
    out = copy.deepcopy(proof)
    out["pretty_public_inputs"]["rescaled_outputs"] = [[value]]
    out["timestamp"] = 1
    return out


# ------------------------------------------------------------------ classification

def classify_error(error: str | None) -> str:
    """Why a verification failed: cryptographic rejection, malformed proof, incompatible key, or other."""
    if not error:
        return "none"
    if "constraint system is not satisfied" in error:
        return "cryptographic (constraint system not satisfied)"
    if "Transcript error" in error:
        return "malformed proof (transcript error)"
    if "Multi-opening proof was invalid" in error:
        return "cryptographic (opening proof invalid)"
    if "failed to load vk" in error:
        return "incompatible verification key (could not be loaded)"
    if "worker produced no result" in error:
        return "verifier process crashed"
    return "other"


# ------------------------------------------------------------------ instance layout and claim check

def layout(kind: str, n_inputs: int) -> dict[str, Any]:
    """Positions of the claim values inside instances[0] for the circuits used here."""
    if kind == "hashed_weights":     # observed: [hash of weights, inputs..., output]
        return {"hash": 0, "inputs": list(range(1, 1 + n_inputs)), "output": 1 + n_inputs}
    if kind == "fixed":              # observed: [inputs..., output]
        return {"hash": None, "inputs": list(range(n_inputs)), "output": n_inputs}
    raise ValueError(f"unknown layout kind {kind!r}")


def check_claim(proof: dict[str, Any], claim: dict[str, Any], lay: dict[str, Any], scale: int,
                output_scale: int | None = None) -> tuple[bool, list[str]]:
    """Compare the proof's PUBLIC INSTANCES with what the verifier intends to accept.

    claim: {"weights_hash": hex|None, "input": [floats], "output": float}
    Run this BEFORE calling the verifier. It never reads the unauthenticated pretty fields.
    """
    import ezkl

    inst = proof["instances"][0]
    reasons: list[str] = []
    if len(inst) != len(lay["inputs"]) + 1 + (1 if lay["hash"] is not None else 0):
        reasons.append(f"unexpected number of public values ({len(inst)})")
        return False, reasons
    if lay["hash"] is not None and claim.get("weights_hash") is not None and inst[lay["hash"]] != claim["weights_hash"]:
        reasons.append("weight hash differs from the expected model hash")
    expected_inputs = [ezkl.float_to_felt(x, scale) for x in claim["input"]]
    if [inst[i] for i in lay["inputs"]] != expected_inputs:
        reasons.append("public input differs from the intended input")
    out = ezkl.felt_to_float(inst[lay["output"]], scale if output_scale is None else output_scale)
    if abs(out - claim["output"]) > 1e-9:
        reasons.append(f"public output {out:.6f} differs from the claimed output {claim['output']:.6f}")
    return not reasons, reasons
