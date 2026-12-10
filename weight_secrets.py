#!/usr/bin/env python3
"""Build secrets_t2w.txt (the model weights as EZKL field elements) for leak_check.py t2.

No EZKL needed. Encoding: felt = round(x * 2^scale) mod r, written as 64 hex digits,
little-endian, where r is the BN254 scalar field (the field EZKL's felts use; checked
against your witness: -0.9959716796875 at scale 13 -> 22e0ffef93f5e143...6430).

Usage (in an environment that has `onnx`, e.g. .venv-ml):
  python weight_secrets.py MODEL.onnx hashed_weights/settings.json hashed_weights/witness_t2w.json secrets_t2w.txt

Step 1 is a SELF-TEST: it encodes the readable inputs in the witness with the input scale
and compares them with the witness's own field elements. If that fails, the encoding is
wrong and the weight search would mean nothing, so the script stops.
"""
import json, sys
import numpy as np
import onnx
from onnx import numpy_helper

R = 21888242871839275222246405745257275088548364400416034343698204186575808495617

def felt(x, scale):
    return (round(float(x) * 2 ** scale) % R).to_bytes(32, "little").hex()

def find_key(obj, key):
    if isinstance(obj, dict):
        if key in obj:
            return obj[key]
        for v in obj.values():
            r = find_key(v, key)
            if r is not None:
                return r
    elif isinstance(obj, list):
        for v in obj:
            r = find_key(v, key)
            if r is not None:
                return r
    return None

onnx_path, settings_path, witness_path, out_path = sys.argv[1:5]
settings = json.load(open(settings_path))
in_scale = find_key(settings, "input_scale")
p_scale = find_key(settings, "param_scale")
print(f"input_scale={in_scale}  param_scale={p_scale}")
if in_scale is None or p_scale is None:
    sys.exit("could not find input_scale / param_scale in settings.json")

# 1. self-test on the inputs
w = json.load(open(witness_path))
pretty = [x for row in w["pretty_elements"]["rescaled_inputs"] for x in row]
felts = [x for row in w["inputs"] for x in row]
bad = [i for i, (a, b) in enumerate(zip(pretty, felts)) if felt(a, in_scale) != b]
print(f"self-test: {len(pretty) - len(bad)}/{len(pretty)} witness inputs reproduced")
if bad:
    sys.exit(f"SELF-TEST FAILED at positions {bad[:10]}: encoding differs, do not use this secrets file")

# 2. weights in ONNX initializer order, at param_scale
model = onnx.load(onnx_path)
vals, names = [], []
for init in model.graph.initializer:
    arr = numpy_helper.to_array(init).astype(np.float64).ravel()
    names.append(f"{init.name}{list(numpy_helper.to_array(init).shape)}")
    vals += list(arr)
print("initializers:", ", ".join(names), f"-> {len(vals)} values")
enc = [felt(v, p_scale) for v in vals]
zero = "0" * 64
uniq = sorted(set(e for e in enc if e != zero))
print(f"{sum(e != zero for e in enc)} non-zero weights after rounding, {len(uniq)} distinct")
open(out_path, "w").write("\n".join(uniq) + "\n")
print("wrote", out_path)
