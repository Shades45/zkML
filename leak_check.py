#!/usr/bin/env python3
"""Independent re-check of leakage tests T1 and T2. Standard library only.

It does NOT use EZKL, so it checks the harness's claims from the outside.

T1  python leak_check.py t1 proofA.json proofB.json proofC.json
    -> compares only the authenticated `proof` field and the `instances`
       (the whole files always differ because of `timestamp`).

T2  python leak_check.py t2 --secrets secrets.txt FILE [FILE ...]
    -> searches each FILE for every secret value in several encodings.
    secrets.txt: one value per line, either a 64-hex-digit little-endian felt
    (as float_to_felt returns it) or a plain decimal integer.
    Run it twice: once on files that SHOULD contain the values (positive
    control, e.g. a baseline proof with public input) and once on the files
    the verifier receives (proof, vk, settings) for the private run.
"""
import argparse, hashlib, json, sys

def load_secret(line):
    s = line.strip().lower().removeprefix("0x")
    if len(s) == 64 and all(c in "0123456789abcdef" for c in s):
        return int.from_bytes(bytes.fromhex(s), "little")
    return int(s)

def encodings(v):
    b_be = v.to_bytes(32, "big")
    b_le = v.to_bytes(32, "little")
    return {
        "raw32_BE": b_be,
        "raw32_LE": b_le,
        "hex_BE": b_be.hex().encode(),
        "hex_LE": b_le.hex().encode(),
        "hex_BE_short": format(v, "x").encode(),
        "decimal": str(v).encode(),
    }

def t2(args):
    secrets = [load_secret(l) for l in open(args.secrets) if l.strip()]
    print(f"{len(secrets)} secret values loaded")
    small = [v for v in secrets if v < 10**6]
    if small:
        print(f"WARNING: {len(small)} values are small (<10^6); their short-hex/decimal "
              "forms can appear by chance. Judge them by the raw32/hex64 encodings.")
    for path in args.files:
        data = open(path, "rb").read()
        found = 0
        for i, v in enumerate(secrets):
            hits = [name for name, pat in encodings(v).items() if pat in data]
            strong = [h for h in hits if h in ("raw32_BE", "raw32_LE", "hex_BE", "hex_LE")]
            if hits:
                found += 1
                tag = "STRONG" if strong else "weak (short form only)"
                print(f"  {path}: value #{i} found as {hits} -> {tag}")
        print(f"{path}: {found}/{len(secrets)} values found  "
              f"(sha256 {hashlib.sha256(data).hexdigest()[:16]}...)")

def canon(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True).encode()).hexdigest()

def t1(args):
    rows = []
    for path in args.files:
        d = json.load(open(path))
        if "proof" not in d or "instances" not in d:
            sys.exit(f"{path}: no 'proof' or 'instances' key; keys are {list(d)}")
        rows.append((path, canon(d["proof"]), canon(d["instances"])))
        print(f"{path}\n   proof     {rows[-1][1][:16]}...\n   instances {rows[-1][2][:16]}...")
    proofs = {r[1] for r in rows}
    insts = {r[2] for r in rows}
    print(f"\ndistinct proof fields:     {len(proofs)}/{len(rows)}")
    print(f"distinct instances fields: {len(insts)}/{len(rows)}")
    if len(insts) != 1:
        print("NOT a valid T1 result: the public statements differ, so these are not the same input/output.")
    elif len(proofs) == len(rows):
        print("T1 confirmed: same statement, every proof is different (randomized).")
    else:
        print("T1 NOT confirmed: some proofs are identical for the same statement.")

ap = argparse.ArgumentParser()
sub = ap.add_subparsers(dest="cmd", required=True)
a1 = sub.add_parser("t1"); a1.add_argument("files", nargs="+")
a2 = sub.add_parser("t2"); a2.add_argument("--secrets", required=True); a2.add_argument("files", nargs="+")
args = ap.parse_args()
{"t1": t1, "t2": t2}[args.cmd](args)
