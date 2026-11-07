#!/usr/bin/env python3
"""Phase 8 (EZKL only): does anything the verifier receives leak private values?

Usage (from the repository root, EZKL environment; or `python run_project.py run leakage`):
    python experiments/phase8_leakage.py [--config configs/phase8_leakage.yaml]
    options: --only t1 t2 t3 t4   --srs-mode insecure_local (tests only)   --no-memory-limit (tests only)
             --t3-dictionary-rows N   --t4-rows N   (smaller runs for tests)

What a verifier holds (ezkl 23.0.5, observed): the proof file, vk.key, settings.json and the SRS. Never the witness.

  T1 proof randomness   The same input is proved several times. The proof bytes must differ every time.
                        Why it matters: the proving key is public, so with deterministic proofs a verifier could
                        prove a GUESSED private input and compare proofs. Identical proofs are a SERIOUS finding.
  T2 plaintext search   Every private input value (private_input circuit) and every weight (private_weights circuit),
                        encoded as EZKL encodes them, is searched for in the verifier's files: hex (little and big
                        endian), raw 32-byte form (both orders) and the rescaled decimal string. Each value has a
                        control (the next representable value); a hit whose control is not found is flagged.
  T3 hash guessing      hashed_input publishes a Poseidon hash of the input. Using ONLY settings.json (scale) and
                        ezkl.poseidon_hash, the "verifier" recomputes hashes of candidate inputs:
                        (a) every row of a dictionary split; (b) one unknown feature, all other features known.
                        A recovered input shows that an unsalted hash does not hide low-entropy data.
  T4 output linkage     How many test rows share each exact public output value (baseline circuit). Not a
                        zero-knowledge question: it is what the PUBLIC OUTPUT itself reveals to someone with a
                        candidate list and the model.

Passing T1 and T2 means no leak was FOUND. It does not prove zero-knowledge, which rests on the proof system's design.
Outputs: results/phase8/leakage.json and leakage_report.md (copies in results/runs/<run_id>/). Nothing is added to
results.csv (no timing measurements). Exit code 3 = serious finding (artifacts are kept; do not "fix" silently).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "models"))
sys.path.insert(0, str(REPO_ROOT / "experiments"))

from frameworks.ezkl_wrapper import EzklFramework  # noqa: E402
from thesis_common import load_config, repo_path, start_run  # noqa: E402

VERIFIER_FILES = ("proof", "vk", "settings")   # what the verifier receives (the SRS is public and model-independent)


# ---------------------------------------------------------------- pure helpers (unit-tested without EZKL)

def felt_patterns(felt_hex: str, decimal: str | None = None) -> dict[str, bytes]:
    """Byte patterns under which a field element could appear in a file.

    felt_hex is the 64-hex-digit little-endian string that ezkl.float_to_felt returns (observed: the same form is
    used in witness and proof `instances`); the pretty fields use big-endian "0x..." strings.
    """
    raw_le = bytes.fromhex(felt_hex)
    if len(raw_le) != 32:
        raise ValueError(f"expected a 32-byte field element, got {len(raw_le)} bytes")
    raw_be = raw_le[::-1]
    pats = {"hex_le": felt_hex.lower().encode(), "hex_be": raw_be.hex().encode(),   # hex_be also matches "0x..." strings
            "raw_le": raw_le, "raw_be": raw_be}
    if decimal is not None:
        pats["decimal"] = f'"{decimal}"'.encode()
    return pats


def nonzero_bytes(felt_hex: str) -> int:
    return sum(b != 0 for b in bytes.fromhex(felt_hex))


def find_value(haystacks: dict[str, bytes], felt_hex: str, decimal: str | None = None) -> list[str]:
    """Where (file:pattern) the value occurs."""
    return [f"{name}:{kind}" for name, data in haystacks.items()
            for kind, pat in felt_patterns(felt_hex, decimal).items() if pat in data]


def classify_hit(found: list[str], control_found: list[str], nz_bytes: int) -> str:
    if not found:
        return "not found"
    if control_found:
        return "found, control also found (coincidence)"
    if nz_bytes >= 4:
        return "FOUND (high-entropy value)"
    return "FOUND (low-entropy value, control not found: check by hand)"


def is_flagged(classification: str) -> bool:
    return classification.startswith("FOUND")


def group_stats(values: np.ndarray) -> dict[str, Any]:
    """How many rows share each exact value (anonymity-set sizes)."""
    values = np.asarray(values)
    if values.ndim > 1:
        values = np.array([hash(tuple(r)) for r in values])
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    per_row = counts[inverse]
    return {
        "rows": int(len(values)), "distinct_values": int(len(counts)),
        "rows_unique": int((per_row == 1).sum()), "fraction_rows_unique": float((per_row == 1).mean()),
        "median_set_size": float(np.median(per_row)), "max_set_size": int(per_row.max()),
        "fraction_rows_set_size_le_5": float((per_row <= 5).mean()),
    }


def dictionary_lookup(target_hash: str, dict_hashes: list[str], X_dict: np.ndarray, x_target: np.ndarray) -> dict[str, Any]:
    """Candidate rows whose hash equals the target; recovered = some match has exactly the target's features."""
    matches = [i for i, h in enumerate(dict_hashes) if h == target_hash]
    recovered = any(np.array_equal(X_dict[i], x_target) for i in matches)
    return {"matches": matches[:20], "n_matches": len(matches), "recovered": bool(recovered)}


def standardize(raw: float, mean: float, std: float) -> np.float32:
    """Same arithmetic as models/adult_data.transform (float64, then float32)."""
    return np.float32((np.float64(raw) - mean) / std)


def guess_one_feature(x_target: np.ndarray, col: int, mean: float, std: float, low: int, high: int,
                      target_hash: str, hash_row: Callable[[np.ndarray], str]) -> dict[str, Any]:
    """Attacker knows every feature except column `col`; tries raw values low..high."""
    true_raw = int(round(float(x_target[col]) * std + mean))
    hits, t0 = [], time.perf_counter()
    for raw in range(low, high + 1):
        x = x_target.copy()
        x[col] = standardize(raw, mean, std)
        if hash_row(x) == target_hash:
            hits.append(raw)
    return {"true_value": true_raw, "true_in_range": low <= true_raw <= high, "guesses": high - low + 1,
            "hits": hits, "recovered": hits == [true_raw], "seconds": round(time.perf_counter() - t0, 3)}


def serious_findings(report: dict[str, Any]) -> list[str]:
    out = []
    for name, r in report.get("t1", {}).get("circuits", {}).items():
        if r.get("distinct_proofs") is not None and r["distinct_proofs"] < r["repeats"]:
            out.append(f"T1 {name}: identical proof bytes for the same input ({r['distinct_proofs']}/{r['repeats']} distinct)")
    for part in ("inputs", "weights"):
        for name, s in report.get("t2", {}).get(part, {}).get("searches", {}).items():
            if s.get("flagged"):
                out.append(f"T2 {part} in {name}: {s['flagged']} private value(s) found in the verifier's files")
    return out


def inconclusive(report: dict[str, Any]) -> list[str]:
    """Checks that must hold before a 'no leak found' or 'recovered' statement may be made."""
    out = [f"{name.upper()} did not finish: {err}" for name, err in report.get("errors", {}).items()]
    t2 = report.get("t2")
    if t2:
        if not t2.get("inputs", {}).get("encoding_matches_witness", False):
            out.append("T2 inputs: my encoding of the inputs differs from the witness")
        if not t2.get("positive_control", {}).get("detector_works", False):
            out.append("T2: positive control failed (the search did not find values that ARE public), so 'not found' means nothing")
        if not t2.get("weights", {}).get("quantization_cross_check", False):
            out.append("T2 weights: quantization cross-check failed")
    t3 = report.get("t3")
    if t3 and not t3.get("attacker_model_valid", False):
        out.append("T3: the attacker's recomputed hash does not equal the proof's public hash")
    return out


# ---------------------------------------------------------------- EZKL-dependent parts

class Lab:
    def __init__(self, cfg: dict[str, Any], args: argparse.Namespace) -> None:
        import ezkl

        self.ezkl, self.cfg = ezkl, cfg
        p1 = load_config(cfg["phase1_config"])
        self.processed = repo_path(p1["data"]["processed_dir"])
        self.X = np.load(self.processed / "test.npz", allow_pickle=False)["X"].astype(np.float32)
        self.spec = json.loads((self.processed / "preprocess.json").read_text())["spec"]
        self.model = repo_path(cfg["model_onnx"])
        self.srs_mode = args.srs_mode or cfg["srs_mode"]
        self.run_id = start_run("phase8_leakage")
        self.base = repo_path(cfg["artifacts_dir"]) / self.run_id
        self.base.mkdir(parents=True, exist_ok=True)
        calib = np.load(self.processed / f"{cfg['calibration']['source_split']}.npz", allow_pickle=False)["X"][: cfg["calibration"]["rows"]]
        self.calib = self.base / "calibration.json"
        self.calib.write_text(json.dumps({"input_data": [calib.astype(float).reshape(-1).tolist()]}))
        self.enforce = cfg["memory"]["enforce_limit"] and not args.no_memory_limit
        self.row = int(cfg["target_row"])
        self.art: dict[str, Any] = {}
        self.fw: dict[str, EzklFramework] = {}

    def circuit(self, name: str):
        if name not in self.art:
            c = self.cfg["circuits"][name]
            d = self.base / name
            fw = EzklFramework(d, mem_gb=self.cfg["memory"]["mem_gb"], enforce_limit=self.enforce, timeout_s=1800)
            print(f"  building circuit {name} (input {c['input']}, output {c['output']}, params {c['params']}) ...", flush=True)
            self.art[name] = fw.setup(self.model, {
                "out_dir": str(d), "calibration_data": str(self.calib), "calibration_target": self.cfg["calibration"]["target"],
                "calibration_scales": self.cfg["calibration"]["scales"], "srs_mode": self.srs_mode,
                "run_args": {"input_visibility": c["input"], "output_visibility": c["output"], "param_visibility": c["params"],
                             "input_scale": None, "param_scale": None, "logrows": None}})
            self.fw[name] = fw
        return self.fw[name], self.art[name]

    def prove(self, name: str, x: np.ndarray, tag: str) -> tuple[dict[str, Any], dict[str, Any], bool]:
        fw, art = self.circuit(name)
        inp = art.directory / f"input_{tag}.json"
        inp.write_text(json.dumps({"input_data": [x.astype(float).tolist()]}))
        proof_path, pr = fw.prove(art, inp, tag=tag)
        if not pr.ok:
            raise RuntimeError(f"prove failed in {name}: {pr.details.get('error')}")
        verified, _ = fw.verify(art, proof_path)
        proof = json.loads(proof_path.read_text())
        witness = json.loads((art.directory / f"witness_{tag}.json").read_text())
        return proof, witness, verified

    def settings(self, name: str) -> dict[str, Any]:
        return json.loads(Path(self.art[name].paths["settings"]).read_text())

    def verifier_files(self, name: str, proof_tag: str | None) -> dict[str, bytes]:
        art = self.art[name]
        files = {f"{name}/vk.key": Path(art.paths["vk"]).read_bytes(), f"{name}/settings.json": Path(art.paths["settings"]).read_bytes()}
        if proof_tag:
            files[f"{name}/proof_{proof_tag}.json"] = (art.directory / f"proof_{proof_tag}.json").read_bytes()
        return files

    def felt(self, v: float, scale: int) -> str:
        return self.ezkl.float_to_felt(float(v), scale)

    # ------------------------------------------------------------ T1
    def t1(self) -> dict[str, Any]:
        tc = self.cfg["t1_randomness"]
        out: dict[str, Any] = {"row": self.row, "circuits": {}}
        for name in tc["circuits"]:
            proofs, inst, ok = [], [], []
            for k in range(tc["repeats"]):
                p, _, v = self.prove(name, self.X[self.row], f"t1_{k}")
                proofs.append(tuple(p["proof"]))
                inst.append(p["instances"])
                ok.append(v)
            r = {"repeats": tc["repeats"], "distinct_proofs": len(set(proofs)), "all_verified": all(ok),
                 "public_values_identical": all(i == inst[0] for i in inst), "proof_bytes": len(proofs[0])}
            print(f"  T1 {name}: {r['distinct_proofs']}/{r['repeats']} distinct proofs, all verified {r['all_verified']}, "
                  f"public values identical {r['public_values_identical']}")
            out["circuits"][name] = r
        return out

    # ------------------------------------------------------------ T2
    def _search(self, felts: list[str], scale: int, files: dict[str, bytes]) -> dict[str, Any]:
        values, skipped = [], 0
        for f in felts:
            if self.ezkl.felt_to_int(f) == 0:
                skipped += 1
                continue
            v = self.ezkl.felt_to_float(f, scale)
            control = self.felt(v + 2.0 ** -scale, scale)
            found = find_value(files, f, repr(v))
            ctrl = find_value(files, control, repr(self.ezkl.felt_to_float(control, scale)))
            values.append({"value": v, "classification": classify_hit(found, ctrl, nonzero_bytes(f)), "found_in": found, "control_found_in": ctrl})
        flagged = sum(is_flagged(x["classification"]) for x in values)
        return {"files": sorted(files), "values_searched": len(values), "zeros_skipped": skipped, "flagged": flagged,
                "found_any_form": sum(bool(x["found_in"]) for x in values), "values": values}

    def t2(self) -> dict[str, Any]:
        import onnx
        from onnx import numpy_helper

        tc = self.cfg["t2_plaintext"]
        out: dict[str, Any] = {"row": self.row}
        # inputs
        name = tc["input_circuit"]
        _, witness, verified = self.prove(name, self.X[self.row], "t2")
        scale = int(self.settings(name)["run_args"]["input_scale"])
        felts = [self.felt(v, scale) for v in self.X[self.row]]
        enc_ok = felts == witness["inputs"][0]
        s = self._search(felts, scale, self.verifier_files(name, "t2"))
        out["inputs"] = {"circuit": name, "verified": verified, "encoding_matches_witness": enc_ok, "searches": {name: s}}
        print(f"  T2 inputs ({name}): encoding matches witness {enc_ok}; {s['values_searched']} non-zero values searched, "
              f"{s['found_any_form']} found in any form, {s['flagged']} flagged")
        # positive control: the same values are PUBLIC in the baseline circuit, so the search must find all of them there
        ctrl_name = tc.get("positive_control_circuit", "baseline_public")
        self.prove(ctrl_name, self.X[self.row], "t2")
        cs = self._search(felts, scale, {k: v for k, v in self.verifier_files(ctrl_name, "t2").items() if "proof_" in k})
        out["positive_control"] = {"circuit": ctrl_name, "values_searched": cs["values_searched"], "found": cs["found_any_form"],
                                   "detector_works": cs["values_searched"] > 0 and cs["found_any_form"] == cs["values_searched"]}
        print(f"  T2 positive control ({ctrl_name}, inputs public): {cs['found_any_form']}/{cs['values_searched']} found "
              f"-> detector works: {out['positive_control']['detector_works']}")
        # weights: quantize ONNX initializers (graph order) at param_scale; cross-check against EZKL's own weight hash
        wname = tc["weight_circuit"]
        self.circuit(wname)
        _, wit_h, _ = self.prove("hashed_weights", self.X[self.row], "t2w")
        pscale = int(self.settings(wname)["run_args"]["param_scale"])
        hscale = int(self.settings("hashed_weights")["run_args"]["param_scale"])
        m = onnx.load(str(self.model))
        params = np.concatenate([numpy_helper.to_array(i).astype(np.float64).reshape(-1) for i in m.graph.initializer
                                 if np.issubdtype(numpy_helper.to_array(i).dtype, np.floating)])
        wfelts = [self.felt(v, pscale) for v in params]
        ezkl_hash = (wit_h.get("processed_params") or {}).get("poseidon_hash") or [None]
        quant_ok = pscale == hscale and self.ezkl.poseidon_hash(wfelts)[0] == ezkl_hash[0]
        out["weights"] = {"circuit": wname, "param_scale": pscale, "hashed_weights_param_scale": hscale, "parameters": len(wfelts),
                          "quantization_cross_check": quant_ok, "searches": {}}
        if not quant_ok:
            why = "the two circuits use different param scales" if pscale != hscale else "my quantization of the ONNX weights does not reproduce EZKL's weight hash"
            out["weights"]["note"] = f"INCONCLUSIVE: {why}, so the search could look for the wrong values"
            print("  T2 weights: INCONCLUSIVE (quantization cross-check failed)")
            return out
        self.prove(wname, self.X[self.row], "t2")
        targets = {wname: self.verifier_files(wname, "t2")}
        for extra in tc.get("also_search_vk_of", []):
            self.circuit(extra)
            targets[extra] = self.verifier_files(extra, None)
        for tname, files in targets.items():
            s = self._search(wfelts, pscale, files)
            out["weights"]["searches"][tname] = s
            print(f"  T2 weights ({tname}): cross-check OK; {s['values_searched']} values searched, {s['found_any_form']} found, {s['flagged']} flagged")
        return out

    # ------------------------------------------------------------ T3
    def t3(self, dict_rows: int | None) -> dict[str, Any]:
        tc = self.cfg["t3_hash_guessing"]
        name = "hashed_input"
        self.circuit(name)
        scale = int(self.settings(name)["run_args"]["input_scale"])   # the attacker reads the scale from settings.json

        def hash_row(x: np.ndarray) -> str:
            return self.ezkl.poseidon_hash([self.felt(v, scale) for v in x])[0]

        n_dict = dict_rows if dict_rows is not None else tc["dictionary_rows"]
        Xd = np.load(self.processed / f"{tc['dictionary_split']}.npz", allow_pickle=False)["X"].astype(np.float32)
        Xd = Xd if n_dict is None else Xd[:n_dict]
        print(f"  T3: hashing {len(Xd)} candidate rows of '{tc['dictionary_split']}' with ezkl.poseidon_hash (scale {scale} from settings.json) ...", flush=True)
        t0 = time.perf_counter()
        dict_hashes = [hash_row(x) for x in Xd]
        t_hash = time.perf_counter() - t0
        numeric = self.spec["numeric"]
        out: dict[str, Any] = {"scale": scale, "dictionary_split": tc["dictionary_split"], "dictionary_rows": len(Xd),
                               "distinct_dictionary_hashes": len(set(dict_hashes)), "ms_per_hash": round(1000 * t_hash / max(len(Xd), 1), 3),
                               "targets": []}
        for t in range(min(tc["targets"], len(self.X))):
            proof, witness, verified = self.prove(name, self.X[t], f"t3_{t}")
            public_hash = proof["instances"][0][0]
            rec: dict[str, Any] = {"row": t, "verified": verified,
                                   "public_hash_equals_witness_hash": public_hash == witness["processed_inputs"]["poseidon_hash"][0],
                                   "attacker_hash_reproduces_public_hash": hash_row(self.X[t]) == public_hash}
            rec["a_dictionary"] = dictionary_lookup(public_hash, dict_hashes, Xd, self.X[t])
            rec["b_one_unknown"] = {}
            for g in tc["one_unknown_feature"]:
                col = numeric.index(g["feature"])
                rec["b_one_unknown"][g["feature"]] = guess_one_feature(
                    self.X[t], col, self.spec["means"][g["feature"]], self.spec["stds"][g["feature"]], g["low"], g["high"], public_hash, hash_row)
            b = ", ".join(f"{f} {'recovered' if r['recovered'] else 'not recovered'} ({r['guesses']} guesses)" for f, r in rec["b_one_unknown"].items())
            print(f"  T3 row {t}: verified {verified}; attacker hash == public hash {rec['attacker_hash_reproduces_public_hash']}; "
                  f"(a) {'recovered' if rec['a_dictionary']['recovered'] else 'not recovered'} ({rec['a_dictionary']['n_matches']} match); (b) {b}")
            out["targets"].append(rec)
        out["attacker_model_valid"] = all(r["attacker_hash_reproduces_public_hash"] for r in out["targets"])
        return out

    # ------------------------------------------------------------ T4
    def t4(self, rows: int | None) -> dict[str, Any]:
        tc = self.cfg["t4_output_linkage"]
        fw, art = self.circuit(tc["circuit"])
        n = rows if rows is not None else tc["rows"]
        X = self.X if n is None else self.X[:n]
        print(f"  T4: circuit outputs for {len(X)} test rows (witness only) ...", flush=True)
        out_vals, step = fw.fidelity_guarded(art, X, tag="t4")
        if out_vals is None:
            raise RuntimeError(f"T4 fidelity step failed: {step.details.get('error')}")
        stats = group_stats(out_vals)
        stats_class = group_stats((out_vals > 0).astype(int))
        print(f"  T4: {stats['fraction_rows_unique']:.1%} of rows have a unique public output; median set size {stats['median_set_size']:.0f}")
        return {"circuit": tc["circuit"], "output_scale": int(self.settings(tc["circuit"])["model_output_scales"][0]),
                "logit_output": stats, "if_only_the_class_were_public": stats_class}


# ---------------------------------------------------------------- report

def report_markdown(r: dict[str, Any]) -> str:
    L = [f"# Phase 8: leakage tests ({r['run_id']}, ezkl {r['ezkl_version']})", "",
         f"SRS mode: {r['srs_mode']}. Model: {r['model']}. These tests can find leaks; they cannot prove zero-knowledge.", ""]
    serious, unsure = r["serious_findings"], r["inconclusive"]
    L += ["## Verdict", ""]
    L += [f"- **SERIOUS:** {s}" for s in serious] + [f"- **INCONCLUSIVE:** {s}" for s in unsure]
    if not serious and not unsure and "t1" in r and "t2" in r:
        L.append("- No leak of private values found in the verifier's files (T1, T2), and the search was shown to work (positive control).")
    elif not serious and not unsure:
        L.append(f"- Partial run ({', '.join(t for t in ('t1', 't2', 't3', 't4') if t in r)}): no serious finding in the tests that ran.")
    if "t1" in r:
        L += ["", "## T1 proof randomness (same input proved repeatedly)", "", "| circuit | repeats | distinct proofs | all verified | public values identical |", "|---|---|---|---|---|"]
        L += [f"| {n} | {c['repeats']} | {c['distinct_proofs']} | {c['all_verified']} | {c['public_values_identical']} |" for n, c in r["t1"]["circuits"].items()]
    if "t2" in r:
        t2 = r["t2"]
        L += ["", "## T2 private values in the verifier's files (proof, vk.key, settings.json)", "",
              f"Inputs: encoding check against the witness: {t2['inputs']['encoding_matches_witness']}. "
              f"Weights: quantization cross-check against EZKL's weight hash: {t2['weights']['quantization_cross_check']}. "
              f"Positive control (same input values searched where they are public, {t2['positive_control']['circuit']} proof): "
              f"{t2['positive_control']['found']}/{t2['positive_control']['values_searched']} found.", "",
              "| what | searched in | values searched (zeros skipped) | found in any form | flagged |", "|---|---|---|---|---|"]
        for part in ("inputs", "weights"):
            for n, s in t2[part]["searches"].items():
                L.append(f"| {part} | {n}: {', '.join(Path(f).name for f in s['files'])} | {s['values_searched']} ({s['zeros_skipped']}) | {s['found_any_form']} | {s['flagged']} |")
        if t2["weights"].get("note"):
            L.append(f"\n{t2['weights']['note']}")
    if "t3" in r:
        t3 = r["t3"]
        rec_a = sum(t["a_dictionary"]["recovered"] for t in t3["targets"])
        L += ["", "## T3 guessing a hashed input (attacker uses only settings.json and ezkl.poseidon_hash)", "",
              f"Attacker model check (recomputed hash equals the proof's public hash): {t3['attacker_model_valid']}. "
              f"{t3['ms_per_hash']} ms per guess.", "",
              f"- (a) dictionary of {t3['dictionary_rows']} '{t3['dictionary_split']}' rows ({t3['distinct_dictionary_hashes']} distinct hashes): "
              f"input recovered for **{rec_a}/{len(t3['targets'])}** target rows."]
        feats = list(t3["targets"][0]["b_one_unknown"]) if t3["targets"] else []
        for f in feats:
            rs = [t["b_one_unknown"][f] for t in t3["targets"]]
            L.append(f"- (b) one unknown feature `{f}` ({rs[0]['guesses']} guesses each): recovered for **{sum(x['recovered'] for x in rs)}/{len(rs)}** "
                     f"(true value in guessed range for {sum(x['true_in_range'] for x in rs)})")
        L.append("\nMeaning: a public hash of a low-entropy input is a commitment, not hiding. Whoever can list candidate inputs recovers the true one.")
    if "t4" in r:
        a, c = r["t4"]["logit_output"], r["t4"]["if_only_the_class_were_public"]
        L += ["", "## T4 what the public output reveals (not a zero-knowledge question)", "",
              "| public output | rows | distinct values | rows with a unique value | median set size | rows in sets of size <= 5 |", "|---|---|---|---|---|---|",
              f"| logit (scale {r['t4']['output_scale']}) | {a['rows']} | {a['distinct_values']} | {a['fraction_rows_unique']:.1%} | {a['median_set_size']:.0f} | {a['fraction_rows_set_size_le_5']:.1%} |",
              f"| class only (reference) | {c['rows']} | {c['distinct_values']} | {c['fraction_rows_unique']:.1%} | {c['median_set_size']:.0f} | {c['fraction_rows_set_size_le_5']:.1%} |",
              "", "Meaning: someone who knows the model and holds a candidate list can link a public logit to a row this often. Publishing only the class (not tested as a circuit here) would reduce this."]
    L += ["", "## Not tested", "", "- Zero-knowledge itself (a property of the proof system; cite it, do not claim it from these tests).",
          "- Side channels (proving time or proof-file size depending on the private input).", "- Polycommit and private-weights substitution; separate-machine verification."]
    return "\n".join(L) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/phase8_leakage.yaml")
    ap.add_argument("--only", nargs="+", choices=["t1", "t2", "t3", "t4"])
    ap.add_argument("--srs-mode", choices=["download", "insecure_local"])
    ap.add_argument("--no-memory-limit", action="store_true")
    ap.add_argument("--t3-dictionary-rows", type=int)
    ap.add_argument("--t4-rows", type=int)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(repo_path(args.config)))
    lab = Lab(cfg, args)
    if lab.srs_mode == "insecure_local":
        print("WARNING: insecure_local SRS is for tests only. Do NOT report these results.")
    from importlib import metadata
    report: dict[str, Any] = {"run_id": lab.run_id, "ezkl_version": metadata.version("ezkl"), "srs_mode": lab.srs_mode,
                              "model": cfg["model_onnx"], "errors": {}}
    print(f"run_id: {lab.run_id} | tests: {args.only or ['t1', 't2', 't3', 't4']}")
    for name, fn in (("t1", lab.t1), ("t2", lab.t2), ("t3", lambda: lab.t3(args.t3_dictionary_rows)), ("t4", lambda: lab.t4(args.t4_rows))):
        if args.only and name not in args.only:
            continue
        print(f"\n== {name.upper()}")
        try:
            report[name] = fn()
        except Exception as exc:  # one failing test must not hide the others
            print(f"  {name} FAILED: {exc!r}")
            report["errors"][name] = repr(exc)
    report["serious_findings"] = serious_findings(report)
    report["inconclusive"] = inconclusive(report)
    out_dir = repo_path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    run_dir = repo_path(f"results/runs/{lab.run_id}")
    run_dir.mkdir(parents=True, exist_ok=True)
    md = report_markdown(report)
    for d in (out_dir, run_dir):
        (d / "leakage.json").write_text(json.dumps(report, indent=2, default=float) + "\n")
        (d / "leakage_report.md").write_text(md)
    print("\n" + md)
    print(f"saved: {out_dir.relative_to(REPO_ROOT)}/leakage_report.md and leakage.json (copies in results/runs/{lab.run_id}/)")
    if report["serious_findings"]:
        print(f"\nSERIOUS FINDING. Artifacts kept in {lab.base.relative_to(REPO_ROOT)}. Stop and report; do not fix silently.")
        return 3
    return 1 if report["inconclusive"] else 0


if __name__ == "__main__":
    sys.exit(main())
