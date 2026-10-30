"""Session fixtures for the verification security tests.

They need ezkl, the Phase 1 data and the Phase 1 model. The first run builds six circuits and four honest
proofs (about a minute or two); every circuit shares ONE SRS file, otherwise cross-circuit rejections
would prove nothing.
"""
from __future__ import annotations

import csv
import dataclasses
import datetime as dt
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "models"), str(ROOT / "experiments"), str(ROOT / "security_tests")]

import security_helpers as sh  # noqa: E402

CONFIG_PATH = Path(os.environ.get("ZKML_SECURITY_CONFIG", ROOT / "configs" / "phase4_security.yaml"))
# name: (model, input visibility, weights visibility, scale key, instance layout kind)
CIRCUITS = {
    "HA":   ("A", "public",        "hashed/public", "main", "hashed_weights"),
    "HB":   ("B", "public",        "hashed/public", "main", "hashed_weights"),
    "FA":   ("A", "public",        "fixed",         "main", "fixed"),
    "FB":   ("B", "public",        "fixed",         "main", "fixed"),
    "HC":   ("A", "hashed/public", "fixed",         "main", "hashed_input"),
    "HA11": ("A", "public",        "hashed/public", "alt",  "hashed_weights"),
    "HBS":  ("B", "public",        "hashed/public", "main", "hashed_weights"),   # model B in A's exact circuit settings
}
SETTINGS_FROM = {"HBS": "HA"}
_LAB: "Lab | None" = None


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def make_model_b(src: Path, dst: Path, noise_std: float, seed: int) -> None:
    """Same architecture as model A, with every float parameter perturbed (a different model)."""
    import onnx
    from onnx import numpy_helper

    model = onnx.load(str(src))
    rng = np.random.default_rng(seed)
    for init in model.graph.initializer:
        arr = numpy_helper.to_array(init)
        if np.issubdtype(arr.dtype, np.floating):
            new = (arr + rng.normal(scale=noise_std, size=arr.shape)).astype(arr.dtype)
            init.CopyFrom(numpy_helper.from_array(new, init.name))
    dst.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(dst))


class Lab:
    """Everything the tests need: circuits, honest proofs, trusted claims, and a case runner."""

    def __init__(self) -> None:
        import ezkl
        from frameworks.ezkl_wrapper import EzklFramework
        from thesis_common import load_config, repo_path, start_run

        self.ezkl = ezkl
        self.cfg = yaml.safe_load(CONFIG_PATH.read_text())
        p1 = load_config(self.cfg["phase1_config"])
        self.run_id = start_run("phase4_security")
        self.version = metadata_version()
        self.base = repo_path(self.cfg["artifacts_dir"]) / self.run_id
        self.cases_dir = self.base / "cases"
        self.cases_dir.mkdir(parents=True, exist_ok=True)
        self.results: list[dict[str, Any]] = []
        self.srs_mode = self.cfg["srs_mode"]

        processed = repo_path(p1["data"]["processed_dir"])
        self.X = np.load(processed / "test.npz", allow_pickle=False)["X"].astype(np.float32)
        val = np.load(processed / f"{self.cfg['calibration']['source_split']}.npz", allow_pickle=False)["X"]
        calib = self.base / "calibration.json"
        calib.write_text(json.dumps({"input_data": [val[: self.cfg["calibration"]["rows"]].astype(float).reshape(-1).tolist()]}))

        model_a = repo_path(self.cfg["model_a_onnx"])
        model_b = self.base / "model_B.onnx"
        make_model_b(model_a, model_b, self.cfg["model_b"]["noise_std"], self.cfg["model_b"]["seed"])
        models = {"A": model_a, "B": model_b}
        self._check_models_differ(model_a, model_b)

        self.scales = {"main": self.cfg["scale_main"], "alt": self.cfg["scale_alt"]}
        self.fw: dict[str, Any] = {}
        self.art: dict[str, Any] = {}
        srs_source = None
        for name, (m, in_vis, w_vis, scale_key, _kind) in CIRCUITS.items():
            fw = EzklFramework(self.base / name, mem_gb=self.cfg["memory"]["mem_gb"], enforce_limit=self.cfg["memory"]["enforce_limit"])
            art = fw.setup(models[m], {
                "out_dir": str(self.base / name), "calibration_data": str(calib),
                "calibration_target": self.cfg["calibration"]["target"], "calibration_scales": [self.scales[scale_key]],
                "run_args": {"input_visibility": in_vis, "output_visibility": "public", "param_visibility": w_vis,
                             "input_scale": None, "param_scale": None, "logrows": None},
                "srs_mode": self.srs_mode, "srs_source": srs_source,
                "settings_source": self.art[SETTINGS_FROM[name]].paths["settings"] if name in SETTINGS_FROM else None,
            })
            srs_source = srs_source or art.paths["srs"]
            self.fw[name], self.art[name] = fw, art
        self._check_shared_srs()

        self.n_inputs = int(self.X.shape[1])
        self.rows = self.cfg["input_rows"]
        self.proof: dict[str, dict[str, Any]] = {}
        self.proof_path: dict[str, Path] = {}
        self.witness: dict[str, dict[str, Any]] = {}
        for name in ("HA", "HB", "HBS", "FA", "FB"):
            self._honest_proof(name, self.rows["primary"])
        self._check_layouts()
        self.claim_hashed = self._claim("HA", "hashed_weights")
        self.claim_fixed = self._claim("FA", "fixed")
        self.vk_sha = {n: sha256_file(self.art[n].paths["vk"]) for n in CIRCUITS}
        global _LAB
        _LAB = self

    # ------------------------------------------------------------------ construction checks
    def _check_models_differ(self, a: Path, b: Path) -> None:
        from export_onnx import onnx_logits_per_sample

        X = self.X[:20]
        diff = float(np.abs(onnx_logits_per_sample(str(a), X) - onnx_logits_per_sample(str(b), X)).max())
        assert diff > 1e-3, f"model B is not different enough from model A (max logit difference {diff:.2e})"

    def _check_shared_srs(self) -> None:
        hashes = {n: sha256_file(a.paths["srs"]) for n, a in self.art.items()}
        assert len(set(hashes.values())) == 1, f"circuits do not share one SRS: {hashes}"
        logrows = {n: a.settings["run_args"]["logrows"] for n, a in self.art.items()}
        assert len(set(logrows.values())) == 1, f"circuits use different logrows, so one SRS cannot serve all: {logrows}"
        self.srs_sha256 = next(iter(hashes.values()))

    def _honest_proof(self, name: str, row: int) -> None:
        inp = self.base / name / f"input_{row}.json"
        inp.write_text(json.dumps({"input_data": [self.X[row].astype(float).tolist()]}))
        path, res = self.fw[name].prove(self.art[name], inp, tag=f"honest_{row}")
        assert res.ok, f"honest proof for {name} failed: {res.details.get('error')}"
        verified, vres = self.fw[name].verify(self.art[name], path)
        assert verified, f"honest proof for {name} was not accepted: {vres.details.get('error')}"
        self.proof[name] = sh.load_json(path)
        self.proof_path[name] = path
        self.witness[name] = sh.load_json(self.art[name].directory / f"witness_honest_{row}.json")

    def _scale(self, name: str) -> int:
        return int(self.art[name].settings["run_args"]["input_scale"])

    def _check_layouts(self) -> None:
        """Fail loudly if the instance layout is not what the helpers assume."""
        ez = self.ezkl
        for name, kind in (("HA", "hashed_weights"), ("FA", "fixed")):
            lay = sh.layout(kind, self.n_inputs)
            inst = self.proof[name]["instances"][0]
            scale = self._scale(name)
            row = self.rows["primary"]
            assert [inst[i] for i in lay["inputs"]] == [ez.float_to_felt(float(x), scale) for x in self.X[row]], f"{name}: input layout differs"
            out_w = float(self.witness[name]["pretty_elements"]["rescaled_outputs"][0][0])
            assert abs(ez.felt_to_float(inst[lay["output"]], scale) - out_w) < 1e-9, f"{name}: output layout differs"
            if lay["hash"] is not None:
                assert inst[lay["hash"]] == self.witness[name]["processed_params"]["poseidon_hash"][0], f"{name}: hash layout differs"

    def _claim(self, name: str, kind: str) -> dict[str, Any]:
        row = self.rows["primary"]
        claim = {"input": [float(x) for x in self.X[row]],
                 "output": float(self.witness[name]["pretty_elements"]["rescaled_outputs"][0][0]),
                 "weights_hash": None}
        if kind == "hashed_weights":
            claim["weights_hash"] = self.witness[name]["processed_params"]["poseidon_hash"][0]
        return claim

    # ------------------------------------------------------------------ running cases
    def verify(self, tag: str, proof_obj: dict[str, Any], circuit: str, vk_from: str | None = None,
               settings_from: str | None = None) -> tuple[bool, str | None]:
        paths = dict(self.art[circuit].paths)
        if vk_from:
            paths["vk"] = self.art[vk_from].paths["vk"]
        if settings_from:
            paths["settings"] = self.art[settings_from].paths["settings"]
        art = dataclasses.replace(self.art[circuit], paths=paths)
        path = sh.save_json(proof_obj, self.cases_dir / f"{tag}.json")
        accepted, step = self.fw[circuit].verify(art, path)
        err = step.details.get("error") or (None if step.ok else "worker produced no result")
        return accepted, err

    def run_case(self, case: str, group: str, proof_obj: dict[str, Any], circuit: str, *, claim: dict[str, Any] | None = None,
                 kind: str | None = None, claim_scale_from: str | None = None, vk_from: str | None = None,
                 settings_from: str | None = None, expected_vk_of: str | None = None, note: str = "") -> dict[str, Any]:
        claim_ok, reasons = True, []
        if claim is not None:
            lay = sh.layout(kind, self.n_inputs)
            claim_ok, reasons = sh.check_claim(proof_obj, claim, lay, self._scale(claim_scale_from or circuit))
        vk_used = vk_from or circuit
        if expected_vk_of is not None and self.vk_sha[vk_used] != self.vk_sha[expected_vk_of]:
            claim_ok = False
            reasons.append("verification key differs from the trusted key")
        accepted, err = self.verify(case, proof_obj, circuit, vk_from, settings_from)
        rec = {
            "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "run_id": self.run_id,
            "ezkl_version": self.version, "srs_sha256": self.srs_sha256, "case": case, "group": group,
            "crypto_accepts": accepted, "claim_ok": claim_ok, "full_accepts": bool(accepted and claim_ok),
            "error_kind": sh.classify_error(err), "error_text": (err or "")[:140].replace("\n", " "),
            "note": "; ".join(reasons + ([note] if note else [])),
        }
        self.results.append(rec)
        return rec

    def serious(self, rec: dict[str, Any], proof_obj: dict[str, Any]) -> None:
        """A tampered proof was accepted: save evidence and fail loudly."""
        from thesis_common import repo_path

        out = repo_path("results/security_findings") / f"{rec['run_id']}_{rec['case']}"
        out.mkdir(parents=True, exist_ok=True)
        sh.save_json(proof_obj, out / "accepted_proof.json")
        (out / "record.json").write_text(json.dumps(rec, indent=2))
        for n in ("settings", "vk"):
            for name, art in self.art.items():
                shutil.copy(art.paths[n], out / f"{name}_{art.paths[n].name}")
        pytest.fail(f"SERIOUS FINDING: a tampered proof was ACCEPTED in case '{rec['case']}'. Evidence saved in {out}. "
                    f"Do not fix silently; report it.")


def metadata_version() -> str:
    from importlib import metadata

    return metadata.version("ezkl")


@pytest.fixture(scope="session")
def lab() -> Lab:
    pytest.importorskip("ezkl")
    return Lab()


def pytest_sessionfinish(session, exitstatus):  # noqa: ANN001
    """Write the CSV log and a short report when any case was run."""
    if _LAB is None or not _LAB.results:
        return
    from thesis_common import repo_path

    rows = _LAB.results
    csv_path = repo_path("results/security_tests.csv")
    new = not csv_path.exists()
    with open(csv_path, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        if new:
            w.writeheader()
        w.writerows(rows)
    by = lambda g: [r for r in rows if r["group"] == g]
    crypto = by("reject_crypto")
    pipe = by("reject_pipeline")
    lines = [f"# Verification security report ({_LAB.run_id}, ezkl {_LAB.version})", "",
             f"- Tampered or mismatched artifacts rejected by the cryptographic verifier: "
             f"{sum(not r['crypto_accepts'] for r in crypto)}/{len(crypto)}",
             f"- Substitution and claim cases rejected by the full pipeline (claim check + verifier): "
             f"{sum(not r['full_accepts'] for r in pipe)}/{len(pipe)}",
             f"- Valid proofs accepted: {sum(r['full_accepts'] for r in by('valid'))}/{len(by('valid'))}", "",
             "| case | group | crypto verifier accepts | claim check passes | full pipeline accepts | why rejected |", "|---|---|---|---|---|---|"]
    lines += [f"| {r['case']} | {r['group']} | {r['crypto_accepts']} | {r['claim_ok']} | {r['full_accepts']} | {r['error_kind']}; {r['note']} |" for r in rows]
    report = repo_path(f"results/runs/{_LAB.run_id}/security_report.md")
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))
    print(f"\nreport: {report}\nlog: {csv_path}")
