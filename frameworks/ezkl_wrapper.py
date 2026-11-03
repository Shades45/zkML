"""EZKL wrapper implementing the common ZkmlFramework interface.

Each of setup / prove / verify runs in its own subprocess (frameworks/ezkl_worker.py) under the
memory guard, so peak RSS, swap, temperature and CPU frequency are measured per step.
"""
from __future__ import annotations

import json
import math
import sys
import time
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "experiments"))

import guard  # noqa: E402
from frameworks.base import Artifacts, StepResult, ZkmlFramework  # noqa: E402

WORKER = REPO_ROOT / "frameworks" / "ezkl_worker.py"


class EzklFramework(ZkmlFramework):
    name = "ezkl"

    def __init__(self, work_dir: str | Path, mem_gb: float = 20.0, enforce_limit: bool = True,
                 python: str = sys.executable, timeout_s: float | None = None) -> None:
        self.work_dir = Path(work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.mem_gb = mem_gb
        self.enforce_limit = enforce_limit
        self.python = python
        self.timeout_s = timeout_s
        self._last: dict[str, StepResult] = {}
        self._counter = 0

    @property
    def version(self) -> str:
        return metadata.version("ezkl")

    # ------------------------------------------------------------------ internals
    def _run_step(self, step: str, args: dict[str, Any], tag: str) -> StepResult:
        args_path = self.work_dir / f"{step}_{tag}_args.json"
        result_path = self.work_dir / f"{step}_{tag}_result.json"
        result_path.unlink(missing_ok=True)
        args = {**args, "result_path": str(result_path)}
        args_path.write_text(json.dumps(args, indent=2))
        g = guard.run_guarded([self.python, str(WORKER), step, str(args_path)],
                              mem_gb=self.mem_gb, use_systemd=self.enforce_limit, timeout_s=self.timeout_s)
        if result_path.exists():
            details = json.loads(result_path.read_text())
        else:
            details = {"ok": False, "error": "worker produced no result file (killed or crashed)"}
        ok = bool(details.get("ok")) and g["returncode"] == 0
        res = StepResult(step=step, ok=ok, core_seconds=float(details.get("core_seconds", math.nan)),
                         guard=g, details=details)
        self._last[step] = res
        return res

    # ------------------------------------------------------------------ interface
    def setup(self, model_onnx: str | Path, config: dict[str, Any]) -> Artifacts:
        out_dir = Path(config["out_dir"])
        res = self._run_step("setup", {
            "model": str(model_onnx),
            "out_dir": str(out_dir),
            "calibration_data": str(config["calibration_data"]),
            "calibration_target": config["calibration_target"],
            "calibration_scales": config.get("calibration_scales"),
            "run_args": config["run_args"],
            "srs_mode": config["srs_mode"],
            "srs_source": str(config["srs_source"]) if config.get("srs_source") else None,
            "srs_cache_dir": str(config.get("srs_cache_dir", REPO_ROOT / "artifacts" / "srs_cache")),
            "srs_hash_file": str(config.get("srs_hash_file", REPO_ROOT / "configs" / "srs_sha256.json")),
            "srs_max_mb": config.get("srs_max_mb", 1000),   # refuse (and report) downloads estimated above this size
            "settings_source": str(config["settings_source"]) if config.get("settings_source") else None,
        }, tag="main")
        if not res.ok:
            raise RuntimeError(f"EZKL setup failed: {res.details.get('error')}\n{res.details.get('traceback', '')}")
        paths = {k: Path(v) for k, v in res.details["paths"].items()}
        return Artifacts(directory=out_dir, paths=paths, setup_result=res, settings=res.details["settings_summary"])

    def prove(self, artifacts: Artifacts, input_path: str | Path, tag: str | None = None) -> tuple[Path, StepResult]:
        self._counter += 1
        tag = tag or f"{self._counter:05d}"
        proof_path = artifacts.directory / f"proof_{tag}.json"
        witness_path = artifacts.directory / f"witness_{tag}.json"
        res = self._run_step("prove", {
            "paths": {k: str(v) for k, v in artifacts.paths.items()},
            "input": str(input_path), "proof_path": str(proof_path), "witness_path": str(witness_path),
        }, tag=tag)
        return proof_path, res

    def verify(self, artifacts: Artifacts, proof_path: str | Path, public_inputs: Any = None) -> tuple[bool, StepResult]:
        # public_inputs is reserved for the Phase 4 claim check (model commitment, output, input).
        tag = Path(proof_path).stem
        res = self._run_step("verify", {
            "paths": {k: str(v) for k, v in artifacts.paths.items()}, "proof_path": str(proof_path),
        }, tag=tag)
        return bool(res.ok and res.details.get("verified")), res

    def measure(self) -> dict[str, Any]:
        s, p, v = (self._last.get(k) for k in ("setup", "prove", "verify"))

        def tget(res: StepResult | None, key: str) -> float | None:
            return None if res is None else res.details.get("timings", {}).get(key)

        peaks = [r.guard["peak_rss_mb"] for r in (s, p, v) if r is not None]
        sizes = {} if s is None else s.details.get("sizes", {})
        return {
            "setup_time": None if s is None else s.core_seconds,
            "prove_time": tget(p, "prove"),
            "verify_time": tget(v, "verify"),
            "peak_rss": max(peaks) if peaks else None,
            "proof_size": None if p is None else p.details.get("proof_bytes"),
            "pk_size": sizes.get("pk"),
            "vk_size": sizes.get("vk"),
            "circuit_size": None if s is None else s.details.get("settings_summary", {}).get("num_rows"),
        }

    # ------------------------------------------------------------------ fidelity helper
    def quantized_logits(self, artifacts: Artifacts, X: np.ndarray, progress_every: int = 2000) -> np.ndarray:
        """Circuit (quantized) outputs for every row of X, via witness generation only (no proving).

        Returns shape (n,) for a single-output model and (n, n_outputs) otherwise. Rows whose output is not
        readable in the witness are NaN.
        """
        import ezkl

        tmp = artifacts.directory / "fidelity_tmp"
        tmp.mkdir(exist_ok=True)
        inp, wit = tmp / "input.json", tmp / "witness.json"
        P = artifacts.paths
        out: np.ndarray | None = None
        t0 = time.perf_counter()
        for i in range(len(X)):
            inp.write_text(json.dumps({"input_data": [X[i].astype(float).reshape(-1).tolist()]}))
            ezkl.gen_witness(str(inp), str(P["compiled"]), str(wit), str(P["vk"]), str(P["srs"]))
            w = json.loads(wit.read_text())
            rescaled = w["pretty_elements"].get("rescaled_outputs")
            values = np.array([float(v) for row in rescaled for v in row]) if rescaled else None
            if out is None:
                out = np.full((len(X), len(values) if values is not None else 1), np.nan)
            if values is not None:
                out[i, : len(values)] = values
            if progress_every and (i + 1) % progress_every == 0:
                print(f"  fidelity: {i + 1}/{len(X)} rows ({time.perf_counter() - t0:.0f}s)", flush=True)
        assert out is not None
        return out[:, 0] if out.shape[1] == 1 else out

    def fidelity_guarded(self, artifacts: Artifacts, X: np.ndarray, tag: str = "fidelity") -> tuple[np.ndarray | None, StepResult]:
        """Quantized outputs for the rows of X, computed in a guarded subprocess (memory limit and timeout apply).

        Returns (outputs, step result); outputs is None if the step failed. Shape (n,) for one output, else (n, n_outputs).
        """
        tmp = artifacts.directory / f"{tag}_tmp"
        tmp.mkdir(exist_ok=True)
        inputs_npy, out_npy = tmp / "inputs.npy", tmp / "outputs.npy"
        np.save(inputs_npy, np.asarray(X, dtype=np.float32))
        out_npy.unlink(missing_ok=True)
        res = self._run_step("fidelity", {
            "paths": {k: str(v) for k, v in artifacts.paths.items()},
            "inputs_npy": str(inputs_npy), "out_npy": str(out_npy), "tmp_dir": str(tmp / "work"),
        }, tag=tag)
        if not res.ok or not out_npy.exists():
            return None, res
        out = np.load(out_npy)
        return (out[:, 0] if out.shape[1] == 1 else out), res
