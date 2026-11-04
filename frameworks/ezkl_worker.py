#!/usr/bin/env python3
"""EZKL worker: runs ONE step in its own process so the memory guard can measure it.

    python frameworks/ezkl_worker.py <setup|prove|verify> <args.json>

Pinned version: ezkl 23.0.5 (Python bindings). Function names and signatures below were read from
the installed package and the official docs; see frameworks/ezkl/INSTALL.md.
The result is written as JSON to args["result_path"]. Any exception is recorded and exits non-zero.
"""
from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import shutil
import sys
import time
import traceback
from importlib import metadata
from pathlib import Path
from typing import Any


def _call(fn, *args, **kwargs) -> Any:
    """Call an EZKL function that may be synchronous or asynchronous.

    In ezkl 23.0.5, get_srs is asynchronous: calling it outside a running event loop raises
    RuntimeError('no running event loop'). In that case the call is repeated inside a loop and awaited.
    Other RuntimeErrors are re-raised unchanged.
    """
    try:
        out = fn(*args, **kwargs)
    except RuntimeError as exc:
        if "event loop" not in str(exc):
            raise

        async def _runner() -> Any:
            res = fn(*args, **kwargs)
            return await res if inspect.isawaitable(res) else res

        return asyncio.run(_runner())
    if inspect.isawaitable(out):
        async def _wait() -> Any:
            return await out
        return asyncio.run(_wait())
    return out


def _timed(label: str, timings: dict[str, float], fn, *args, **kwargs) -> Any:
    t0 = time.perf_counter()
    out = _call(fn, *args, **kwargs)
    timings[label] = time.perf_counter() - t0
    return out


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def check_or_record_srs_hash(hash_file: Path, key: str, digest: str) -> str:
    """First time: record the hash (the SRS host publishes none). Later: fail loudly on any mismatch."""
    known = json.loads(hash_file.read_text()) if hash_file.exists() else {}
    if key in known:
        if known[key] != digest:
            raise RuntimeError(f"SRS HASH MISMATCH for {key}: expected {known[key]}, got {digest}")
        return "verified"
    known[key] = digest
    hash_file.parent.mkdir(parents=True, exist_ok=True)
    hash_file.write_text(json.dumps(known, indent=2, sort_keys=True) + "\n")
    return "recorded"


def estimated_srs_mb(logrows: int) -> float:
    """Rough SRS size in MB: 128 bytes x 2^logrows (observed 4,194,564 bytes for logrows 15; an estimate for other sizes)."""
    return 128 * 2 ** logrows / 1e6


def fetch_srs(download, dest: Path, logrows: int, cache_dir: str | None, hash_file: str | None,
              retries: int = 4, sleep=time.sleep, max_mb: float | None = None) -> dict[str, Any]:
    """Get the SRS for `logrows` into dest: from the local cache if present, otherwise by download with retries.

    download(dest) must write the file (or raise). Every file, cached or fresh, is checked against the recorded
    SHA-256 for this logrows value, so a corrupted cache or a changed download is detected.
    """
    key = f"kzg{logrows}.srs"
    cache = Path(cache_dir) / key if cache_dir else None
    hashes = Path(hash_file) if hash_file else None
    info: dict[str, Any] = {"source": None, "attempts": 0, "hash_check": None}

    if cache is not None and cache.exists():
        shutil.copyfile(cache, dest)
        info["source"] = "cache"
    else:
        if max_mb is not None and estimated_srs_mb(logrows) > max_mb:
            raise RuntimeError(f"SRS for logrows {logrows} is about {estimated_srs_mb(logrows):.0f} MB (estimate: 128 bytes x 2^logrows), "
                               f"above the {max_mb:.0f} MB limit; not downloading")
        last: Exception | None = None
        for attempt in range(1, retries + 1):
            info["attempts"] = attempt
            try:
                download(dest)
                if not dest.exists() or dest.stat().st_size == 0:
                    raise RuntimeError("SRS download produced no file")
                last = None
                break
            except Exception as exc:  # network problems are retried with growing pauses
                last = exc
                dest.unlink(missing_ok=True)
                if attempt < retries:
                    sleep(min(2 ** attempt, 30))
        if last is not None:
            raise RuntimeError(f"SRS download failed after {retries} attempts: {last!r}")
        info["source"] = "download"

    digest = _sha256(dest)
    info["sha256"] = digest
    if hashes is not None:
        try:
            info["hash_check"] = check_or_record_srs_hash(hashes, key, digest)
        except RuntimeError:
            dest.unlink(missing_ok=True)
            if cache is not None:
                cache.unlink(missing_ok=True)   # do not keep a file that failed the check
            raise
    if cache is not None and info["source"] == "download":
        cache.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(dest, cache)
    return info


def _require(cond: Any, what: str) -> None:
    if not cond:
        raise RuntimeError(f"{what} reported failure")


def _rescaled(pretty: dict[str, Any], key: str) -> list[list[float]]:
    """Rescaled values for key; an empty list when the field is absent (for example a private input)."""
    rows = pretty.get(key)
    if not rows:
        return []
    return [[float(v) for v in row] for row in rows]


def _count(value: Any) -> int:
    """Number of values in a nested list/dict structure (None counts as 0)."""
    if value is None:
        return 0
    if isinstance(value, dict):
        return sum(_count(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return sum(_count(v) for v in value)
    return 1


def step_setup(a: dict[str, Any]) -> dict[str, Any]:
    import ezkl

    d = Path(a["out_dir"])
    d.mkdir(parents=True, exist_ok=True)
    p = {k: d / v for k, v in {"settings": "settings.json", "compiled": "model.compiled",
                               "srs": "kzg.srs", "vk": "vk.key", "pk": "pk.key"}.items()}
    ra = ezkl.PyRunArgs()
    for key, val in a["run_args"].items():
        if val is not None:
            setattr(ra, key, val)

    T: dict[str, float] = {}
    if a.get("settings_source"):
        # Reuse another circuit's settings verbatim (no calibration), so only the weights differ (security tests).
        shutil.copyfile(a["settings_source"], p["settings"])
        T["gen_settings"] = 0.0
        T["calibrate_settings"] = 0.0
    else:
        _require(_timed("gen_settings", T, ezkl.gen_settings, a["model"], str(p["settings"]), py_run_args=ra), "gen_settings")
        calib_kwargs: dict[str, Any] = {}
        if a.get("calibration_scales"):
            calib_kwargs["scales"] = list(a["calibration_scales"])   # documented option: scales to try
        _require(_timed("calibrate_settings", T, ezkl.calibrate_settings,
                        a["calibration_data"], a["model"], str(p["settings"]), a["calibration_target"], **calib_kwargs),
                 "calibrate_settings")
    _require(_timed("compile_circuit", T, ezkl.compile_circuit, a["model"], str(p["compiled"]), str(p["settings"])), "compile_circuit")

    run_args = json.loads(p["settings"].read_text())["run_args"]
    srs_info = {}
    if a.get("srs_source") and Path(a["srs_source"]).exists():
        # Reuse one existing SRS file so several circuits provably share the same SRS (security tests).
        shutil.copyfile(a["srs_source"], p["srs"])
        T["srs"] = 0.0
    elif a["srs_mode"] == "download":
        def _download(dest: Path) -> None:
            _call(ezkl.get_srs, settings_path=str(p["settings"]), srs_path=str(dest))

        t_srs = time.perf_counter()
        srs_info = fetch_srs(_download, p["srs"], run_args["logrows"], a.get("srs_cache_dir"), a.get("srs_hash_file"),
                             retries=int(a.get("srs_retries", 4)), max_mb=a.get("srs_max_mb"))
        T["srs"] = time.perf_counter() - t_srs
    elif a["srs_mode"] == "insecure_local":      # TEST ONLY: locally generated SRS is NOT secure
        _timed("srs", T, ezkl.gen_srs, str(p["srs"]), run_args["logrows"])
    else:
        raise ValueError(f"unknown srs_mode {a['srs_mode']!r}")
    _require(p["srs"].exists(), "SRS file creation")

    _require(_timed("setup", T, ezkl.setup, str(p["compiled"]), str(p["vk"]), str(p["pk"]), str(p["srs"])), "setup")

    s = json.loads(p["settings"].read_text())
    return {
        "ok": True,
        "ezkl_version": metadata.version("ezkl"),
        "timings": T,
        "core_seconds": sum(T.values()),
        "paths": {k: str(v) for k, v in p.items()},
        "settings_summary": {
            "run_args": s["run_args"], "num_rows": s["num_rows"], "total_assignments": s["total_assignments"],
            "model_output_scales": s["model_output_scales"], "settings_version": s["version"],
        },
        "sizes": {k: p[k].stat().st_size for k in ("settings", "compiled", "srs", "vk", "pk")},
        "srs_mode": a["srs_mode"],
        "srs_sha256": _sha256(p["srs"]),
        "srs_info": srs_info,
    }


def step_prove(a: dict[str, Any]) -> dict[str, Any]:
    import ezkl

    P = {k: a["paths"][k] for k in ("compiled", "vk", "pk", "srs")}
    T: dict[str, float] = {}
    _timed("gen_witness", T, ezkl.gen_witness, a["input"], P["compiled"], a["witness_path"], P["vk"], P["srs"])
    _timed("prove", T, ezkl.prove, a["witness_path"], P["compiled"], P["pk"], a["proof_path"], P["srs"])
    _require(Path(a["proof_path"]).exists(), "proof file creation")
    witness = json.loads(Path(a["witness_path"]).read_text())
    return {
        "ok": True,
        "timings": T,
        "core_seconds": sum(T.values()),
        "proof_path": a["proof_path"],
        "proof_bytes": Path(a["proof_path"]).stat().st_size,
        "rescaled_outputs": _rescaled(witness["pretty_elements"], "rescaled_outputs"),
        "witness_summary": {k: _count(v) for k, v in witness["pretty_elements"].items()},
    }


def step_verify(a: dict[str, Any]) -> dict[str, Any]:
    import ezkl

    P = a["paths"]
    T: dict[str, float] = {}
    verified, error = False, None
    try:
        verified = bool(_timed("verify", T, ezkl.verify, a["proof_path"], P["settings"], P["vk"], P["srs"]))
    except Exception as exc:  # a rejected or malformed proof may raise; that counts as "not verified"
        error = repr(exc)
        T.setdefault("verify", 0.0)
    out: dict[str, Any] = {"ok": True, "verified": verified, "error": error, "timings": T,
                           "core_seconds": sum(T.values())}
    try:
        proof = json.loads(Path(a["proof_path"]).read_text())
        pub = proof["pretty_public_inputs"]
        out["public_rescaled_inputs"] = _rescaled(pub, "rescaled_inputs")
        out["public_rescaled_outputs"] = _rescaled(pub, "rescaled_outputs")
        out["public_summary"] = {k: _count(v) for k, v in pub.items()}      # what the verifier can read
        out["instance_count"] = _count(proof.get("instances"))
    except Exception as exc:  # reading extras must never turn a verification result into a crash
        out["public_summary_error"] = repr(exc)
    return out


def step_fidelity(a: dict[str, Any]) -> dict[str, Any]:
    """Quantized-circuit outputs for many rows (witness generation only), run under the guard like every other step."""
    import ezkl
    import numpy as np

    P = a["paths"]
    X = np.load(a["inputs_npy"])
    tmp = Path(a["tmp_dir"])
    tmp.mkdir(parents=True, exist_ok=True)
    inp, wit = tmp / "input.json", tmp / "witness.json"
    out = None
    t0 = time.perf_counter()
    for i in range(len(X)):
        inp.write_text(json.dumps({"input_data": [X[i].astype(float).reshape(-1).tolist()]}))
        ezkl.gen_witness(str(inp), P["compiled"], str(wit), P["vk"], P["srs"])
        rescaled = json.loads(wit.read_text())["pretty_elements"].get("rescaled_outputs")
        values = np.array([float(v) for row in rescaled for v in row]) if rescaled else None
        if out is None:
            out = np.full((len(X), len(values) if values is not None else 1), np.nan)
        if values is not None:
            out[i, : len(values)] = values
    np.save(a["out_npy"], out)
    return {"ok": True, "rows": int(len(X)), "core_seconds": time.perf_counter() - t0}


STEPS = {"setup": step_setup, "prove": step_prove, "verify": step_verify, "fidelity": step_fidelity}


def main() -> int:
    if len(sys.argv) != 3 or sys.argv[1] not in STEPS:
        print(__doc__)
        return 2
    args = json.loads(Path(sys.argv[2]).read_text())
    result_path = Path(args["result_path"])
    try:
        result = STEPS[sys.argv[1]](args)
        code = 0
    except Exception as exc:
        result = {"ok": False, "error": repr(exc), "traceback": traceback.format_exc()}
        code = 1
    result_path.write_text(json.dumps(result, indent=2) + "\n")
    return code


if __name__ == "__main__":
    sys.exit(main())
