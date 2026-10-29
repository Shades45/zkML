#!/usr/bin/env python3
"""Record the experiment environment to results/environment.json.

Standard library only, so it runs inside any virtual environment.
Call record_environment() at the start of every experiment, or run it as a script:

    python experiments/record_environment.py --framework ezkl=<version> --note "phase 0"

It never installs or changes anything; it only reads.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import platform
import re
import subprocess
import sys
from importlib import metadata
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = REPO_ROOT / "results" / "environment.json"
TOOLS = ["git", "rustup", "rustc", "cargo", "uv", "cmake", "gcc", "make"]


def run(cmd: list[str], timeout: int = 20) -> dict[str, Any]:
    """Run a command and return its output, or the error if it cannot run."""
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
        return {"returncode": p.returncode, "stdout": p.stdout.strip(), "stderr": p.stderr.strip()}
    except (FileNotFoundError, subprocess.TimeoutExpired) as exc:
        return {"error": repr(exc)}


def read(path: str) -> str | None:
    """Read a small text file (sysfs/procfs); None if missing or unreadable."""
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def first_line(result: dict[str, Any]) -> str | None:
    text = result.get("stdout") or result.get("stderr") or result.get("error")
    return text.splitlines()[0] if text else None


def os_info() -> dict[str, Any]:
    info: dict[str, Any] = {"kernel": platform.release(), "machine": platform.machine()}
    text = read("/etc/os-release") or ""
    for key in ("PRETTY_NAME", "VERSION_ID"):
        m = re.search(rf'^{key}="?([^"\n]+)"?', text, re.M)
        info[key.lower()] = m.group(1) if m else None
    return info


def cpu_info() -> dict[str, Any]:
    lscpu = run(["lscpu"]).get("stdout", "")
    model = re.search(r"Model name:\s*(.+)", lscpu)
    threads = re.search(r"^CPU\(s\):\s*(\d+)", lscpu, re.M)
    freqs = []
    for p in Path("/sys/devices/system/cpu").glob("cpu[0-9]*/cpufreq/scaling_cur_freq"):
        val = read(str(p))
        if val and val.isdigit():
            freqs.append(int(val) / 1000)
    return {
        "model": model.group(1).strip() if model else None,
        "threads": int(threads.group(1)) if threads else None,
        "mean_cur_mhz": round(sum(freqs) / len(freqs), 1) if freqs else None,
        "package_temp_c": package_temp_c(),
    }


def package_temp_c() -> float | None:
    for hw in Path("/sys/class/hwmon").glob("hwmon*"):
        if read(str(hw / "name")) == "coretemp":
            raw = read(str(hw / "temp1_input"))
            if raw and raw.lstrip("-").isdigit():
                return int(raw) / 1000
    return None


def memory_info() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for line in (read("/proc/meminfo") or "").splitlines():
        m = re.match(r"(MemTotal|MemAvailable|SwapTotal|SwapFree):\s+(\d+) kB", line)
        if m:
            out[m.group(1) + "_mb"] = round(int(m.group(2)) / 1024)
    return out


def gpu_info() -> dict[str, Any]:
    q = run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"])
    header = run(["nvidia-smi"]).get("stdout", "")
    cuda = re.search(r"CUDA Version:\s*([\d.]+)", header)
    return {"query": q.get("stdout") or q.get("error"), "driver_max_cuda": cuda.group(1) if cuda else None}


def power_info() -> dict[str, Any]:
    ac = None
    for p in Path("/sys/class/power_supply").glob("*"):
        if read(str(p / "type")) == "Mains":
            ac = read(str(p / "online"))
    return {
        "cpu_governor": read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"),
        "intel_pstate_status": read("/sys/devices/system/cpu/intel_pstate/status"),
        "intel_pstate_no_turbo": read("/sys/devices/system/cpu/intel_pstate/no_turbo"),
        "platform_profile": read("/sys/firmware/acpi/platform_profile"),
        "ac_online": ac,
    }


def git_info() -> dict[str, Any]:
    head = run(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"])
    dirty = run(["git", "-C", str(REPO_ROOT), "status", "--porcelain"])
    return {
        "commit": head.get("stdout") or None,
        "dirty": bool(dirty.get("stdout")) if "stdout" in dirty else None,
    }


def python_info() -> dict[str, Any]:
    pkgs = {d.metadata["Name"]: d.version for d in metadata.distributions() if d.metadata["Name"]}
    return {
        "executable": sys.executable,
        "version": platform.python_version(),
        "prefix": sys.prefix,
        "packages": dict(sorted(pkgs.items(), key=lambda kv: kv[0].lower())),
    }


def record_environment(
    out_path: Path | str = DEFAULT_OUT,
    frameworks: dict[str, str] | None = None,
    note: str = "",
) -> dict[str, Any]:
    """Collect the environment, write it to out_path, and return it."""
    env = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "note": note,
        "os": os_info(),
        "cpu": cpu_info(),
        "memory": memory_info(),
        "gpu": gpu_info(),
        "power": power_info(),
        "tools": {t: first_line(run([t, "--version"])) for t in TOOLS},
        "python": python_info(),
        "frameworks": frameworks or {},
        "git": git_info(),
    }
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(env, indent=2) + "\n")
    return env


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(DEFAULT_OUT), help="output JSON path")
    ap.add_argument("--framework", action="append", default=[], metavar="NAME=VERSION",
                    help="framework and its pinned version/commit (repeatable)")
    ap.add_argument("--note", default="", help="free-text note stored in the file")
    args = ap.parse_args()
    fw = dict(item.split("=", 1) for item in args.framework if "=" in item)
    record_environment(args.out, fw, args.note)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
