#!/usr/bin/env python3
"""Run a command under a hard memory limit and record how it behaved.

What it does
  * Starts the command inside a systemd user scope with MemoryMax and MemorySwapMax=0,
    so a run that needs too much RAM is killed instead of pushing the laptop into swap.
  * Samples peak RSS (sum over the process tree), swap use, CPU package temperature,
    CPU frequency and AC power while the command runs.
  * Marks the run INVALID if swap grew, the command failed or was killed, the
    CPU looks throttled, or the laptop ran on battery at any sample (battery runs were
    observed to be about 1.5x slower, see lab_notebook 2026-11-04).

Usage
    python experiments/guard.py --selftest
    python experiments/guard.py --mem-gb 20 --log results/guard_log.jsonl -- <command> [args...]
    add --allow-battery to measure without the AC-power rule

Notes
  * Peak RSS is the sum of RSS over the process tree. Shared pages can be counted more
    than once, so treat it as an upper-bound estimate.
  * Needs psutil (installed in the ML environment). Reads only; changes no system files.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import psutil

MB = 1024 * 1024


def _tree_rss_mb(proc: psutil.Process) -> float:
    """Sum RSS (MB) over a process and all its children."""
    try:
        procs = [proc] + proc.children(recursive=True)
    except psutil.Error:
        return 0.0
    total = 0
    for p in procs:
        try:
            total += p.memory_info().rss
        except psutil.Error:
            pass
    return total / MB


def _cpu_package_temp_c() -> float | None:
    """CPU package temperature in Celsius, or None if unavailable."""
    try:
        temps = psutil.sensors_temperatures()
    except (AttributeError, OSError):
        return None
    for entry in temps.get("coretemp", []):
        if entry.label.startswith("Package"):
            return float(entry.current)
    return None


def _cpu_freq_mhz() -> float | None:
    try:
        freq = psutil.cpu_freq()
    except (AttributeError, OSError, NotImplementedError):
        return None
    return float(freq.current) if freq else None


def _swap_used_mb() -> float:
    return psutil.swap_memory().used / MB


POWER_SUPPLY_DIR = Path("/sys/class/power_supply")


def ac_online() -> bool | None:
    """True on AC power, False on battery, None if the machine reports no mains supply.

    Same source as record_environment.power_info: a power supply whose `type` is "Mains", field `online`.
    """
    found = None
    for p in sorted(POWER_SUPPLY_DIR.glob("*")):
        try:
            if (p / "type").read_text().strip() != "Mains":
                continue
            online = (p / "online").read_text().strip() == "1"
        except OSError:
            continue
        found = online or bool(found)   # any online mains supply counts as AC
    return found


def power_label(state: bool | None) -> str:
    return {True: "AC", False: "battery", None: "unknown"}[state]


def build_command(cmd: list[str], mem_gb: float, use_systemd: bool) -> list[str]:
    """Wrap cmd in a systemd user scope with memory limits (or return it unchanged)."""
    if not use_systemd:
        return list(cmd)
    if shutil.which("systemd-run") is None:
        raise RuntimeError("systemd-run not found; use --no-systemd (no memory limit will be enforced).")
    return [
        "systemd-run", "--user", "--scope", "--quiet",
        f"--property=MemoryMax={int(mem_gb * 1024)}M",
        "--property=MemorySwapMax=0",
        "--", *cmd,
    ]


def _kill_tree(proc: subprocess.Popen, ps: psutil.Process) -> None:
    """Kill a process and all its children (used for timeouts)."""
    try:
        victims = ps.children(recursive=True) + [ps]
    except psutil.Error:
        victims = [ps]
    for p in victims:
        try:
            p.kill()
        except psutil.Error:
            pass
    try:
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        pass


def run_guarded(
    cmd: list[str],
    mem_gb: float = 20.0,
    use_systemd: bool = True,
    interval_s: float = 0.5,
    swap_tolerance_mb: float = 64.0,
    throttle_temp_c: float = 95.0,
    cwd: str | None = None,
    timeout_s: float | None = None,
    require_ac: bool = True,
) -> dict[str, Any]:
    """Run cmd and return a dict of measurements plus a validity verdict.

    require_ac: a run during which any power sample shows battery is INVALID (timings not comparable).
    A machine without a mains supply entry (power "unknown") is not marked invalid by this rule.
    """
    full = build_command(cmd, mem_gb, use_systemd)
    swap_before = _swap_used_mb()
    temp_start = _cpu_package_temp_c()
    power_start = ac_online()
    power_samples = [power_start]

    peak_rss = 0.0
    swap_max = swap_before
    temp_max = temp_start
    freqs: list[float] = []

    t0 = time.monotonic()
    proc = subprocess.Popen(full, cwd=cwd)
    ps = psutil.Process(proc.pid)
    timed_out = False
    while proc.poll() is None:
        if timeout_s is not None and time.monotonic() - t0 > timeout_s:
            timed_out = True
            _kill_tree(proc, ps)
            break
        peak_rss = max(peak_rss, _tree_rss_mb(ps))
        swap_max = max(swap_max, _swap_used_mb())
        t = _cpu_package_temp_c()
        if t is not None:
            temp_max = t if temp_max is None else max(temp_max, t)
        f = _cpu_freq_mhz()
        if f is not None:
            freqs.append(f)
        power_samples.append(ac_online())
        time.sleep(interval_s)
    wall_s = time.monotonic() - t0
    rc = proc.returncode
    power_samples.append(ac_online())
    battery_seen = any(s is False for s in power_samples)

    swap_increase = swap_max - swap_before
    killed = rc in (-9, 137) and not timed_out
    throttled = temp_max is not None and temp_max >= throttle_temp_c

    reasons: list[str] = []
    if timed_out:
        reasons.append(f"timeout after {timeout_s:.0f} s (process killed)")
    if rc != 0:
        reasons.append(f"nonzero exit code {rc}")
    if killed:
        reasons.append("killed with SIGKILL (memory limit or OOM suspected)")
    if swap_increase > swap_tolerance_mb:
        reasons.append(f"swap grew by {swap_increase:.0f} MB")
    if throttled:
        reasons.append(f"CPU package temperature reached {temp_max:.0f} C (throttling suspected)")
    if require_ac and battery_seen:
        reasons.append("ran on battery power (timings not comparable with AC runs)")

    return {
        "cmd": cmd,
        "mem_limit_gb": mem_gb if use_systemd else None,
        "limit_enforced": use_systemd,
        "returncode": rc,
        "wall_s": round(wall_s, 3),
        "peak_rss_mb": round(peak_rss, 1),
        "swap_before_mb": round(swap_before, 1),
        "swap_max_mb": round(swap_max, 1),
        "swap_increase_mb": round(swap_increase, 1),
        "cpu_temp_start_c": temp_start,
        "cpu_temp_max_c": temp_max,
        "cpu_freq_mean_mhz": round(sum(freqs) / len(freqs), 1) if freqs else None,
        "cpu_freq_min_mhz": round(min(freqs), 1) if freqs else None,
        "timed_out": timed_out,
        "killed_suspected": killed,
        "throttle_suspected": throttled,
        "power_start": power_label(power_start),
        "battery_seen": battery_seen,
        "ac_required": require_ac,
        "valid": not reasons,
        "invalid_reasons": reasons,
    }


_HOG = (
    "import time\n"
    "chunks = []\n"
    "for _ in range({n}):\n"
    "    chunks.append(bytearray(b'\\x01') * (100 * 1024 * 1024))\n"
    "    time.sleep(0.2)\n"
)


def selftest() -> tuple[bool, list[str]]:
    """Check that the memory limit really is enforced on this machine."""
    lines: list[str] = []
    ok = True

    # The self-test checks the memory limit only, so the AC-power rule is switched off here.
    small = run_guarded([sys.executable, "-c", _HOG.format(n=2)], mem_gb=2.0, require_ac=False)
    passed = small["returncode"] == 0 and small["valid"]
    lines.append(f"[{'PASS' if passed else 'FAIL'}] normal run under a 2 GB limit "
                 f"(rc={small['returncode']}, peak_rss={small['peak_rss_mb']} MB, valid={small['valid']})")
    ok &= passed

    # Only a SIGKILL (-9 or 137) counts as "stopped by the limit". Any other non-zero exit
    # (for example systemd-run failing to start the scope) is a FAIL, not a pass.
    hog = run_guarded([sys.executable, "-c", _HOG.format(n=15)], mem_gb=0.5, require_ac=False)
    passed = hog["killed_suspected"] and hog["peak_rss_mb"] < 900 and hog["swap_increase_mb"] <= 64
    lines.append(f"[{'PASS' if passed else 'FAIL'}] 1.5 GB allocation under a 0.5 GB limit is killed "
                 f"(rc={hog['returncode']}, peak_rss={hog['peak_rss_mb']} MB, "
                 f"swap_increase={hog['swap_increase_mb']} MB)")
    ok &= passed
    return ok, lines


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mem-gb", type=float, default=20.0, help="hard memory limit in GiB (default 20)")
    ap.add_argument("--no-systemd", action="store_true", help="measure only; NO memory limit is enforced")
    ap.add_argument("--log", help="append the result as one JSON line to this file")
    ap.add_argument("--selftest", action="store_true", help="verify the memory limit works on this machine")
    ap.add_argument("--allow-battery", action="store_true", help="do not mark a run on battery power as invalid")
    ap.add_argument("cmd", nargs=argparse.REMAINDER, help="command to run, after --")
    args = ap.parse_args()

    if args.selftest:
        ok, lines = selftest()
        print("\n".join(lines))
        print("SELFTEST", "PASSED" if ok else "FAILED")
        return 0 if ok else 1

    cmd = args.cmd[1:] if args.cmd and args.cmd[0] == "--" else args.cmd
    if not cmd:
        ap.error("no command given (put it after --)")
    result = run_guarded(cmd, mem_gb=args.mem_gb, use_systemd=not args.no_systemd, require_ac=not args.allow_battery)
    print(json.dumps(result, indent=2))
    if args.log:
        Path(args.log).parent.mkdir(parents=True, exist_ok=True)
        with open(args.log, "a") as fh:
            fh.write(json.dumps(result) + "\n")
    return 0 if result["valid"] else 2


if __name__ == "__main__":
    sys.exit(main())
