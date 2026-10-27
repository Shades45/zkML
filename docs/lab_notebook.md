# Lab notebook

## 2026-10-27: Phase 0
- Ubuntu 26.04.1 LTS, kernel 7.0.0-38, i7-14650HX, RTX 5070 Laptop (8 GB), driver 595.99.02
- Installed: rustup 1.29.2, rustc 1.99.1, cargo 1.99.1, uv 0.13.5, Python 3.12.15 (uv-managed)
- Power state at start: governor powersave (intel_pstate active), turbo enabled, platform profile balanced
- System Python is 3.14.4; not used for experiments

## 2026-10-27: Phase 0 verification
- ML env (.venv-ml, Python 3.12): torch 2.14.1+cu132, built for CUDA 13.2; GPU capability (12, 0), sm_120 in arch list; 2048x2048 matmul OK
- Memory guard self-test: PASS (limit-enforced kill rc=-9 at ~445 MB under a 0.5 GB limit, no swap growth); pytest 5 passed
