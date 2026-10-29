# EZKL install notes (pinned)

- Package: `ezkl` 23.0.5 from PyPI (Python bindings; no Python dependencies; wheel works with Python >= 3.7).
- Install (own environment, hash-checked):
  `uv venv --python 3.12 .venv-ezkl && source .venv-ezkl/bin/activate`
  `uv pip install --require-hashes -r frameworks/ezkl/requirements.txt`
  `uv pip install numpy pyyaml psutil onnx onnxruntime pytest`
- API used (names and signatures read from the installed package and https://docs.ezkl.xyz):
  `PyRunArgs`, `gen_settings`, `calibrate_settings`, `compile_circuit`, `get_srs`, `setup`,
  `gen_witness`, `prove`, `verify` (and `gen_srs`, tests only).
- Upstream describes EZKL as unaudited, beta software, and warns that quantized circuit outputs can
  differ slightly from Python outputs. This is exactly what the fidelity measurements quantify.
- SRS: real runs use `get_srs` (downloaded by EZKL). Its origin and hash are logged per run;
  the trusted-setup provenance is UNVERIFIED until confirmed from EZKL's documentation (see docs/security_matrix.md).
  `srs_mode: insecure_local` generates a local SRS and is for tests only; such runs must never be reported.
