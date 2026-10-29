"""Common interface for zkML framework wrappers (EZKL now, a second framework in Phase 6).

Every wrapper exposes the same four operations so that experiments never depend on one framework:

    setup(model_onnx, config)               -> Artifacts
    prove(artifacts, input_path)            -> (proof_path, StepResult)
    verify(artifacts, proof_path, public)   -> (bool, StepResult)
    measure()                               -> dict of the latest cost numbers

Each step runs in its own subprocess under the memory guard (experiments/guard.py), so peak RSS,
swap use, temperature and CPU frequency are measured per step and an over-large job is killed
instead of pushing the laptop into swap.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class StepResult:
    """Outcome of one guarded step (setup, prove or verify)."""
    step: str
    ok: bool                       # the step finished and its own checks passed
    core_seconds: float            # time spent inside the framework calls (no interpreter start-up)
    guard: dict[str, Any]          # output of guard.run_guarded: peak_rss_mb, swap, temperature, valid, ...
    details: dict[str, Any] = field(default_factory=dict)

    @property
    def valid(self) -> bool:
        """True only if the step succeeded AND the guard saw no swap growth, kill or throttling."""
        return self.ok and bool(self.guard.get("valid"))


@dataclass
class Artifacts:
    """Files produced by setup. Keys and proving material are never committed (see .gitignore)."""
    directory: Path
    paths: dict[str, Path]
    setup_result: StepResult
    settings: dict[str, Any]       # framework settings summary (scales, circuit size, ...)


class ZkmlFramework(ABC):
    name: str = "abstract"

    @property
    @abstractmethod
    def version(self) -> str: ...

    @abstractmethod
    def setup(self, model_onnx: str | Path, config: dict[str, Any]) -> Artifacts: ...

    @abstractmethod
    def prove(self, artifacts: Artifacts, input_path: str | Path) -> tuple[Path, StepResult]: ...

    @abstractmethod
    def verify(self, artifacts: Artifacts, proof_path: str | Path,
               public_inputs: Any = None) -> tuple[bool, StepResult]: ...

    @abstractmethod
    def measure(self) -> dict[str, Any]:
        """setup_time, prove_time, verify_time, peak_rss, proof_size, pk_size, vk_size, circuit_size."""
