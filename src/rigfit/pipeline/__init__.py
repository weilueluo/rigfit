"""Concept-guided GPU multi-view 3D assembly and contact fitting pipeline."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .common import NvDiffRenderer as NvDiffRenderer
    from .dino import TorchDinoExtractor as TorchDinoExtractor
    from .pipeline import assemble_scene as assemble_scene
    from .pipeline import solve_stages3_4_with_quality_gate as solve_stages3_4_with_quality_gate


def __getattr__(name: str):
    if name in ("assemble_scene", "solve_stages3_4_with_quality_gate"):
        from . import pipeline as _pipeline

        return getattr(_pipeline, name)
    if name == "TorchDinoExtractor":
        from .dino import TorchDinoExtractor

        return TorchDinoExtractor
    if name == "NvDiffRenderer":
        from .common import NvDiffRenderer

        return NvDiffRenderer
    raise AttributeError(f"module 'rigfit.pipeline' has no attribute {name!r}")


__all__ = [
    "NvDiffRenderer",
    "TorchDinoExtractor",
    "assemble_scene",
    "solve_stages3_4_with_quality_gate",
]
