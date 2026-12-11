"""Concept-guided GPU multi-view 3D assembly and contact fitting pipeline."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .common import NvDiffRenderer as NvDiffRenderer
    from .dino import TorchDinoExtractor as TorchDinoExtractor
    from .export import PartExportInfo as PartExportInfo
    from .export import export_assembled_glb as export_assembled_glb
    from .export import export_separated_parts as export_separated_parts
    from .export import load_separated_assembly as load_separated_assembly
    from .pipeline import assemble_scene as assemble_scene
    from .pipeline import solve_stages3_4_with_quality_gate as solve_stages3_4_with_quality_gate


def __getattr__(name: str):
    if name in ("assemble_scene", "solve_stages3_4_with_quality_gate"):
        from . import pipeline as _pipeline

        return getattr(_pipeline, name)
    if name in (
        "PartExportInfo",
        "export_assembled_glb",
        "export_separated_parts",
        "load_separated_assembly",
    ):
        from . import export as _export

        return getattr(_export, name)
    if name == "TorchDinoExtractor":
        from .dino import TorchDinoExtractor

        return TorchDinoExtractor
    if name == "NvDiffRenderer":
        from .common import NvDiffRenderer

        return NvDiffRenderer
    raise AttributeError(f"module 'rigfit.pipeline' has no attribute {name!r}")


__all__ = [
    "NvDiffRenderer",
    "PartExportInfo",
    "TorchDinoExtractor",
    "assemble_scene",
    "export_assembled_glb",
    "export_separated_parts",
    "load_separated_assembly",
    "solve_stages3_4_with_quality_gate",
]
