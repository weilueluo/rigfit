"""RigFit: Concept-guided multi-part 3D assembly and contact fitting."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .codecs import GltfCodec, StaticMeshCodec
from .core.types import (
    Animation,
    Asset,
    Material,
    Mesh,
    Skeleton,
    SkinWeights,
    Texture,
    Track,
)

__version__ = "0.2.0"

if TYPE_CHECKING:
    from .pipeline.common import NvDiffRenderer as NvDiffRenderer
    from .pipeline.dino import TorchDinoExtractor as TorchDinoExtractor
    from .pipeline.export import PartExportInfo as PartExportInfo
    from .pipeline.export import export_assembled_glb as export_assembled_glb
    from .pipeline.export import export_separated_parts as export_separated_parts
    from .pipeline.export import load_separated_assembly as load_separated_assembly
    from .pipeline.pipeline import assemble_scene as assemble_scene


def __getattr__(name: str):
    if name == "assemble_scene":
        from .pipeline.pipeline import assemble_scene

        return assemble_scene
    if name in (
        "PartExportInfo",
        "export_assembled_glb",
        "export_separated_parts",
        "load_separated_assembly",
    ):
        from .pipeline import export as _export

        return getattr(_export, name)
    if name == "TorchDinoExtractor":
        from .pipeline.dino import TorchDinoExtractor

        return TorchDinoExtractor
    if name == "NvDiffRenderer":
        from .pipeline.common import NvDiffRenderer

        return NvDiffRenderer
    raise AttributeError(f"module 'rigfit' has no attribute {name!r}")


__all__ = [
    "Animation",
    "Asset",
    "GltfCodec",
    "Material",
    "Mesh",
    "NvDiffRenderer",
    "PartExportInfo",
    "Skeleton",
    "SkinWeights",
    "StaticMeshCodec",
    "Texture",
    "TorchDinoExtractor",
    "Track",
    "__version__",
    "assemble_scene",
    "export_assembled_glb",
    "export_separated_parts",
    "load_separated_assembly",
]
