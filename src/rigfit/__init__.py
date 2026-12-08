"""Fit parts to rigged and static triangle meshes."""

from typing import TYPE_CHECKING

from .core.types import (
    Animation,
    AssemblySpec,
    Asset,
    ContactReport,
    FitConfig,
    FitReport,
    FitResult,
    Material,
    Mesh,
    PartSpec,
    PlacementResult,
    Skeleton,
    SkinResult,
    SkinWeights,
    Texture,
    Track,
    View,
)

if TYPE_CHECKING:
    from .pipeline import RigFitPipeline as RigFitPipeline
    from .pipeline import fit as fit
    from .ports import Registry as Registry


def __getattr__(name):
    if name in ("RigFitPipeline", "fit"):
        from . import pipeline

        return getattr(pipeline, name)
    if name == "Registry":
        from .ports import Registry

        return Registry
    raise AttributeError(name)


__all__ = [
    "Animation",
    "AssemblySpec",
    "Asset",
    "ContactReport",
    "FitConfig",
    "FitReport",
    "FitResult",
    "Material",
    "Mesh",
    "PartSpec",
    "PlacementResult",
    "Registry",
    "RigFitPipeline",
    "Skeleton",
    "SkinResult",
    "SkinWeights",
    "Texture",
    "Track",
    "View",
    "fit",
]
