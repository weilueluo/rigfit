"""Implement these methods to replace one operation without subclassing."""

from collections.abc import Sequence
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np

from rigfit.core.types import (
    AssemblySpec,
    Asset,
    ContactReport,
    CullResult,
    FitConfig,
    Mesh,
    PartSpec,
    PlacementResult,
    Skeleton,
    SkinResult,
    StageContext,
    Target,
    VisionResult,
)

__all__ = [
    "ContactSolver",
    "CullingSolver",
    "MeshCodec",
    "PlacementSolver",
    "RigAdapter",
    "VisionProvider",
    "WeightTransferSolver",
]


@runtime_checkable
class MeshCodec(Protocol):
    extensions: tuple[str, ...]

    def read(self, path: Path) -> Asset: ...

    def write(self, path: Path, asset: Asset) -> None: ...


@runtime_checkable
class RigAdapter(Protocol):
    def target(
        self,
        assembly: AssemblySpec,
        part: PartSpec,
        body: Mesh,
        skeleton: Skeleton | None,
        palette: np.ndarray | None,
    ) -> Target: ...


@runtime_checkable
class VisionProvider(Protocol):
    def observe(self, context: StageContext, part: PartSpec) -> VisionResult: ...


@runtime_checkable
class PlacementSolver(Protocol):
    def place(
        self, context: StageContext, part: PartSpec, mesh: Mesh, observations: VisionResult
    ) -> PlacementResult: ...


@runtime_checkable
class ContactSolver(Protocol):
    def solve(
        self, context: StageContext, part: PartSpec, placement: PlacementResult
    ) -> ContactReport: ...


@runtime_checkable
class WeightTransferSolver(Protocol):
    def transfer(
        self,
        context: StageContext,
        part: PartSpec,
        placement: PlacementResult,
        contact: ContactReport,
    ) -> SkinResult: ...


@runtime_checkable
class CullingSolver(Protocol):
    def cull(
        self,
        body: Mesh,
        parts: Sequence[Mesh],
        palettes: Sequence[np.ndarray | None],
        config: FitConfig,
    ) -> CullResult: ...
