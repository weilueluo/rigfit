"""Structural stage interfaces and entry-point discovery."""

from .protocols import (
    ContactSolver,
    CullingSolver,
    MeshCodec,
    PlacementSolver,
    RigAdapter,
    VisionProvider,
    WeightTransferSolver,
)
from .registry import Registry

__all__ = [
    "ContactSolver",
    "CullingSolver",
    "MeshCodec",
    "PlacementSolver",
    "Registry",
    "RigAdapter",
    "VisionProvider",
    "WeightTransferSolver",
]
