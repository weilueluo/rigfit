"""ComfyUI custom node pack for RigFit."""

from __future__ import annotations

if __package__:
    from .nodes import (
        NODE_CLASS_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS,
        RigFitAssembleNeural,
        RigFitFitCPU,
        RigFitScanMeshFolder,
    )
else:
    import importlib.util
    from pathlib import Path

    _spec = importlib.util.spec_from_file_location(
        "_rigfit_comfyui_nodes",
        Path(__file__).resolve().with_name("nodes.py"),
    )
    assert _spec is not None and _spec.loader is not None
    _nodes = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_nodes)

    NODE_CLASS_MAPPINGS = _nodes.NODE_CLASS_MAPPINGS
    NODE_DISPLAY_NAME_MAPPINGS = _nodes.NODE_DISPLAY_NAME_MAPPINGS
    RigFitAssembleNeural = _nodes.RigFitAssembleNeural
    RigFitFitCPU = _nodes.RigFitFitCPU
    RigFitScanMeshFolder = _nodes.RigFitScanMeshFolder

__version__ = "0.1.0"

__all__ = [
    "NODE_CLASS_MAPPINGS",
    "NODE_DISPLAY_NAME_MAPPINGS",
    "RigFitAssembleNeural",
    "RigFitFitCPU",
    "RigFitScanMeshFolder",
    "__version__",
]
