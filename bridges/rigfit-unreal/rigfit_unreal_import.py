# SPDX-License-Identifier: Apache-2.0
"""Import a fitted GLB using Unreal Editor's configured glTF/Interchange pipeline."""

from pathlib import Path


def import_assembly(filename, destination="/Game/Rigfit", *, replace_existing=False):
    import unreal

    source = Path(filename).resolve(strict=True)
    if source.suffix.lower() not in (".gltf", ".glb"):
        raise ValueError("expected a glTF asset")
    task = unreal.AssetImportTask()
    for key, value in {
        "filename": str(source),
        "destination_path": destination,
        "automated": True,
        "replace_existing": replace_existing,
        "save": True,
    }.items():
        task.set_editor_property(key, value)
    unreal.AssetToolsHelpers.get_asset_tools().import_asset_tasks([task])
    paths = list(task.get_editor_property("imported_object_paths"))
    if not paths:
        raise RuntimeError("no assets imported; check the Interchange glTF pipeline and Output Log")
    return paths
