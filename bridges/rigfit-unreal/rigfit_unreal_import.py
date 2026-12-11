# SPDX-License-Identifier: Apache-2.0
"""Import a fitted GLB or separated ``assembly.json`` using Unreal Editor's Interchange pipeline."""

import json
from pathlib import Path


def _build_import_task(unreal, source: Path, destination: str, *, replace_existing: bool):
    task = unreal.AssetImportTask()
    for key, value in {
        "filename": str(source),
        "destination_path": destination,
        "automated": True,
        "replace_existing": replace_existing,
        "save": True,
    }.items():
        task.set_editor_property(key, value)
    return task


def import_separated_assembly(manifest_path, destination="/Game/Rigfit", *, replace_existing=False):
    """Import ``base.glb`` and each ``parts/<name>.glb`` listed in ``assembly.json``.

    Returns a dictionary containing imported Content Browser paths alongside each part's
    glTF-space ``SE(3)`` transform and semantic metadata from ``assembly.json``.
    """
    import unreal

    manifest_file = Path(manifest_path).resolve(strict=True)
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or not str(manifest.get("schema_version", "")).startswith("1."):
        raise ValueError(f"Unsupported or malformed RigFit assembly manifest: {manifest_file}")

    root = manifest_file.parent
    base_entry = manifest["base"]
    base_source = (root / base_entry["file"]).resolve(strict=True)
    part_entries = list(manifest.get("parts", []))
    part_sources = [(root / entry["file"]).resolve(strict=True) for entry in part_entries]

    parts_dest = f"{destination.rstrip('/')}/Parts"
    tasks = [_build_import_task(unreal, base_source, destination, replace_existing=replace_existing)]
    tasks.extend(
        _build_import_task(unreal, src, parts_dest, replace_existing=replace_existing)
        for src in part_sources
    )
    unreal.AssetToolsHelpers.get_asset_tools().import_asset_tasks(tasks)

    base_paths = list(tasks[0].get_editor_property("imported_object_paths"))
    if not base_paths:
        raise RuntimeError(
            f"no assets imported for base '{base_source.name}'; check the Interchange glTF pipeline"
        )

    parts_out = []
    for entry, task in zip(part_entries, tasks[1:], strict=True):
        part_paths = list(task.get_editor_property("imported_object_paths"))
        if not part_paths:
            raise RuntimeError(
                f"no assets imported for part '{entry.get('name')}'; check the Interchange glTF pipeline"
            )
        parts_out.append(
            {
                "name": entry.get("name"),
                "file": entry.get("file"),
                "imported_paths": part_paths,
                "position": entry.get("position"),
                "rotation_quat_xyzw": entry.get("rotation_quat_xyzw"),
                "scale": entry.get("scale"),
                "matrix_4x4": entry.get("matrix_4x4"),
                "kinematic_class": entry.get("kinematic_class"),
                "attachment_mode": entry.get("attachment_mode"),
                "deformed": entry.get("deformed"),
                "mirror_of": entry.get("mirror_of"),
                "layer_index": entry.get("layer_index"),
            }
        )

    return {
        "schema_version": manifest["schema_version"],
        "scene": manifest.get("scene"),
        "part_frame": manifest.get("part_frame"),
        "coordinate_system": manifest.get("coordinate_system"),
        "base": {
            "file": base_entry.get("file"),
            "imported_paths": base_paths,
        },
        "parts": parts_out,
    }


def import_assembly(filename, destination="/Game/Rigfit", *, replace_existing=False):
    source = Path(filename).resolve(strict=True)
    if source.suffix.lower() == ".json":
        return import_separated_assembly(source, destination, replace_existing=replace_existing)

    import unreal

    if source.suffix.lower() not in (".gltf", ".glb"):
        raise ValueError("expected a glTF asset or assembly.json manifest")
    task = _build_import_task(unreal, source, destination, replace_existing=replace_existing)
    unreal.AssetToolsHelpers.get_asset_tools().import_asset_tasks([task])
    paths = list(task.get_editor_property("imported_object_paths"))
    if not paths:
        raise RuntimeError("no assets imported; check the Interchange glTF pipeline and Output Log")
    return paths
