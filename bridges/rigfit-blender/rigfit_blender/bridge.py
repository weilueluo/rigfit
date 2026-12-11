# SPDX-License-Identifier: GPL-3.0-or-later
"""Run inside Blender: blender -b scene.blend --python bridge.py -- export base.glb"""

import argparse
import json
import sys
from pathlib import Path


def _gltf_matrix_to_blender(m):
    return (
        (m[0][0], -m[0][2], m[0][1], m[0][3]),
        (-m[2][0], m[2][2], -m[2][1], -m[2][3]),
        (m[1][0], -m[1][2], m[1][1], m[1][3]),
        (0.0, 0.0, 0.0, 1.0),
    )


def import_glb(path):
    import bpy

    return bpy.ops.import_scene.gltf(filepath=str(Path(path).resolve()))


def import_assembly(manifest_path):
    """Import a separated RigFit ``assembly.json`` (base + placed individual part GLBs)."""
    import bpy
    from mathutils import Matrix

    path = Path(manifest_path).resolve()
    data = json.loads(path.read_text(encoding="utf-8"))
    if not str(data.get("schema_version", "")).startswith("1."):
        raise ValueError(f"Unsupported assembly manifest: {path}")

    root_dir = path.parent
    res = import_glb(root_dir / data["base"]["file"])
    if "FINISHED" not in res:
        return res

    for part in data.get("parts", []):
        existing = set(bpy.data.objects)
        res = import_glb(root_dir / part["file"])
        if "FINISHED" not in res:
            return res
        imported = [obj for obj in bpy.data.objects if obj not in existing]
        roots = [obj for obj in imported if obj.parent is None or obj.parent not in imported]
        mat_b = Matrix(_gltf_matrix_to_blender(part["matrix_4x4"]))
        for root in roots:
            root.matrix_world = mat_b @ root.matrix_world
            root["rigfit_part_name"] = str(part.get("name", root.name))
            root["rigfit_kinematic_class"] = str(part.get("kinematic_class", "rigid"))
            root["rigfit_attachment_mode"] = str(part.get("attachment_mode", "surface_contact"))
            root["rigfit_deformed"] = bool(part.get("deformed", False))
            root["rigfit_layer_index"] = int(part.get("layer_index", 0))
            if part.get("mirror_of"):
                root["rigfit_mirror_of"] = str(part["mirror_of"])
        if len(roots) == 1 and part.get("name"):
            roots[0].name = str(part["name"])
    return {"FINISHED"}


def export_glb(path, *, selected=False):
    import bpy

    return bpy.ops.export_scene.gltf(
        filepath=str(Path(path).resolve()),
        export_format="GLB",
        use_selection=selected,
        export_skins=True,
        export_animations=True,
    )


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    subs.add_parser("import").add_argument("glb")
    subs.add_parser("import-assembly").add_argument("manifest")
    exp = subs.add_parser("export")
    exp.add_argument("glb")
    exp.add_argument("--selected", action="store_true")
    args = parser.parse_args(argv)
    if args.action == "import":
        target = Path(args.glb)
        result = import_assembly(target) if target.suffix.lower() == ".json" else import_glb(target)
    elif args.action == "import-assembly":
        result = import_assembly(args.manifest)
    else:
        result = export_glb(args.glb, selected=args.selected)
    if "FINISHED" not in result:
        raise RuntimeError(f"Blender {args.action}: {result}")


if __name__ == "__main__":
    main(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else sys.argv[1:])
