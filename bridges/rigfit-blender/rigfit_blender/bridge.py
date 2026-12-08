# SPDX-License-Identifier: GPL-3.0-or-later
"""Run inside Blender: blender -b scene.blend --python bridge.py -- export base.glb"""

import argparse
import json
import os
import sys
from pathlib import Path


def import_glb(path):
    import bpy

    return bpy.ops.import_scene.gltf(filepath=str(Path(path).resolve()))


def export_glb(path, *, selected=False):
    import bpy

    return bpy.ops.export_scene.gltf(
        filepath=str(Path(path).resolve()),
        export_format="GLB",
        use_selection=selected,
        export_skins=True,
        export_animations=True,
    )


def write_spec(path, base, parts, preset):
    output = Path(path).resolve()

    def relative(source):
        return os.path.relpath(Path(source).resolve(), output.parent)

    spec = {
        "version": 1,
        "base": relative(base),
        "preset": preset,
        "parts": [{"name": Path(p).stem, "mesh": relative(p)} for p in parts],
    }
    output.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    subs.add_parser("import").add_argument("glb")
    exp = subs.add_parser("export")
    exp.add_argument("glb")
    exp.add_argument("--selected", action="store_true")
    spec = subs.add_parser("spec")
    spec.add_argument("output")
    spec.add_argument("base")
    spec.add_argument("parts", nargs="*")
    spec.add_argument("--preset", default="generic")
    args = parser.parse_args(argv)
    if args.action == "import":
        result = import_glb(args.glb)
    elif args.action == "export":
        result = export_glb(args.glb, selected=args.selected)
    else:
        write_spec(args.output, args.base, args.parts, args.preset)
        return
    if "FINISHED" not in result:
        raise RuntimeError(f"Blender {args.action}: {result}")


if __name__ == "__main__":
    main(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else sys.argv[1:])
