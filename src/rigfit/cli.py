"""Command-line interface for RigFit."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from rigfit import __version__
from rigfit.codecs import GltfCodec, StaticMeshCodec
from rigfit.pipeline.export import VALID_OUTPUT_MODES, VALID_PART_FRAMES


def _cmd_assemble(args: argparse.Namespace) -> int:
    from rigfit.pipeline.common import NvDiffRenderer
    from rigfit.pipeline.dino import TorchDinoExtractor
    from rigfit.pipeline.pipeline import assemble_scene

    ext = TorchDinoExtractor(device=args.device)
    ren = NvDiffRenderer(device=args.device)
    results = []
    for scene_dir in args.scene_dirs:
        out_dir = args.out / scene_dir.name
        results.append(
            assemble_scene(
                scene_dir,
                out_dir,
                extractor=ext,
                ren=ren,
                device=args.device,
                run_critic=args.critic,
                output_mode=args.output_mode,
                part_frame=args.part_frame,
            )
        )

    print("\n==================== RIGFIT SUMMARY ====================")
    for res in results:
        print(
            f"  {res['pair']:30s} | cross: {res['crossings_before']:6d} -> {res['crossings_after']:5d} "
            f"| mode: {res.get('output_mode', 'assembled'):9s} | time: {res['total_s']:5.1f}s"
        )
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    path = Path(args.mesh)
    if not path.is_file():
        raise FileNotFoundError(f"Asset not found: {path}")
    if path.suffix.lower() == ".json":
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict) or "parts" not in manifest or "base" not in manifest:
            raise ValueError(f"Not a RigFit assembly manifest: {path}")
        root = path.parent
        base_entry = manifest["base"]
        base_file = root / base_entry["file"]
        summary = {
            "file": str(path),
            "schema_version": manifest.get("schema_version"),
            "scene": manifest.get("scene"),
            "part_frame": manifest.get("part_frame"),
            "coordinate_system": manifest.get("coordinate_system"),
            "base": {
                "file": base_entry.get("file"),
                "exists": base_file.is_file(),
                "skinned": base_entry.get("skinned"),
                "joints": base_entry.get("joints"),
                "animations": base_entry.get("animations", []),
            },
            "parts": [
                {
                    "name": p.get("name"),
                    "file": p.get("file"),
                    "exists": (root / p["file"]).is_file(),
                    "kinematic_class": p.get("kinematic_class"),
                    "attachment_mode": p.get("attachment_mode"),
                    "deformed": p.get("deformed"),
                    "mirror_of": p.get("mirror_of"),
                    "layer_index": p.get("layer_index"),
                    "position": p.get("position"),
                    "rotation_quat_xyzw": p.get("rotation_quat_xyzw"),
                }
                for p in manifest.get("parts", [])
            ],
        }
        print(json.dumps(summary, indent=2))
        return 0

    codec = GltfCodec() if path.suffix.lower() in (".glb", ".gltf") else StaticMeshCodec()
    asset = codec.read(path)
    summary = {
        "file": str(path),
        "meshes": [
            {
                "name": m.name,
                "vertices": int(len(m.vertices)),
                "faces": int(len(m.faces)),
                "skinned": m.skin is not None,
                "materials": len(m.materials),
            }
            for m in asset.meshes
        ],
        "joints": len(asset.skeleton.names) if asset.skeleton is not None else 0,
        "animations": [a.name for a in asset.animations],
    }
    print(json.dumps(summary, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rigfit",
        description="Concept-guided multi-part 3D assembly and contact fitting.",
    )
    parser.add_argument("--version", action="version", version=f"rigfit {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_asm = sub.add_parser(
        "assemble",
        help="Assemble unplaced 3D part meshes onto a base mesh from concept turnaround views.",
    )
    p_asm.add_argument(
        "scene_dirs",
        nargs="+",
        type=Path,
        help="One or more scene directories containing meta.json, base.glb, views/, and parts_raw/.",
    )
    p_asm.add_argument(
        "--out",
        type=Path,
        default=Path("rigfit_out"),
        help="Output root directory (each scene writes to <out>/<scene_name>/).",
    )
    p_asm.add_argument(
        "--output-mode",
        choices=VALID_OUTPUT_MODES,
        default="assembled",
        help=(
            "Output format: 'assembled' writes one merged GLB (default), "
            "'parts' writes base.glb + parts/<name>.glb + assembly.json, "
            "'both' writes both."
        ),
    )
    p_asm.add_argument(
        "--part-frame",
        choices=VALID_PART_FRAMES,
        default="local",
        help=(
            "Vertex frame for separated part GLBs when --output-mode is 'parts' or 'both': "
            "'local' centers each part at its own origin and stores SE(3) placement in assembly.json (default), "
            "'world' bakes final world pose into vertices and writes identity transforms."
        ),
    )
    p_asm.add_argument(
        "--critic",
        action="store_true",
        help="Run optional Stage 6 VLM visual critique after assembly (off by default).",
    )
    p_asm.add_argument(
        "--device",
        default="cuda",
        help="PyTorch/Warp compute device (default: cuda).",
    )
    p_asm.set_defaults(func=_cmd_assemble)

    p_ins = sub.add_parser(
        "inspect",
        help="Print mesh, material, and rig summary for a GLB/OBJ asset or a RigFit assembly.json manifest.",
    )
    p_ins.add_argument(
        "mesh",
        type=Path,
        help="Path to a .glb, .gltf, .obj, .ply, .stl, or assembly.json file.",
    )
    p_ins.set_defaults(func=_cmd_inspect)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
