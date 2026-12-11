"""Command-line interface for RigFit."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from rigfit import __version__
from rigfit.codecs import GltfCodec, StaticMeshCodec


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
            )
        )

    print("\n==================== RIGFIT SUMMARY ====================")
    for res in results:
        print(
            f"  {res['pair']:30s} | cross: {res['crossings_before']:6d} -> {res['crossings_after']:5d} "
            f"| time: {res['total_s']:5.1f}s"
        )
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    path = Path(args.mesh)
    if not path.is_file():
        raise FileNotFoundError(f"Asset not found: {path}")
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

    p_ins = sub.add_parser("inspect", help="Print mesh, material, and rig summary for a GLB/OBJ asset.")
    p_ins.add_argument("mesh", type=Path, help="Path to a .glb, .gltf, .obj, .ply, or .stl file.")
    p_ins.set_defaults(func=_cmd_inspect)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
