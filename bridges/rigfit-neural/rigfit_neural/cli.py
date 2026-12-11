"""Command-line interface for rigfit-neural."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="rigfit-neural",
        description="Assemble unplaced 3D part meshes onto a base mesh guided by concept turnaround art.",
    )
    parser.add_argument(
        "scene_dirs",
        nargs="+",
        type=Path,
        help="One or more scene directories containing meta.json, base.glb, views/, and parts_raw/.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("rigfit_neural_out"),
        help="Output root directory (each scene writes to <out>/<scene_name>/).",
    )
    parser.add_argument(
        "--critic",
        action="store_true",
        help="Run optional VLM post-assembly visual critique (off by default).",
    )
    parser.add_argument(
        "--device",
        default="cuda",
        help="PyTorch/Warp compute device (default: cuda).",
    )
    args = parser.parse_args(argv)

    from rigfit_neural.common import NvDiffRenderer
    from rigfit_neural.pipeline import TorchDinoExtractor, assemble_scene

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

    print("\n==================== RIGFIT-NEURAL SUMMARY ====================")
    for res in results:
        print(
            f"  {res['pair']:30s} | cross: {res['crossings_before']:6d} -> {res['crossings_after']:5d} "
            f"| time: {res['total_s']:5.1f}s"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
