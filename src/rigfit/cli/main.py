"""Command-line assembly, inspection, plugin discovery and pose QA."""

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from rigfit.pipeline import FitConfig, RigFitPipeline

__all__ = ["main"]


def _parser():
    parser = argparse.ArgumentParser(prog="rigfit", description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    run = subs.add_parser("fit", help="fit a JSON or YAML assembly")
    run.add_argument("manifest", type=Path)
    run.add_argument("-o", "--output", type=Path, required=True)
    run.add_argument("--reference-output", type=Path)
    run.add_argument("--report", type=Path)
    for key in ("preset", "placement", "contact", "weights", "culling", "vision", "codec"):
        run.add_argument("--" + key, metavar="PLUGIN")
    for key, typ in (
        ("gap-ratio", float),
        ("cull-distance-ratio", float),
        ("harmonize-ratio", float),
        ("contact-iterations", int),
        ("influences", int),
        ("sweep-degrees", float),
    ):
        run.add_argument("--" + key, type=typ)
    run.add_argument("--no-qa", action="store_true")
    see = subs.add_parser("inspect", help="list geometry, materials and joints")
    see.add_argument("asset", type=Path)
    qa = subs.add_parser("qa", help="measure the rest and sampled poses")
    qa.add_argument("asset", type=Path)
    qa.add_argument("--reference", type=Path)
    qa.add_argument("--report", type=Path)
    qa.add_argument("--sweep-degrees", type=float, default=20.0)
    subs.add_parser("presets", help="list installed rig adapters")
    plug = subs.add_parser("plugins", help="list installed stage names")
    plug.add_argument("group", nargs="?")
    return parser


def main(argv=None):
    args = _parser().parse_args(argv)
    engine = RigFitPipeline()
    status = 0
    try:
        if args.command == "fit":
            settings = {
                k: v
                for k, v in vars(args).items()
                if k in FitConfig.__dataclass_fields__ and v is not None
            }
            paths = [
                p.resolve()
                for p in (args.manifest, args.output, args.reference_output, args.report)
                if p
            ]
            if len(set(paths)) != len(paths):
                raise ValueError("manifest, reports and outputs need distinct paths")
            result = engine.fit(
                args.manifest,
                config=FitConfig(**settings, qa=not args.no_qa),
                output=args.output,
                reference_output=args.reference_output,
            )
            data = asdict(result.report)
            status = 0 if result.report.status == "fitted" else 2
        elif args.command == "inspect":
            data = engine.inspect(args.asset)
        elif args.command == "qa":
            engine = RigFitPipeline(FitConfig(sweep_degrees=args.sweep_degrees))
            if args.report and args.report.resolve() in {
                p.resolve() for p in (args.asset, args.reference) if p
            }:
                raise ValueError("report must not overwrite a mesh")
            data = engine.qa(args.asset, reference=args.reference)
        elif args.command == "presets":
            data = engine.registry.names("presets")
        else:
            groups = (args.group,) if args.group else engine.registry.groups
            data = {g: engine.registry.names(g) for g in groups}
        text = json.dumps(data, indent=2, allow_nan=False)
        report = getattr(args, "report", None)
        if report:
            report.parent.mkdir(parents=True, exist_ok=True)
            report.write_text(text + "\n", encoding="utf-8")
        else:
            print(text)
    except (ValueError, TypeError, KeyError, OSError) as exc:
        print(f"rigfit: {exc}", file=sys.stderr)
        return 2
    return status


if __name__ == "__main__":
    raise SystemExit(main())
