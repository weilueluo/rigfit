"""Command-line assembly, inspection, plugin discovery and pose QA."""

import argparse
import json
import sys
from dataclasses import asdict
from itertools import chain, combinations, product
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
    run.add_argument("--fit-pose", type=Path, help="JSON array of joint-local 4x4 matrices")
    run.add_argument("--poses", type=Path, help="JSON array of joint-local pose samples")
    run.add_argument("--vision-options", type=Path, help="JSON constructor options for --vision")
    see = subs.add_parser("inspect", help="list geometry, materials and joints")
    see.add_argument("asset", type=Path)
    qa = subs.add_parser("qa", help="measure the rest and sampled poses")
    qa.add_argument("asset", type=Path)
    qa.add_argument("--reference", type=Path)
    qa.add_argument("--report", type=Path)
    qa.add_argument("--poses", type=Path, help="JSON array of joint-local pose samples")
    qa.add_argument("--sweep-degrees", type=float, default=20.0)
    subs.add_parser("presets", help="list installed rig adapters")
    plug = subs.add_parser("plugins", help="list installed stage names")
    plug.add_argument("group", nargs="?")
    return parser


def _check_outputs(inputs, outputs):
    sources = [p.resolve() for p in inputs if p is not None]
    destinations = [p.resolve() for p in outputs if p is not None]
    pairs = chain(combinations(destinations, 2), product(sources, destinations))
    if any(a == b or (a.exists() and b.exists() and a.samefile(b)) for a, b in pairs):
        raise ValueError("input, output and report paths must be distinct")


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
            _check_outputs(
                (args.manifest, args.vision_options, args.poses, args.fit_pose),
                (args.output, args.reference_output, args.report),
            )
            for key in ("fit_pose", "poses"):
                if key in settings:
                    settings[key] = json.loads(settings[key].read_bytes())
            if args.vision_options:
                options = json.loads(args.vision_options.read_bytes())
                if not isinstance(options, dict) or not args.vision:
                    raise ValueError("--vision-options requires --vision PLUGIN and a JSON object")
                settings["vision"] = engine.registry.resolve(
                    "vision_providers", args.vision, **options
                )
            result = engine.fit(
                args.manifest,
                config=FitConfig(**settings, qa=not args.no_qa),
                output=args.output,
                reference_output=args.reference_output,
                report=args.report,
            )
            data = asdict(result.report)
            status = 0 if result.report.status == "fitted" else 2
        elif args.command == "inspect":
            data = engine.inspect(args.asset)
        elif args.command == "qa":
            if args.report and args.report.suffix.lower() != ".json":
                raise ValueError("QA report requires a .json path")
            _check_outputs((args.asset, args.reference, args.poses), (args.report,))
            engine = RigFitPipeline(
                FitConfig(
                    sweep_degrees=args.sweep_degrees,
                    poses=json.loads(args.poses.read_bytes()) if args.poses else (),
                )
            )
            data = engine.qa(args.asset, reference=args.reference)
        elif args.command == "presets":
            data = engine.registry.names("presets")
        else:
            groups = (args.group,) if args.group else engine.registry.groups
            data = {g: engine.registry.names(g) for g in groups}
        text = json.dumps(data, indent=2, allow_nan=False)
        report = getattr(args, "report", None)
        if report and args.command != "fit":
            report.parent.mkdir(parents=True, exist_ok=True)
            report.write_text(text + "\n", encoding="utf-8")
        elif not report:
            print(text)
    except (ValueError, TypeError, KeyError, OSError) as exc:
        print(f"rigfit: {exc}", file=sys.stderr)
        return 2
    return status


if __name__ == "__main__":
    raise SystemExit(main())
