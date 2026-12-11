"""Resolve adapters, fit layers in order, and keep collision and display assets separate."""

import json
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path
from uuid import uuid4

import numpy as np

from rigfit.codecs.spec_io import load_spec
from rigfit.core.bvh import Surface
from rigfit.core.topology import join_meshes, unit, welded_surface
from rigfit.core.transforms import evaluate, pose_samples
from rigfit.core.types import (
    AssemblySpec,
    Asset,
    FitConfig,
    FitReport,
    FitResult,
    Mesh,
    PartSpec,
    PlacementResult,
    StageContext,
    VisionResult,
)
from rigfit.ports import Registry
from rigfit.stages.qa import layer_stack, measure_shape, pose_stress
from rigfit.stages.vision import coordinate_observations

__all__ = ["RigFitPipeline", "fit"]


def _order(parts):
    remaining = {p.name: p for p in sorted(parts, key=lambda p: p.layer)}
    for p in parts:
        missing = set(p.over) - remaining.keys() - {"base"}
        if missing:
            raise ValueError(f"{p.name}: unknown lower layers {sorted(missing)}")
    while remaining:
        ready = next((p for p in remaining.values() if not (set(p.over) & remaining.keys())), None)
        if ready is None:
            raise ValueError(
                "layer cycle: "
                + ", ".join(f"{p.name} over {list(p.over)}" for p in remaining.values())
            )
        yield remaining.pop(ready.name)


def _geometry(meshes):
    return join_meshes([Mesh(m.vertices, m.faces) for m in meshes], "base")


def _poses(asset, config):
    rest = asset.skeleton.palette() if asset.skeleton else None
    fit = asset.skeleton.palette(config.fit_pose) if asset.skeleton else None
    extra = pose_samples(asset, config)
    if fit is not None and not np.array_equal(fit, rest):
        extra = (fit, *extra)
    poses, seen = [], set()
    for p in (rest, *extra):
        key = None if p is None else p.tobytes()
        if key not in seen:
            seen.add(key)
            poses.append(p)
    return fit, tuple(poses)


def _axes(spec):
    up, front = unit(spec.up), np.asarray(spec.forward, float)
    if up.shape != (3,) or front.shape != (3,):
        raise ValueError("up and forward need three coordinates")
    front = unit(front - up * (front @ up))
    if not np.isfinite([up, front]).all() or not up.any() or not front.any():
        raise ValueError("up and forward must define independent finite directions")
    return up, front


def _base_at(asset, palette):
    posed = tuple(evaluate(m, palette) for m in asset.meshes)
    if any(m.skin is None for m in posed) and any(m.skin is not None for m in posed):
        return _geometry(posed)
    return join_meshes(posed, "base")


def _wall_pairs(part, placement):
    if not placement.instances:
        return part.wall_pairs
    return [(lo + a, lo + b) for lo, _, _ in placement.instances for a, b in part.wall_pairs]


def _alias(path, other):
    return path.resolve() == other.resolve() or (
        path.exists() and other.exists() and path.samefile(other)
    )


def _shell_context(ctx):
    keep = [i for i, m in enumerate(ctx.colliders) if not i or m.name not in ctx.yieldable]
    return replace(
        ctx,
        colliders=tuple(ctx.colliders[i] for i in keep),
        posed_colliders=tuple(tuple(stack[i] for i in keep) for stack in ctx.posed_colliders),
        config=replace(ctx.config, gap_ratio=ctx.shell_gap_ratio),
    )


class RigFitPipeline:
    def __init__(self, config=None, *, registry=None):
        self.config = config or FitConfig()
        self.registry = registry or Registry()

    def _codec(self, path, override=None):
        if override is not None:
            return self.registry.resolve("codecs", override)
        suffix = Path(path).suffix.lower()
        for name in self.registry.names("codecs"):
            impl = self.registry.resolve("codecs", name)
            if suffix in impl.extensions:
                return impl
        raise ValueError(f"no codec for {suffix!r}")

    def read(self, source, *, codec=None) -> Asset:
        if isinstance(source, Asset):
            return source
        if isinstance(source, Mesh):
            return Asset((source,))
        return self._codec(source, codec).read(Path(source))

    def inspect(self, source):
        asset = self.read(source, codec=self.config.codec)
        return {
            "meshes": [
                {
                    "name": m.name,
                    "vertices": len(m.vertices),
                    "triangles": len(m.faces),
                    "skinned": m.skin is not None,
                    "materials": len(m.materials),
                }
                for m in asset.meshes
            ],
            "joints": list(asset.skeleton.names) if asset.skeleton else [],
            "animations": [c.name for c in asset.animations],
            "culled": asset.culled,
        }

    def qa(self, source, *, reference=None):
        asset = self.read(source, codec=self.config.codec)
        if asset.culled and reference is None:
            raise ValueError("QA needs the unculled assembly; pass reference")
        base = self.read(reference, codec=self.config.codec) if reference is not None else asset
        if base.culled:
            raise ValueError("reference is marked as a culled display")
        if reference is not None:
            a, b = asset.skeleton, base.skeleton
            if (a is None) != (b is None) or (
                a is not None
                and (
                    a.names != b.names
                    or not np.allclose(a.inverse_bind_matrices, b.inverse_bind_matrices)
                    or not np.allclose(a.rest_local, b.rest_local)
                    or not np.array_equal(a.parents, b.parents)
                )
            ):
                raise ValueError("reference uses a different joint palette")
            if asset.base_mesh_count != base.base_mesh_count:
                raise ValueError("reference has different base mesh blocks")
            for shown, full in zip(asset.meshes[: asset.base_mesh_count], base.meshes):
                if (
                    not np.array_equal(shown.vertices, full.vertices)
                    or (shown.skin is None) != (full.skin is None)
                    or (
                        shown.skin is not None
                        and (
                            not np.array_equal(shown.skin.joints, full.skin.joints)
                            or not np.array_equal(shown.skin.values, full.skin.values)
                        )
                    )
                ):
                    raise ValueError("reference base vertices or skin differ from display")
                if Counter(map(tuple, shown.faces)) - Counter(map(tuple, full.faces)):
                    raise ValueError("display contains faces absent from reference")
        layers = {"base": base.meshes[: base.base_mesh_count]}
        for i, m in enumerate(asset.meshes[asset.base_mesh_count :]):
            key = m.name if m.name not in layers else f"{m.name}#{i}"
            layers[key] = m
        _, palettes = _poses(asset, self.config)
        return pose_stress(layers, palettes)

    def _fit(self, spec, cfg):
        resolve = self.registry.resolve
        adapter = resolve("presets", cfg.preset or spec.preset)
        placement, contact, transfer, culling, vision = (
            resolve(group, choice)
            for group, choice in (
                ("placement_solvers", cfg.placement),
                ("contact_solvers", cfg.contact),
                ("weight_solvers", cfg.weights),
                ("culling_solvers", cfg.culling),
                ("vision_providers", cfg.vision),
            )
        )
        asset = self.read(spec.base, codec=cfg.codec)
        if asset.culled:
            raise ValueError("fit requires an unculled base")
        palette, samples = _poses(asset, cfg)
        body = _base_at(asset, palette)
        if not body.extent or not len(body.faces):
            raise ValueError("base needs nonzero triangle geometry")
        donors = tuple(m for m in asset.meshes if m.skin is not None)
        bind = join_meshes(donors, "base") if donors else _geometry(asset.meshes)
        rigged = evaluate(bind, palette) if donors and body.skin is None else body
        up, forward = _axes(spec)
        # Harmonization compares other poses to the actual fitting frame.
        motion = tuple(p for p in samples if p is not None and not np.array_equal(p, palette))
        posed = [[_base_at(asset, p)] for p in motion]
        lower = [welded_surface(body)]
        places, contacts, skins, parts = {}, {}, {}, {}
        specs = {p.name: p for p in spec.parts}
        targets, initial_depth = {}, {}
        lined_shells = set()
        raw = {"base": body}
        raw_surfaces = [Surface.cached(body)] if cfg.qa else []
        ordered = list(_order(spec.parts))

        def _part_target(part):
            joint_hint = (
                part.bone
                or part.bones
                or part.bone_chain
                or part.region
                or (isinstance(part.anchor, str) and part.anchor not in spec.sockets)
            )
            return adapter.target(
                spec, part, rigged if joint_hint else body, asset.skeleton, palette
            )

        observations = {}
        if getattr(placement, "view_count", None) != 0:
            obs_contexts = {}
            for part in ordered:
                if part.preplaced or not part.views:
                    continue
                target = _part_target(part)
                targets[part.name] = target
                obs_ctx = StageContext(
                    body,
                    bind,
                    asset.skeleton,
                    palette,
                    motion,
                    tuple(lower),
                    tuple(tuple(stack) for stack in posed),
                    target,
                    up,
                    forward,
                    cfg,
                )
                obs_contexts[part.name] = obs_ctx
                observations[part.name] = vision.observe(obs_ctx, part)
            if len(observations) > 1:
                observations = coordinate_observations(ordered, obs_contexts, observations)

        def bind_layer(ctx, p, outcome):
            name = p.name
            contacts[name] = outcome
            skin = transfer.transfer(ctx, p, places[name], outcome)
            skins[name] = replace(
                skin, mesh=replace(skin.mesh, name=name), fitted=replace(skin.fitted, name=name)
            )
            parts[name].update(
                skin=dict(skin.diagnostics),
                contact_max_violation_m=outcome.max_violation_m,
                contact_diagnostics=dict(outcome.diagnostics),
            )
            return skins[name]

        for part in ordered:
            name = part.name
            if any(k != "base" and k not in skins for k in part.over):
                placed = PlacementResult(
                    None, None, "needs_hint", diagnostics={"reason": "lower layer abstained"}
                )
            else:
                src = self.read(part.mesh, codec=cfg.codec)
                mesh = join_meshes(tuple(replace(m, skin=None) for m in src.meshes), name)
                target = targets.get(name) or _part_target(part)
                targets[name] = target
                yieldable = (
                    tuple(
                        n
                        for n in skins
                        if n in part.over
                        and specs[n].mode in ("drape", "deformable", "sleeved", "sleeveless")
                    )
                    if part.mode == "rigid" and getattr(contact, "yields_under_shell", False)
                    else ()
                )
                ctx = StageContext(
                    body,
                    bind,
                    asset.skeleton,
                    palette,
                    motion,
                    tuple(lower),
                    tuple(tuple(stack) for stack in posed),
                    target,
                    up,
                    forward,
                    cfg,
                    yieldable,
                    tuple(n for n in part.over if n in lined_shells),
                )
                if getattr(placement, "view_count", None) == 0 or part.preplaced:
                    obs = VisionResult(())
                elif name in observations:
                    obs = observations[name]
                else:
                    obs = vision.observe(ctx, part)
                ctx = replace(ctx, observations=obs)
                placed = placement.place(ctx, part, mesh, obs)
            places[name] = placed
            parts[name] = {"placement": placed.status, "diagnostics": dict(placed.diagnostics)}
            if placed.status != "placed":
                continue
            if placed.mesh is None:
                raise ValueError(f"{name}: placement returned no mesh")
            tuck = ctx.yieldable if placed.enclosed else ()
            solid_ctx = _shell_context(ctx) if tuck else ctx
            outcome = contact.solve(solid_ctx, part, placed)
            if tuck:
                outcome = replace(
                    outcome,
                    diagnostics={
                        **outcome.diagnostics,
                        "yieldable_layers": list(tuck),
                        "shell_clearance_m": solid_ctx.config.gap_ratio * ctx.scale,
                    },
                )
            contacts[name] = outcome
            needs_hint = bool(outcome.diagnostics.get("needs_hint", False))
            parts[name].update(
                contact_status="needs_hint" if needs_hint else "completed",
                contact_iterations=outcome.iterations,
                contact_max_violation_m=outcome.max_violation_m,
                contact_diagnostics=dict(outcome.diagnostics),
            )
            raw[name] = placed.mesh
            if needs_hint:
                continue
            skin = bind_layer(solid_ctx, part, outcome)
            if hasattr(vision, "register_fitted"):
                vision.register_fitted(ctx.body, name, skin.fitted)
            if tuck:
                from rigfit.stages._contact_yield import yield_under_shell

                lined_shells.add(name)
                shell = Surface.cached(skin.fitted)
                axis = unit(target.axis) if target.joint is not None and target.axis.any() else up
                indices = {m.name: i for i, m in enumerate(lower)}
                for j, n in enumerate(tuck):
                    i = indices[n]
                    under_ctx = replace(
                        ctx,
                        target=targets[n],
                        colliders=tuple(lower[:i]),
                        yieldable=(),
                        posed_colliders=tuple(tuple(stack[:i]) for stack in posed),
                    )
                    yielded = yield_under_shell(
                        under_ctx,
                        specs[n],
                        contacts[n],
                        shell,
                        axis,
                        outer_layers=len(tuck) - 1 - j,
                        material=places[n].mesh,
                    )
                    if yielded is not contacts[n]:
                        under = bind_layer(under_ctx, specs[n], yielded)
                        lower[i] = welded_surface(under.fitted)
                        for p, stack in zip(motion, posed):
                            stack[i] = evaluate(under.mesh, p)
                        if hasattr(vision, "register_fitted"):
                            vision.register_fitted(ctx.body, n, under.fitted)
            if cfg.qa:
                points = placed.mesh.vertices[np.unique(placed.mesh.faces)]
                distances = np.concatenate([s.signed_distance(points) for s in raw_surfaces])
                depth = -distances[distances < 0] * 1000
                initial_depth[name] = float(np.percentile(depth, 99)) if len(depth) else 0.0
                raw_surfaces.append(Surface.cached(placed.mesh))
            lower.append(welded_surface(skin.fitted))
            for p, stack in zip(motion, posed):
                stack.append(evaluate(skin.mesh, p))
        bound = tuple(v.mesh for v in skins.values())
        refs = replace(asset, meshes=(*asset.meshes, *bound), base_mesh_count=len(asset.meshes))
        exports = [culling.cull(m, bound, samples, cfg) for m in asset.meshes]
        removed = sum(int(e.removed.sum()) for e in exports)
        display = replace(
            refs, meshes=tuple(e.display for e in exports) + bound, culled=bool(removed)
        )
        metrics = {}
        if cfg.qa:
            for name, skin in skins.items():
                part, placed = specs[name], places[name]
                labels = placed.vertex_joints
                if placed.instances:
                    labels = np.zeros(len(placed.mesh.vertices), int)
                    for i, (lo, hi, _) in enumerate(placed.instances):
                        labels[lo:hi] = i
                parts[name]["shape"] = measure_shape(
                    placed.mesh,
                    skin.fitted,
                    mode=part.mode,
                    wall_pairs=_wall_pairs(part, placed),
                    instance_labels=labels,
                    initial_penetration_mm=initial_depth[name],
                    gap_m=body.extent * cfg.gap_ratio,
                    scale=body.extent,
                )
            metrics["placed"] = layer_stack(raw)
            metrics["fitted"] = layer_stack(
                {"base": body, **{k: s.fitted for k, s in skins.items()}}
            )
            metrics["pose_stress"] = pose_stress(
                {"base": asset.meshes, **dict(zip(skins, bound))}, samples, raw_seams=raw
            )
        status = "fitted" if len(places) == len(skins) else "needs_hint"
        report = FitReport(
            status,
            parts,
            metrics,
            {
                "removed_faces": removed,
                "poses_sampled": max(e.poses_sampled for e in exports),
                "export_only": True,
            },
        )
        return FitResult(refs, display, places, contacts, skins, report)

    def fit(
        self, base, parts=None, *, config=None, output=None, reference_output=None, report=None
    ) -> FitResult:
        cfg = config or self.config
        protected = []
        if isinstance(base, (str, Path)) and Path(base).suffix.lower() in (
            ".yaml",
            ".yml",
            ".json",
        ):
            protected.append(Path(base))
            base = load_spec(base)
        if isinstance(base, AssemblySpec):
            if parts is not None:
                raise ValueError("parts already specified in AssemblySpec")
            spec = base
        else:
            specs = []
            for i, p in enumerate(parts or ()):
                if isinstance(p, PartSpec):
                    specs.append(p)
                else:
                    name = (
                        p.name
                        if isinstance(p, Mesh)
                        else Path(p).stem
                        if isinstance(p, (str, Path))
                        else f"part_{i}"
                    )
                    specs.append(PartSpec(name, p))
            spec = AssemblySpec(base, tuple(specs))
        protected.extend(
            Path(p)
            for p in (spec.base, *(p.mesh for p in spec.parts))
            if isinstance(p, (str, Path))
        )
        if reference_output and not output:
            raise ValueError("reference_output requires a display output")
        if report is not None:
            path = Path(report)
            if path.suffix.lower() != ".json":
                raise ValueError("fit report requires a .json path")
            destinations = [Path(p) for p in (output, reference_output) if p]
            if any(_alias(path, p) for p in (*protected, *destinations)):
                raise ValueError("report must not overwrite an input or output")
            protected.append(path)
        result = self._fit(spec, cfg)
        if output is not None and result.report.status == "fitted":
            self.write(
                result,
                output,
                reference_output=reference_output,
                protected=protected,
                codec=cfg.codec,
            )
        if report is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            text = json.dumps(asdict(result.report), indent=2, allow_nan=False) + "\n"
            path.write_text(text, encoding="utf-8")
        return result

    def write(self, result, path, *, reference_output=None, protected=(), codec=None):
        if result.report.status != "fitted":
            raise ValueError("abstained placements cannot be exported")
        path = Path(path)
        files = [(path, result.display)]
        if reference_output is not None or result.display.culled:
            ref = (
                Path(reference_output)
                if reference_output
                else path.with_name(path.stem + ".unculled.glb")
            )
            if _alias(path, ref):
                raise ValueError("reference and display must have distinct paths")
            files.insert(0, (ref, result.reference))
        if any(_alias(dest, Path(src)) for dest, _ in files for src in protected):
            raise ValueError("output must not overwrite an input asset")
        for dest, asset in files:
            dest.parent.mkdir(parents=True, exist_ok=True)
            pending = dest.with_name(f".{dest.stem}-{uuid4().hex}{dest.suffix}")
            try:
                self._codec(dest, codec).write(pending, asset)
                pending.replace(dest)
            finally:
                pending.unlink(missing_ok=True)


def fit(
    base, parts=None, *, config=None, output=None, reference_output=None, report=None
) -> FitResult:
    """Fit an AssemblySpec, manifest path, or mesh plus iterable of PartSpec objects."""
    return RigFitPipeline(config).fit(
        base, parts, output=output, reference_output=reference_output, report=report
    )
