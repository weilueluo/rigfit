"""Resolve symbolic hints into joint indices and a target cloud in the fitting pose."""

import re

import numpy as np

from rigfit.core.topology import unit
from rigfit.core.types import Target

__all__ = ["BasePreset"]


def _key(name):
    tail = name.rsplit(":", 1)[-1].lower().removeprefix("mixamorig").removeprefix("def-")
    return re.sub("[^a-z0-9]", "", tail)


class BasePreset:
    aliases = {}
    regions = {}
    opposites = {}

    def joint(self, skeleton, name):
        if skeleton is None:
            raise ValueError(f"joint {name!r} requires a skeleton")
        if name in skeleton.names:
            return skeleton.names.index(name)
        role = next(
            (
                role
                for role, aliases in self.aliases.items()
                if _key(name) in {_key(x) for x in (role, *aliases)}
            ),
            name,
        )
        options = {_key(x) for x in (role, *self.aliases.get(role, ()))}
        matches = [i for i, n in enumerate(skeleton.names) if _key(n) in options]
        if len(matches) != 1:
            raise ValueError(f"{'ambiguous' if matches else 'missing'} joint: {name}")
        return matches[0]

    def target(self, assembly, part, body, skeleton, palette):
        region = self.regions.get(part.region, part.region)
        bone = part.bone or region
        if isinstance(part.anchor, str) and part.anchor not in assembly.sockets:
            bone = bone or part.anchor
        chain = tuple(self.joint(skeleton, name) for name in part.bone_chain)
        j = self.joint(skeleton, bone) if bone is not None else (chain[0] if chain else None)
        all_points = body.vertices
        points = all_points
        center = (points.min(0) + points.max(0)) / 2
        axis = unit(assembly.forward)
        other = self.joint(skeleton, part.mirror_bone) if part.mirror_bone else None
        if j is not None:
            world = palette @ np.linalg.inv(skeleton.inverse_bind_matrices)
            center = world[j, :3, 3].copy()
            children = np.flatnonzero(skeleton.parents == j)
            if len(chain) > 1:
                axis = unit(world[chain[-1], :3, 3] - center)
            elif len(children):
                axis = unit(world[children, :3, 3].mean(0) - center)
            elif skeleton.parents[j] >= 0:
                axis = unit(center - world[skeleton.parents[j], :3, 3])
            if body.skin is not None:
                w = body.skin.values * np.isin(body.skin.joints, chain or (j,))
                selected = w.sum(1) > 0.25
                points = all_points[selected]
            if part.mode == "single_boot" and other is None:
                for role, opposite in self.opposites.items():
                    if _key(skeleton.names[j]) in {
                        _key(n) for n in (role, *self.aliases.get(role, ()))
                    }:
                        other = self.joint(skeleton, opposite)
                        break
        anchor = assembly.sockets.get(part.anchor) if isinstance(part.anchor, str) else part.anchor
        if anchor is not None:
            center = np.asarray(anchor, float)
            if center.shape != (3,) or not np.isfinite(center).all():
                raise ValueError("socket needs a finite 3D position")
        if len(points) < 3 or (anchor is not None and j is None):
            d = np.linalg.norm(all_points - center, axis=1)
            points = all_points[
                d
                <= np.partition(d, min(len(d) - 1, max(2, len(d) // 10)))[
                    min(len(d) - 1, max(2, len(d) // 10))
                ]
            ]
        if part.mode == "single_boot" and (j is None or other is None or j == other):
            raise ValueError("single_boot needs two distinct joints; specify bone and mirror_bone")
        return Target(center, points, axis, j, other, chain)
