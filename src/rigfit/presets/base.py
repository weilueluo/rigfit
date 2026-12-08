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
    static_regions = {}

    def region_points(self, role, assembly, points):
        axes = {
            "height": unit(assembly.up),
            "length": unit(assembly.forward),
            "side": unit(np.cross(assembly.up, assembly.forward)),
        }
        score = np.zeros(len(points))
        for axis, lower, upper in self.static_regions[role]:
            p = points @ axes[axis]
            lo, hi = np.quantile(p, [lower, upper])
            if np.ptp(p):
                score += (np.maximum(lo - p, 0) + np.maximum(p - hi, 0)) / np.ptp(p)
        return points[score <= score.min() + 1e-10]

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
        for alias in (name, role, *self.aliases.get(role, ())):
            matches = [i for i, n in enumerate(skeleton.names) if _key(n) == _key(alias)]
            if len(matches) > 1:
                raise ValueError(f"ambiguous joint: {name}")
            if matches:
                return matches[0]
        raise ValueError(f"missing joint: {name}")

    def target(self, assembly, part, body, skeleton, palette):
        region = self.regions.get(part.region, part.region)
        bone = part.bone or (region if skeleton is not None else None)
        if isinstance(part.anchor, str) and part.anchor not in assembly.sockets:
            bone = bone or part.anchor
        chain = tuple(self.joint(skeleton, name) for name in (part.bone_chain or part.bones))
        j = self.joint(skeleton, bone) if bone is not None else (chain[0] if chain else None)
        all_points = body.vertices
        points = all_points
        if skeleton is None and region is not None:
            if region in self.static_regions:
                points = self.region_points(region, assembly, points)
            elif part.anchor is None:
                raise ValueError(f"static region {region!r} needs an explicit anchor")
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
            else:
                # With no skin donor, use the requested bones' Voronoi cells,
                # not the bounding box of the entire assembly.
                distance = np.full(len(all_points), np.inf)
                labels = np.zeros(len(all_points), int)
                for i, head in enumerate(world[:, :3, 3]):
                    kids = world[skeleton.parents == i, :3, 3]
                    end = kids.mean(0) if len(kids) else head
                    d = end - head
                    rel = all_points - head
                    u = np.clip(rel @ d / (d @ d or 1.0), 0, 1)
                    ds = np.linalg.norm(rel - u[:, None] * d, axis=1)
                    better = ds < distance
                    labels[better], distance[better] = i, ds[better]
                points = all_points[np.isin(labels, chain or (j,))]
            if part.mode == "single_boot" and other is None:
                for role, opposite in self.opposites.items():
                    names = (role, *self.aliases.get(role, ()))
                    counterparts = (opposite, *self.aliases.get(opposite, ()))
                    for alias, counterpart in zip(names, counterparts):
                        if _key(skeleton.names[j]) == _key(alias):
                            other = self.joint(skeleton, counterpart)
                            break
                    if other is not None:
                        break
                if other is None:
                    side = unit(np.cross(assembly.forward, assembly.up))
                    origin = world[skeleton.parents < 0, :3, 3].mean(0)
                    heads = world[:, :3, 3]
                    lateral = (heads - origin) @ side
                    projected = heads[j] - 2 * lateral[j] * side
                    error = np.linalg.norm(heads - projected, axis=1)
                    error[lateral * lateral[j] >= 0] = np.inf
                    if error.min() < abs(lateral[j]):
                        other = int(error.argmin())
        anchor = assembly.sockets.get(part.anchor) if isinstance(part.anchor, str) else part.anchor
        if isinstance(part.anchor, str) and anchor is None:
            anchor = world[self.joint(skeleton, part.anchor), :3, 3]
        if anchor is not None:
            center = np.asarray(anchor, float)
            if center.shape != (3,) or not np.isfinite(center).all():
                raise ValueError("socket needs a finite 3D position")
        if len(points) < 3 or (anchor is not None and j is None):
            d = np.linalg.norm(all_points - center, axis=1)
            rank = min(len(d) - 1, max(2, len(d) // 10))
            points = all_points[d <= np.partition(d, rank)[rank]]
        if part.mode == "single_boot" and (j is None or other is None or j == other):
            raise ValueError("single_boot needs two distinct joints; specify bone and mirror_bone")
        return Target(center, points, axis, j, other, chain)
