"""Remove a face from display only if every sampled pose and ray sees covering geometry."""

from dataclasses import replace

import numpy as np

from rigfit.core.bvh import Surface
from rigfit.core.topology import unit
from rigfit.core.transforms import evaluate
from rigfit.core.types import CullResult, Mesh

__all__ = ["C0", "C1", "C2"]


def _hidden(body, parts, palette, limit):
    if not parts:
        return np.zeros(len(body.faces), bool)
    t = evaluate(body, palette).vertices[body.faces]
    n = unit(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]))
    u = unit(np.cross(n, np.eye(3)[np.abs(n).argmin(1)]))
    v = np.cross(n, u)
    center = t.mean(1)
    hidden = n.any(1)
    vertices, faces, sides, offset = [], [], [], 0
    for m in parts:
        opaque = np.ones(len(m.faces), bool)
        two_sided = np.zeros(len(m.faces), bool)
        for i, mat in enumerate(m.materials):
            two_sided[m.material_ids == i] = mat.double_sided
            if not mat.opaque:
                opaque[m.material_ids == i] = False
        if not opaque.any():
            continue
        vertices.append(evaluate(m, palette).vertices)
        faces.append(m.faces[opaque] + offset)
        sides.append(two_sided[opaque])
        offset += len(m.vertices)
    if not faces:
        return np.zeros(len(body.faces), bool)
    surface = Surface(Mesh(np.vstack(vertices), np.vstack(faces)))
    two_sided = np.concatenate(sides)
    for origin in (center, *(0.86 * t + 0.14 * center[:, None]).transpose(1, 0, 2)):
        for a, b in ((0, 0), (0.7, 0), (-0.7, 0), (0, 0.7), (0, -0.7)):
            ids = np.flatnonzero(hidden)
            if not len(ids):
                return hidden
            d = unit(n[ids] + a * u[ids] + b * v[ids])
            hits, tri = surface.raycast(origin[ids] + d * body.extent * 1e-5, d)
            facing = np.einsum("ni,ni->n", surface.normals[tri], d) > 0
            hidden[ids] &= (hits <= limit) & (two_sided[tri] | facing)
    return hidden


class C0:
    def cull(self, body, parts, palettes, config):
        return CullResult(body, body, np.zeros(len(body.faces), bool), 0)


class C1:
    sweep = False

    def cull(self, body, parts, palettes, config):
        poses = tuple(palettes) or (None,)
        poses = poses if self.sweep else poses[:1]
        removed = np.ones(len(body.faces), bool)
        for palette in poses:
            removed &= _hidden(body, parts, palette, config.cull_distance_ratio * body.extent)
        # A completely buried material primitive is retained rather than emitted empty.
        for mat in np.unique(body.material_ids):
            mask = body.material_ids == mat
            if removed[mask].all():
                removed[mask] = False
        display = replace(
            body, faces=body.faces[~removed], material_ids=body.material_ids[~removed]
        )
        return CullResult(display, body, removed, len(poses))


class C2(C1):
    sweep = True
