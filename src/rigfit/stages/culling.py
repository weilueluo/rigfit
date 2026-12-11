"""Remove a face from display only if every sampled pose and ray sees covering geometry."""

from dataclasses import replace

import numpy as np

from rigfit.core.bvh import Surface
from rigfit.core.topology import unit
from rigfit.core.transforms import evaluate
from rigfit.core.types import CullResult, Mesh

__all__ = ["C0", "C1", "C2"]


def _hidden(body, parts, palette, limit, candidates=None):
    if not parts:
        return np.zeros(len(body.faces), bool)
    t = evaluate(body, palette).vertices[body.faces]
    n = unit(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]))
    u = unit(np.cross(n, np.eye(3)[np.abs(n).argmin(1)]))
    v = np.cross(n, u)
    center = t.mean(1)
    hidden = n.any(1) if candidates is None else (candidates & n.any(1))
    if not hidden.any():
        return hidden
    identity = palette is None or np.allclose(palette, np.eye(4))
    part_entries = []
    for m in parts:
        opaque = np.ones(len(m.faces), bool)
        two_sided = np.zeros(len(m.faces), bool)
        for i, mat in enumerate(m.materials):
            two_sided[m.material_ids == i] = mat.double_sided
            if not mat.opaque:
                opaque[m.material_ids == i] = False
        if not opaque.any():
            continue
        posed = m if (identity or m.skin is None) else evaluate(m, palette)
        mesh = posed if opaque.all() else Mesh(posed.vertices, posed.faces[opaque])
        surface = Surface.cached(mesh)
        part_entries.append((surface, two_sided[opaque]))
    if not part_entries:
        return np.zeros(len(body.faces), bool)
    # Any body triangle farther than `limit` from every opaque part AABB cannot be hidden.
    tri_lo = t.min(1)
    tri_hi = t.max(1)
    margin = limit + body.extent * 1e-4
    near_any = np.zeros(len(body.faces), bool)
    for surface, _ in part_entries:
        p_lo, p_hi = surface.bounds
        near_any |= ((tri_hi >= p_lo - margin) & (tri_lo <= p_hi + margin)).all(1)
    hidden &= near_any
    if not hidden.any():
        return hidden
    eps = body.extent * 1e-5
    for origin in (center, *(0.86 * t + 0.14 * center[:, None]).transpose(1, 0, 2)):
        for a, b in ((0, 0), (0.7, 0), (-0.7, 0), (0, 0.7), (0, -0.7)):
            ids = np.flatnonzero(hidden)
            if not len(ids):
                return hidden
            d = unit(n[ids] + a * u[ids] + b * v[ids])
            o = origin[ids] + d * eps
            best_t = np.full(len(ids), np.inf)
            best_ok = np.zeros(len(ids), bool)
            for surface, ts in part_entries:
                p_lo, p_hi = surface.bounds
                sub = np.flatnonzero(((o >= p_lo - margin) & (o <= p_hi + margin)).all(1))
                if not len(sub):
                    continue
                hits, tri = surface.raycast(o[sub], d[sub])
                better = hits < best_t[sub]
                if better.any():
                    win = sub[better]
                    w_tri = tri[better]
                    facing = np.einsum("ni,ni->n", surface.normals[w_tri], d[win]) > 0
                    best_t[win] = hits[better]
                    best_ok[win] = ts[w_tri] | facing
            hidden[ids] &= (best_t <= limit) & best_ok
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
            removed &= _hidden(
                body, parts, palette, config.cull_distance_ratio * body.extent, removed
            )
            if not removed.any():
                break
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
