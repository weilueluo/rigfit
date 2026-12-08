"""Attachment-constrained similarity fitting on a fixed, deterministic material patch."""

from functools import cached_property

import numpy as np

from rigfit.core.bvh import Surface
from rigfit.core.predicates import crossing_pairs
from rigfit.core.topology import edges, unit
from rigfit.core.transforms import so3_exp, so3_log
from rigfit.core.types import Mesh

from ._contact_geometry import _intercepts, contact_sample


def _ball(v, radius):
    return v * min(1.0, radius / max(np.linalg.norm(v), np.finfo(float).tiny))


def _indices(depth, uniform, deepest):
    stride = np.linspace(0, len(depth) - 1, min(uniform, len(depth)), dtype=int)
    ids = np.flatnonzero(depth > 0)
    top = ids[np.argsort(-depth[ids], kind="stable")[:deepest]]
    return np.union1d(stride, top)


class _Simplices:
    def __init__(self, surface, e):
        self.surface, self.e = surface, e

    @cached_property
    def spans(self):
        x = self.surface.mesh.vertices
        a, b, c = (x[i] for i in self.surface.mesh.faces.T)
        delta = np.maximum(np.maximum(a, b), c) - np.minimum(np.minimum(a, b), c)
        edge = x[self.e[:, 1]] - x[self.e[:, 0]]
        return np.linalg.norm(edge, axis=1), np.linalg.norm(delta, axis=1)

    def distances_to(self, other, gap, eps):
        lo, hi = other.surface.bounds
        x = self.surface.mesh.vertices
        margin = max(gap, self.spans[1].max()) + eps
        take = ((x >= lo - margin) & (x <= hi + margin)).all(1)
        if not other.surface.is_watertight:
            take[:] = True
        sd = np.full(len(x), np.inf)
        if take.any():
            sd[take] = other.surface.signed_distance(x[take])
        return sd


def _witnesses(a, da, b, db, eps):
    # Distance to a surface is 1-Lipschitz. Every vertex of an intersecting
    # simplex must be within its diameter of the other surface.
    am, bm = a.surface.mesh, b.surface.mesh
    ei = np.flatnonzero(np.max(abs(da[a.e]), axis=1) <= a.spans[0] + eps)
    fi = np.flatnonzero(np.max(abs(db[bm.faces]), axis=1) <= b.spans[1] + eps)
    if len(ei) and len(fi):
        for i, j in crossing_pairs(am, a.e[ei], Mesh(bm.vertices, bm.faces[fi])):
            yield am.vertices[a.e[ei[i]]], bm.vertices[bm.faces[fi[j]]]


def material_patch(field, moving, obstacles, gap):
    rest = moving.surface.mesh.vertices
    lo, hi = moving.surface.bounds
    minimum = np.full(len(rest), np.inf)
    hits, fixed, fixed_depth, count = [], [], [], 0
    for obstacle in obstacles:
        low, high = obstacle.surface.bounds
        separate = np.any(hi + gap < low) or np.any(lo - gap > high)
        if separate and obstacle.surface.is_watertight and moving.surface.is_watertight:
            continue
        eps = 16 * np.finfo(np.float32).eps * max(moving.surface.scale, obstacle.surface.scale)
        sd = moving.distances_to(obstacle, gap, eps)
        back = obstacle.distances_to(moving, gap, eps)
        minimum = np.minimum(minimum, sd)
        active = back < gap
        fixed.append(obstacle.surface.mesh.vertices[active])
        fixed_depth.append(gap - back[active])
        for reverse in (False, True):
            args = (obstacle, back, moving, sd) if reverse else (moving, sd, obstacle, back)
            for seg, tri in _witnesses(*args, eps):
                count += len(seg)
                hits.extend((_intercepts(seg, tri), (tri if reverse else seg).mean(1)))
    minimum, _ = field.order(rest, minimum, np.zeros_like(rest))
    guard = rest[_indices(gap - minimum, 2048, 512)]
    if hits:
        p = np.unique(np.vstack(hits), axis=0)
        need = gap - field.ordered_sample(p)[0]
        guard = np.vstack((guard, p[_indices(need, 384, 128)]))
    reciprocal = np.empty((0, 3))
    if fixed:
        reciprocal = np.vstack(fixed)[_indices(np.concatenate(fixed_depth), 384, 128)]
    return guard, reciprocal, count


def fit_rigid(field, rest, faces, pivot, gap, iterations, fixed, enclosed):
    extent = max(np.ptp(rest, axis=0).max(), np.finfo(float).tiny)
    limit = min(0.035 * extent, 0.035)
    transverse = min(limit, 0.02 * extent) if enclosed else limit
    axis = unit(field.axis)
    moving = _Simplices(Surface(Mesh(rest, faces)), edges(faces))
    obstacles = [_Simplices(s, e) for s, e in zip(field.surfaces, field.edges)]
    points, reciprocal, initial = material_patch(field, moving, obstacles, gap)
    lever = points - pivot
    attachment = np.array([0.25] * 6 + [0.5])

    def pose(p):
        t = np.zeros(3) if fixed else _ball(p[:3] * extent, limit)
        if enclosed and axis.any():
            axial = (t @ axis) * axis
            t = axial + _ball(t - axial, transverse)
        return t, _ball(p[3:6], np.deg2rad(6)), np.clip(p[6], np.log(0.95), np.log(1.15))

    def evaluate(p):
        t, angle, log_s = pose(p)
        s, r = np.exp(log_s), so3_exp(angle)
        params = np.r_[t / extent, angle, log_s]
        arm = s * (lever @ r.T)
        sd, normal = field.ordered_sample(pivot + t + arm)
        support = int(sd.argmin())
        if len(reciprocal):
            local = (reciprocal - pivot - t) @ r / s + pivot
            back, bn, material = contact_sample(moving.surface, local)
            sd = np.r_[sd, s * back]
            normal = np.vstack((normal, -bn @ r.T))
            arm = np.vstack((arm, s * ((material - pivot) @ r.T)))
        arm /= extent
        jac = np.column_stack((normal, np.cross(arm, normal), np.sum(arm * normal, axis=1)))
        deficit = (gap - sd) / extent
        active = deficit > 0
        # Penalize both contact area and its deepest tail, without allowing
        # an accidental multiplicity of crossing witnesses to erase attachment.
        w = np.full(len(sd), 1 / len(sd))
        tail = np.argsort(-deficit, kind="stable")[: max(1, len(sd) // 16)]
        w[tail] += 1 / len(tail)
        w = 64 * w[active]
        j, b = jac[active], deficit[active]
        if deficit[support] < 0:
            j = np.vstack((j, jac[support], jac[support]))
            b = np.r_[b, deficit[support], min(0.0, deficit[support] + gap / extent)]
            w = np.r_[w, 2.0, 2.0]
        if fixed:
            j[:, :3] = 0
        cost = w @ (b * b) + attachment @ (params * params)
        jw = j.T * w
        return cost, params, jw @ j + np.diag(attachment), jw @ b - attachment * params

    state = evaluate(np.zeros(7))
    for step in range(1, max(12, 2 * iterations) + 1):
        energy, params, h, g = state
        update = np.linalg.solve(h, g)
        if np.linalg.norm(update) < 1e-8:
            break
        for fraction in (1, 0.5, 0.25, 0.125):
            trial = params + fraction * update
            trial[3:6] = so3_log(so3_exp(fraction * update[3:6]) @ so3_exp(params[3:6]))
            candidate = evaluate(trial)
            if candidate[0] < energy - 1e-14:
                state = candidate
                break
        else:
            break
    t, angle, log_s = pose(state[1])
    size = float(np.exp(log_s))
    out = pivot + t + size * ((rest - pivot) @ so3_exp(angle).T)
    return (
        out,
        step,
        dict(
            initial_crossings=initial,
            similarity_scale=size,
            translation_m=t.tolist(),
            rotation_deg=float(np.rad2deg(np.linalg.norm(angle))),
            rotation_vector=angle.tolist(),
            translation_limit_m=float(limit),
            transverse_limit_m=float(transverse),
            material_samples=len(points),
            reciprocal_samples=len(reciprocal),
            objective=float(state[0]),
        ),
    )
