"""Raw and augmented-Lagrangian projective contact on welded vertices."""

from dataclasses import replace

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

from rigfit.core.bvh import Surface
from rigfit.core.topology import edges, unit, weld
from rigfit.core.types import ContactReport
from rigfit.ports import ContactSolver

__all__ = ["ContactSolver", "S0", "S2", "S5"]


def _queries(surfaces, x, gap):
    for surface in surfaces:
        hit = surface.closest(x)
        sd = surface.signed_distance(x, closest=hit)
        delta = x - hit.points
        n = unit(delta) * np.where(sd < 0, -1.0, 1.0)[:, None]
        zero = np.linalg.norm(delta, axis=1) <= surface.scale * 1e-10
        n[zero] = hit.normals[zero]
        yield gap - sd, n


def _violation(surfaces, x, gap):
    worst = 0.0
    for surface in surfaces:
        p = x
        if surface.is_watertight:
            low, high = surface.bounds
            precision = 4 * np.finfo(np.float32).eps if surface.scene is not None else 1e-12
            margin = max(gap, precision * surface.scale)
            p = x[((x >= low - margin) & (x <= high + margin)).all(1)]
            inside = surface.inside(p)
            if inside.any():
                # The deepest inside point dominates every exterior clearance
                # deficit. Do not compute closest triangles for the latter.
                p = p[inside]
            if len(p):
                distance = np.linalg.norm(p - surface.closest(p).points, axis=1)
                distance[distance <= precision * surface.scale] = 0
                depth = distance.max() if inside.any() else -distance.min()
                worst = max(worst, gap + depth)
            continue
        if len(p):
            sd = surface.signed_distance(p)
            worst = max(worst, gap - float(sd.min()))
    return worst


def _rigid_shift(surfaces, x, gap, scale, iterations):
    origin = x.copy()
    error = _violation(surfaces, x, gap)
    k = 0
    for k in range(iterations):
        if error <= 1e-6 * scale:
            break
        normals, lower = [], []
        for need, n in _queries(surfaces, x, gap):
            mask = need > 0
            normals.extend(n[mask])
            lower.extend(need[mask])
        a = np.asarray(normals)
        direction = np.linalg.lstsq(a, np.array(lower), rcond=None)[0]
        moves = [direction, *(error * np.vstack((np.eye(3), -np.eye(3))))]
        candidates = [
            (_violation(surfaces, x + d, gap), np.linalg.norm(x[0] + d - origin[0]), d)
            for d in moves
        ]
        value, _, d = min(candidates, key=lambda row: row[:2])
        if value >= error:
            break
        x, error = x + d, value
    return x, k + 1, error


def _rotations(rest, x, e, weights=None):
    a, b = e.T
    et, et0 = x[a] - x[b], rest[a] - rest[b]
    cov = np.zeros((len(x), 3, 3))
    outer = et[:, :, None] * et0[:, None, :]
    if weights is not None:
        outer *= weights[:, None, None]
    np.add.at(cov, a, outer)
    np.add.at(cov, b, outer)
    u, _, vt = np.linalg.svd(cov)
    u[:, :, -1] *= np.linalg.det(u @ vt)[:, None]
    return u @ vt


class _Obstacles:
    def surfaces(self, meshes):
        previous = getattr(self, "_previous", {})
        current = {m: previous[m] if m in previous else Surface.cached(m) for m in meshes}
        self._previous = current
        return tuple(current[m] for m in meshes)


class S0(_Obstacles):
    def solve(self, ctx, part, placement):
        surfaces = self.surfaces(ctx.colliders)
        gap = ctx.scale * ctx.config.gap_ratio
        return ContactReport(placement.mesh, 0, _violation(surfaces, placement.mesh.vertices, gap))


class S2(_Obstacles):
    """Local rotations preserve rest edges; unilateral multipliers persist across iterations."""

    def solve(self, ctx, part, placement):
        mesh = placement.mesh
        surfaces = self.surfaces(ctx.colliders)
        gap, iters = ctx.scale * ctx.config.gap_ratio, ctx.config.contact_iterations
        initial = _violation(surfaces, mesh.vertices, gap)
        if initial <= ctx.scale * 1e-6:
            return ContactReport(mesh, 0, initial, {"converged": True})
        if part.mode in ("rigid", "single_boot", "paired_rigid", "hinge", "socket"):
            out = mesh.vertices.copy()
            error, k = 0.0, 0
            for lo, hi, _ in placement.instances or ((0, len(out), 0),):
                out[lo:hi], n, res = _rigid_shift(surfaces, out[lo:hi], gap, ctx.scale, iters)
                k, error = max(k, n), max(error, res)
            return ContactReport(replace(mesh, vertices=out), k, error, {"rigid": True})
        w = weld(mesh.vertices, mesh.faces)
        rest, x = w.vertices, w.vertices.copy()
        e = edges(w.faces)
        a, b = e.T
        n = len(x)
        adj = sparse.csr_matrix((np.ones(2 * len(e)), (np.r_[a, b], np.r_[b, a])), shape=(n, n))
        lap = sparse.diags(np.asarray(adj.sum(1)).ravel()) - adj
        anchor, stiffness, rho = 0.1, 1.0, 8.0
        lhs = anchor * sparse.eye(n) + stiffness * lap
        dual = np.zeros((len(surfaces), n))
        best, best_err = x.copy(), initial
        step = 0
        while step < iters:
            if best_err <= ctx.scale * 1e-6:
                break
            step += 1
            rot = _rotations(rest, x, e)
            d = 0.5 * np.einsum("nij,nj->ni", rot[a] + rot[b], rest[a] - rest[b])
            rhs = anchor * rest.copy()
            np.add.at(rhs, a, stiffness * d)
            np.add.at(rhs, b, -stiffness * d)
            diag = np.zeros(n)
            for i, (need, normal) in enumerate(_queries(surfaces, x, gap)):
                active = need + dual[i] > 0
                target = x[active] + (need[active] + dual[i, active])[:, None] * normal[active]
                diag[active] += rho
                rhs[active] += rho * target
                dual[i] = np.maximum(0.0, dual[i] + need)
            x = splu((lhs + sparse.diags(diag)).tocsc()).solve(rhs)
            err = _violation(surfaces, x, gap)
            if err < best_err:
                best, best_err = x.copy(), err
        return ContactReport(
            mesh.with_vertices(best[w.inverse]),
            step,
            best_err,
            {"converged": bool(best_err <= ctx.scale * 1e-6)},
        )


class S5:
    """Lazy facade; selecting another contact solver does not load S5."""

    yields_under_shell = True

    def solve(self, context, part, placement):
        from .contact_s5 import S5 as Solver

        if not hasattr(self, "_solver"):
            self._solver = Solver()
        return self._solver.solve(context, part, placement)
