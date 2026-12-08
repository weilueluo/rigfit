"""Membrane relaxation against the measured contact planes on both sides of a lining."""

import numpy as np
from scipy import sparse
from scipy.optimize import minimize
from scipy.sparse.linalg import splu

from rigfit.core.topology import face_normals, unit

from ._contact_geometry import Field


def _dot(a, b):
    return np.einsum("...i,...i->...", a, b)


def _add(buffer, nodes, values):
    for k in range(3):
        buffer[:, k] += np.bincount(nodes, values[:, k], minlength=len(buffer))


def relax_lining(
    field, shell, target, reference, goal, faces, edge, active, torso, gap, layers, rays, exterior
):
    """Propose material slides; the caller checks their exact contacts and material integrity."""
    rigid = Field((shell.mesh,), target)
    _, nodes, _, _ = rigid.audit(goal, faces, edge)
    movable = active.copy()
    movable[nodes.ravel()] = True
    for _ in range(2):
        movable[edge[movable[edge].any(1)].ravel()] = True
    a, b = edge[movable[edge].any(1)].T
    f = faces[movable[faces].any(1)]
    fiber = reference[a] - reference[b]
    length = np.linalg.norm(fiber, axis=1)
    area = face_normals(reference, f, normalize=False)
    rest_area, normals = np.linalg.norm(area, axis=1), unit(area)
    span = field.surfaces[0].scale
    width = np.maximum.reduce(
        [np.linalg.norm(reference[f[:, i]] - reference[f[:, i - 1]], axis=1) for i in range(3)]
    ).clip(min=span * 1e-8)
    strength = (0.014 * span / np.maximum(length, 0.001 * span)) ** 2
    adj = sparse.csr_matrix(
        (np.tile(strength, 2), (np.r_[a, b], np.r_[b, a])), shape=(len(goal),) * 2
    )
    lap = sparse.diags(np.asarray(adj.sum(1)).ravel()) - adj
    solve = splu((sparse.eye(len(goal)) + lap).tocsr()[movable][:, movable].tocsc()).solve
    offset = goal - reference
    x = goal.copy()
    x[movable] = reference[movable] + solve(
        offset[movable] - lap[movable][:, ~movable] @ offset[~movable]
    )
    scale = 0.01 * span

    def planes(points, band):
        sd, n = field.ordered_sample(points)
        ids = np.flatnonzero(sd < band)
        return ids, points[ids] - sd[ids, None] * n[ids], n[ids]

    for _ in range(6):
        iv, pv, nv = planes(x, max(4 * gap, 0.015 * span))
        ie, pe, ne = planes((x[a] + x[b]) / 2, 2 * gap)
        it, pt, nt = planes(x[f].mean(1), 2 * gap)
        o, d = rays(x)
        ii = np.flatnonzero(torso & movable & d.any(1))
        radius, ids = shell.raycast(o[ii], d[ii])
        hit = np.isfinite(radius)
        ii, radius, ids = ii[hit], radius[hit], ids[hit]
        wall = o[ii] + radius[:, None] * d[ii]
        normal = shell.normals[ids].copy()
        normal *= np.where(_dot(normal, d[ii]) > 0, -1.0, 1.0)[:, None]
        room = np.clip(field.ordered_sample(wall)[0] / max((2 + layers) * gap, 1e-30), 0, 1)
        stencil, points, directions = [], [], []
        for collider in (field, rigid):
            _, nodes, pos, obs = collider.audit(x, faces, edge, active=movable)
            for j in np.unique(obs):
                group = obs == j
                p, ns = pos[group], nodes[group]
                n = collider.surfaces[j].closest(p).normals.copy()
                if collider is rigid:
                    _, radial = rays(p)
                    n *= np.where(_dot(radial, n) > 0, -1.0, 1.0)[:, None]
                    # A separate sleeve exits through the opening, not through the torso.
                    n[~torso[ns[:, 0]]] *= -1
                stencil.extend(ns.T)
                points.extend([p] * 3)
                directions.extend([n] * 3)
        wi = np.concatenate(stencil) if stencil else np.empty(0, int)
        if len(wi):
            wp, wn = np.vstack(points), np.vstack(directions)
            weight = 32 / np.bincount(wi, minlength=len(x))[wi] ** 0.6

        def energy(q):
            y = x.copy()
            y[movable] += scale * q.reshape(-1, 3)
            u = y - goal
            loss, g = 0.007 * np.sum(u * u), 0.014 * u
            v = y[a] - y[b]
            norm = np.linalg.norm(v, axis=1)
            elong = norm - np.clip(norm, 0.83 * length, 1.22 * length)
            loss += 4 * (elong @ elong) + 0.10 * np.sum((v - fiber) ** 2)
            dv = (8 * elong)[:, None] * unit(v) + 0.20 * (v - fiber)
            _add(g, a, dv)
            _add(g, b, -dv)
            a0, b0, c0 = y[f].transpose(1, 0, 2)
            signed = _dot(np.cross(b0 - a0, c0 - a0), normals)
            residual = np.minimum(0, (signed - 0.05 * rest_area) / width)
            bad = residual < 0
            loss += 35 * (residual @ residual)
            n = normals[bad] * (70 * residual[bad] / width[bad])[:, None]
            for ids, v0 in zip(f[bad].T, (b0 - c0, c0 - a0, a0 - b0)):
                _add(g, ids, np.cross(v0[bad], n))
            for nodes, p, n, k, slack in (
                ((iv,), pv, nv, 20, gap),
                ((a[ie], b[ie]), pe, ne, 4, 0.5 * gap),
                (f[it].T, pt, nt, 4, 0.5 * gap),
                ((ii,), wall, normal, 8 * (0.05 + 0.95 * room), (1 + layers) * room * gap),
            ):
                center = sum(y[j] for j in nodes) / len(nodes)
                residual = np.minimum(0, _dot(center - p, n) - slack)
                loss += np.sum(k * residual**2)
                correction = (2 * k * residual / len(nodes))[:, None] * n
                for j in nodes:
                    _add(g, j, correction)
            if len(wi):
                residual = np.minimum(0, _dot(y[wi] - wp, wn) - 0.8 * gap)
                loss += np.sum(weight * residual**2)
                _add(g, wi, (2 * weight * residual)[:, None] * wn)
            return loss / scale**2, g[movable].ravel() / scale

        fit = minimize(
            energy,
            np.zeros(3 * movable.sum()),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": 24, "maxcor": 5, "ftol": 1e-12},
        )
        x[movable] += fit.x.reshape(-1, 3) * scale
        yield exterior(x.copy(), movable)
