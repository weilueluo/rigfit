"""Membrane relaxation against the measured contact planes on both sides of a lining."""

import numpy as np
from scipy import sparse
from scipy.optimize import minimize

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
    from ._contact_yield import _solve_spd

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
    system = (sparse.eye(len(goal)) + lap).tocsr()[movable][:, movable].tocsr()
    offset = goal - reference
    x = goal.copy()
    x[movable] = reference[movable] + _solve_spd(
        system,
        offset[movable] - lap[movable][:, ~movable] @ offset[~movable],
        x0=offset[movable],
        tol=1e-5,
    )
    scale = 0.01 * span
    movable_ids = np.flatnonzero(movable)
    local_nodes = np.unique(np.concatenate((movable_ids, a, b, f.ravel())))
    local_movable = movable[local_nodes]
    a_loc = np.searchsorted(local_nodes, a)
    b_loc = np.searchsorted(local_nodes, b)
    f_loc = np.searchsorted(local_nodes, f)
    goal_loc = goal[local_nodes]
    eps = 16 * np.finfo(np.float32).eps * max(s.scale for s in field.surfaces)
    closed = all(s.is_watertight for s in field.surfaces)

    def planes_subset(points, cand_ids, band):
        if not len(cand_ids):
            return np.empty(0, int), np.empty((0, 3)), np.empty((0, 3))
        sd, n = field.ordered_sample(points[cand_ids])
        hit = sd < band
        ids = cand_ids[hit]
        return ids, points[ids] - sd[hit, None] * n[hit], n[hit]

    def in_over(pts):
        if not field.over:
            return np.zeros(len(pts), bool)
        mask = np.zeros(len(pts), bool)
        for k in field.over:
            reach = field.reach(k)
            lo, hi = field.bounds[k]
            mask |= ((pts >= lo - reach) & (pts <= hi + reach)).all(1)
        return mask

    for _ in range(6):
        x_loc = x[local_nodes]
        sd_loc, n_loc = field.ordered_sample(x_loc)
        band_v = max(4 * gap, 0.015 * span)
        iv_mask = local_movable & (sd_loc < band_v)
        iv = np.flatnonzero(iv_mask)
        pv = x_loc[iv] - sd_loc[iv, None] * n_loc[iv]
        nv = n_loc[iv]

        mid_e = 0.5 * (x_loc[a_loc] + x_loc[b_loc])
        if closed:
            he = 0.5 * np.linalg.norm(x_loc[b_loc] - x_loc[a_loc], axis=1)
            keep_e = (np.minimum(sd_loc[a_loc], sd_loc[b_loc]) - he < 2 * gap + eps) | in_over(
                mid_e
            )
            cand_e = np.flatnonzero(keep_e)
        else:
            cand_e = np.arange(len(a_loc))
        ie, pe, ne = planes_subset(mid_e, cand_e, 2 * gap)

        tri_f = x_loc[f_loc]
        mid_f = tri_f.mean(1)
        if closed:
            hf = np.linalg.norm(tri_f - mid_f[:, None], axis=2).max(1)
            keep_f = (sd_loc[f_loc].min(1) - hf < 2 * gap + eps) | in_over(mid_f)
            cand_f = np.flatnonzero(keep_f)
        else:
            cand_f = np.arange(len(f_loc))
        it, pt, nt = planes_subset(mid_f, cand_f, 2 * gap)

        ii_global = np.flatnonzero(torso & movable)
        o_ii, d_ii = rays(x[ii_global])
        valid_d = d_ii.any(1)
        ii_global, o_ii, d_ii = ii_global[valid_d], o_ii[valid_d], d_ii[valid_d]
        radius, ids = shell.raycast(o_ii, d_ii)
        hit = np.isfinite(radius)
        ii_global, radius, ids, o_ii, d_ii = (
            ii_global[hit],
            radius[hit],
            ids[hit],
            o_ii[hit],
            d_ii[hit],
        )
        ii = np.searchsorted(local_nodes, ii_global)
        wall = o_ii + radius[:, None] * d_ii
        normal = shell.normals[ids].copy()
        normal *= np.where(_dot(normal, d_ii) > 0, -1.0, 1.0)[:, None]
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
        wi_global = np.concatenate(stencil) if stencil else np.empty(0, int)
        if len(wi_global):
            in_loc = np.isin(wi_global, local_nodes)
            wi_global = wi_global[in_loc]
            wp = np.vstack(points)[in_loc]
            wn = np.vstack(directions)[in_loc]
            wi = np.searchsorted(local_nodes, wi_global)
            weight = 32 / np.bincount(wi, minlength=len(local_nodes))[wi] ** 0.6
        else:
            wi = np.empty(0, int)

        def energy(q):
            y = x_loc.copy()
            y[local_movable] += scale * q.reshape(-1, 3)
            u = y - goal_loc
            loss, g = 0.007 * np.sum(u * u), 0.014 * u
            v = y[a_loc] - y[b_loc]
            norm = np.linalg.norm(v, axis=1)
            elong = norm - np.clip(norm, 0.83 * length, 1.22 * length)
            loss += 4 * (elong @ elong) + 0.10 * np.sum((v - fiber) ** 2)
            dv = (8 * elong)[:, None] * unit(v) + 0.20 * (v - fiber)
            _add(g, a_loc, dv)
            _add(g, b_loc, -dv)
            a0, b0, c0 = y[f_loc].transpose(1, 0, 2)
            signed = _dot(np.cross(b0 - a0, c0 - a0), normals)
            residual = np.minimum(0, (signed - 0.05 * rest_area) / width)
            bad = residual < 0
            loss += 35 * (residual @ residual)
            n = normals[bad] * (70 * residual[bad] / width[bad])[:, None]
            for ids_b, v0 in zip(f_loc[bad].T, (b0 - c0, c0 - a0, a0 - b0)):
                _add(g, ids_b, np.cross(v0[bad], n))
            for nodes_c, p_c, n_c, k_c, slack in (
                ((iv,), pv, nv, 20, gap),
                ((a_loc[ie], b_loc[ie]), pe, ne, 4, 0.5 * gap),
                (f_loc[it].T, pt, nt, 4, 0.5 * gap),
                ((ii,), wall, normal, 8 * (0.05 + 0.95 * room), (1 + layers) * room * gap),
            ):
                if not len(p_c):
                    continue
                center = sum(y[j] for j in nodes_c) / len(nodes_c)
                residual = np.minimum(0, _dot(center - p_c, n_c) - slack)
                loss += np.sum(k_c * residual**2)
                correction = (2 * k_c * residual / len(nodes_c))[:, None] * n_c
                for j in nodes_c:
                    _add(g, j, correction)
            if len(wi):
                residual = np.minimum(0, _dot(y[wi] - wp, wn) - 0.8 * gap)
                loss += np.sum(weight * residual**2)
                _add(g, wi, (2 * weight * residual)[:, None] * wn)
            return loss / scale**2, g[local_movable].ravel() / scale

        fit = minimize(
            energy,
            np.zeros(3 * int(local_movable.sum())),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": 16, "maxcor": 5, "ftol": 1e-6},
        )
        x[movable] += fit.x.reshape(-1, 3) * scale
        yield exterior(x.copy(), movable)
