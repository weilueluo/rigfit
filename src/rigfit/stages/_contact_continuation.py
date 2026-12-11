"""Low-frequency material motion shared by a contact proxy and its fine surface."""

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from ._contact_geometry import _damp_inversions


def _unique_int_rows(arr, return_inverse=False):
    """Bit-exact equivalent of np.unique(arr, axis=0) for integer rows, via 1D hashable view."""
    a = np.ascontiguousarray(arr, dtype=np.int64)
    lo = a.min(0)
    span = a.max(0) - lo + 1
    if a.shape[1] == 3 and int(span[0]) * int(span[1]) * int(span[2]) < (1 << 62):
        s = a - lo
        keys = (s[:, 0] * int(span[1]) + s[:, 1]) * int(span[2]) + s[:, 2]
        if return_inverse:
            uniq, idx, inv = np.unique(keys, return_index=True, return_inverse=True)
            return a[idx], inv
        _, idx = np.unique(keys, return_index=True)
        return a[idx]
    if a.shape[1] == 2 and int(span[0]) * int(span[1]) < (1 << 62):
        s = a - lo
        keys = s[:, 0] * int(span[1]) + s[:, 1]
        if return_inverse:
            _, idx, inv = np.unique(keys, return_index=True, return_inverse=True)
            return a[idx], inv
        _, idx = np.unique(keys, return_index=True)
        return a[idx]
    return np.unique(a, axis=0, return_inverse=return_inverse)


def _lattice(points, spacing):
    q = (points - points.min(0)) / spacing
    cell = np.floor(q).astype(int)
    frac = q - cell
    corners = np.indices((2, 2, 2)).reshape(3, -1).T
    nodes, index = _unique_int_rows((cell[:, None] + corners).reshape(-1, 3), return_inverse=True)
    weight = np.prod(np.where(corners, frac[:, None], 1 - frac[:, None]), axis=2)
    interp = sparse.csr_matrix(
        (weight.ravel(), (np.repeat(np.arange(len(q)), 8), index.ravel())),
        shape=(len(q), len(nodes)),
    )
    cell_ids = np.unique(index.reshape(-1, 8), axis=0)
    links = []
    for axis in range(3):
        links.append(
            np.stack((cell_ids[:, corners[:, axis] == 0], cell_ids[:, corners[:, axis] == 1]), -1)
        )
    links = _unique_int_rows(np.concatenate(links).reshape(-1, 2))
    return interp, links


def _bound_gradient(u, links, spacing):
    """Limit differences in control displacements, not the translation of a whole patch."""
    i, j = links.T
    for _ in range(12):
        diff = u[j] - u[i]
        norm = np.linalg.norm(diff, axis=1)
        bad = norm > spacing / 4
        if not bad.any():
            return
        impulse = diff[bad] * (1 - (spacing / 4) / norm[bad])[:, None]
        rhs = np.zeros_like(u)
        np.add.at(rhs, i[bad], impulse)
        np.add.at(rhs, j[bad], -impulse)
        degree = np.bincount(links[bad].ravel(), minlength=len(u))
        u += rhs / np.maximum(2, degree)[:, None]


def continued_lift(field, coarse, fine, fine_faces, samples, gap, iterations):
    """A continuous, strain-limited alternative when a rotating-frame lift still crosses.

    Fit local geometric exit vectors at material stencils to trilinear control
    displacements. Nearby fine slivers then see the same smooth map rather than
    independent rotations, even at a proxy edge. This is a proposal, not an
    assumption that spatial neighbors always belong to the same material sheet.
    """
    sd = field.ordered_sample(coarse)[0]
    need = np.maximum(0, gap - sd)
    if not need.any():
        return fine
    a, b = samples.e.T
    sizes = np.linalg.norm(coarse[a] - coarse[b], axis=1)
    gap_med = float(np.median(gap)) if np.ndim(gap) else float(gap)
    spacing = max(
        np.quantile(need[need > 0], 0.75),
        np.ptp(coarse, axis=0).max() / 24,
        np.median(sizes[sizes > 0]) if (sizes > 0).any() else 0,
    )
    extent = field.surfaces[0].scale
    bound = min(1.5 * need.max() + 2 * gap_med, 0.075 * extent)
    interp, links = _lattice(np.vstack((coarse, fine)), spacing)
    control, prolong = interp[: len(coarse)], interp[len(coarse) :]
    stencils = samples.matrix @ control
    n = control.shape[1]
    i, j = links.T
    adj = sparse.csr_matrix((np.ones(2 * len(i)), (np.r_[i, j], np.r_[j, i])), shape=(n, n))
    lap = sparse.diags(np.asarray(adj.sum(1)).ravel()) - adj
    # Pin already-clear material close to its tight placement rather than letting
    # local penetration pushes diffuse outward across the entire silhouette.
    clear_margin = max(4 * gap_med, 0.025 * extent)
    fixed = control[sd > clear_margin]
    w_contact = 6.0
    w_pin = 2.0
    reg_eye = 0.04
    anchor = w_pin * (fixed.T @ fixed) + sparse.eye(n) * reg_eye
    u = np.zeros((n, 3))
    x = coarse
    stencil_gap = samples.matrix @ gap
    closed = all(s.is_watertight for s in field.surfaces)
    lip_eps = 16 * np.finfo(np.float32).eps * extent + 1e-9
    prev_q = None
    prev_sd = None
    prev_normal = None
    for _ in range(3 * iterations):
        q = samples.matrix @ x
        if prev_q is None or not closed:
            sd, normal = field.ordered_sample(q)
            prev_q = q.copy()
            prev_sd = sd.copy()
            prev_normal = normal.copy()
        else:
            move = np.linalg.norm(q - prev_q, axis=1)
            need_query = (prev_sd - move) < (stencil_gap + lip_eps)
            for k in field.over:
                reach = field.reach(k)
                lo, hi = field.bounds[k]
                need_query |= ((q >= lo - reach) & (q <= hi + reach)).all(1)
            if need_query.any():
                idx = np.flatnonzero(need_query)
                sd_sub, n_sub = field.ordered_sample(q[idx])
                prev_q[idx] = q[idx]
                prev_sd[idx] = sd_sub
                prev_normal[idx] = n_sub
            sd = prev_sd
            normal = prev_normal
        active = sd < stencil_gap
        if not active.any():
            break
        p = stencils[active]
        push = field.support(
            q[active], normal[active] * (stencil_gap[active] - sd[active])[:, None], field.gap
        )
        reg = 1.5 * len(push) / n
        rhs = (
            w_contact * (p.T @ push)
            - w_pin * (fixed.T @ (fixed @ u))
            - reg * (lap @ u)
            - reg_eye * u
        )
        h = w_contact * (p.T @ p) + reg * lap + anchor
        d = spsolve(h.tocsc(), rhs)
        u += (
            d * np.minimum(1, 0.04 * extent / np.maximum(np.linalg.norm(d, axis=1), 1e-30))[:, None]
        )
        u *= np.minimum(1, bound / np.maximum(np.linalg.norm(u, axis=1), 1e-30))[:, None]
        _bound_gradient(u, links, spacing)
        trial = coarse + control @ u
        if np.max(abs(trial - x)) < extent * 1e-6:
            break
        x = trial
    return _damp_inversions(fine, fine + prolong @ u, fine, fine_faces)
