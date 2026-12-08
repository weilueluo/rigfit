"""Low-frequency material motion shared by a contact proxy and its fine surface."""

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from ._contact_geometry import _damp_inversions


def _lattice(points, spacing):
    q = (points - points.min(0)) / spacing
    cell = np.floor(q).astype(int)
    frac = q - cell
    corners = np.indices((2, 2, 2)).reshape(3, -1).T
    nodes, index = np.unique((cell[:, None] + corners).reshape(-1, 3), axis=0, return_inverse=True)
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
    links = np.unique(np.concatenate(links).reshape(-1, 2), axis=0)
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
    spacing = max(
        np.quantile(need[need > 0], 0.9),
        np.ptp(coarse, axis=0).max() / 16,
        np.median(sizes[sizes > 0]) if (sizes > 0).any() else 0,
    )
    extent = field.surfaces[0].scale
    bound = min(2 * need.max(), 0.08 * extent)
    interp, links = _lattice(np.vstack((coarse, fine)), spacing)
    control, prolong = interp[: len(coarse)], interp[len(coarse) :]
    stencils = samples.matrix @ control
    n = control.shape[1]
    i, j = links.T
    adj = sparse.csr_matrix((np.ones(2 * len(i)), (np.r_[i, j], np.r_[j, i])), shape=(n, n))
    lap = sparse.diags(np.asarray(adj.sum(1)).ravel()) - adj
    # Pin remote clear material, not the vertices that need to escape together.
    fixed = control[sd > bound]
    anchor = fixed.T @ fixed + sparse.eye(n) * 0.05
    u = np.zeros((n, 3))
    x = coarse
    stencil_gap = samples.matrix @ gap
    for _ in range(3 * iterations):
        q = samples.matrix @ x
        sd, normal = field.ordered_sample(q)
        active = sd < stencil_gap
        if not active.any():
            break
        p = stencils[active]
        push = field.support(
            q[active], normal[active] * (stencil_gap[active] - sd[active])[:, None], field.gap
        )
        rhs = p.T @ push - fixed.T @ (fixed @ u)
        h = p.T @ p + (4 * len(push) / n) * lap + anchor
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
