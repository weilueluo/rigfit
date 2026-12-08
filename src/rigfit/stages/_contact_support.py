"""Coherent unilateral initial displacements on a material graph."""

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import dijkstra

from rigfit.core.topology import edges, unit


def _envelope(n, e, lengths, ids, heights):
    """Least nonnegative graph-Lipschitz majorant of the proposed contact depths."""
    peak = heights.max(initial=0.0)
    if not peak:
        return np.zeros(n)
    a, b = e.T
    sources = np.full(len(ids), n)
    graph = sparse.csr_matrix(
        (np.r_[lengths, lengths, peak - heights], (np.r_[a, b, sources], np.r_[b, a, ids])),
        shape=(n + 1, n + 1),
    )
    distance = dijkstra(graph, indices=n, directed=True, limit=peak)[:n]
    return np.maximum(0.0, peak - distance)


def _support_height(field, p, d, reach, gap):
    """Visible support in a bounded column; do not jump to a remote anatomical feature."""
    origins = p + reach * d
    height = np.zeros(len(p))
    for surface in field.surfaces:
        t, fi = surface.raycast(origins, -d)
        cosine = np.einsum("ni,ni->n", d, surface.normals[fi])
        h = reach - t + gap / np.maximum(cosine, 0.25)
        height = np.maximum(height, np.where(cosine > 0, np.minimum(h, reach), 0.0))
    return height


def rigid_probes(field, x, e, faces, pivot, shift, size, gap, limit, preferred, fixed):
    """Generate bounded corrections from the *current* full-resolution contact manifold."""
    need, n = field.ordered_sample(x)
    need = gap - need
    _, nodes, hits, _ = field.audit(x, faces, e)
    bad = np.flatnonzero(need > field.surfaces[0].scale * 1e-6)
    if not len(bad) and not len(hits):
        return None

    def evenly(p, count):
        return p[np.linspace(0, len(p) - 1, min(len(p), count), dtype=int)]

    bad = np.unique(np.r_[evenly(bad, 384), bad[np.argsort(need[bad])[-128:]]])
    patch = np.vstack((x[bad], evenly(hits, 384), x[evenly(np.unique(nodes), 256)]))
    guard = np.vstack((evenly(x, 512), x[evenly(e, 256)].mean(1), x[evenly(faces, 256)].mean(1)))
    probe = np.vstack((patch, guard))
    options = [(shift, size)]
    lever = x[bad] - pivot - shift
    jac = np.einsum("ni,ni->n", n[bad], lever)
    for sign, bound in ((1.0, 1.25), (-1.0, 0.95)):
        if (sign * jac > 0).any():
            good = sign * jac > 0
            change = np.max(need[bad][good] / abs(jac[good]))
            options.append((shift, np.clip(size * (1 + sign * change), 0.95, 1.25)))
        options.append((shift, bound))
    if not fixed:
        mean = (need[bad, None] * n[bad]).sum(0)
        basis = np.linalg.svd(x - x.mean(0), full_matrices=False)[2]
        dirs = unit(np.vstack((mean, preferred, shift, *basis, *-basis, np.eye(3), -np.eye(3))))
        seen = []
        for d in dirs:
            if not d.any() or any(d @ prior > 0.995 for prior in seen):
                continue
            seen.append(d)
            along = shift @ d
            reach = np.sqrt(max(0, limit * limit - shift @ shift + along * along)) - along
            if reach <= gap * 1e-4:
                continue
            h = _support_height(field, patch, np.broadcast_to(d, patch.shape), reach, gap)
            if h.max() > 0:
                options.append((shift + min(h.max() + gap * 1e-3, reach) * d, size))
    q = np.vstack([pivot + t + (s / size) * (probe - pivot - shift) for t, s in options])
    violations = (gap - field.ordered_sample(q)[0]).reshape(len(options), -1)
    return options, violations


def warm_start(field, rest, faces, gap):
    """Choose a low-strain material escape before independently linearizing closest points.

    Across a medial axis the nearest two exits can point in opposite directions.
    Test coherent translations and an anatomical radial field. Propagating the
    signed depth on the material graph moves nearby folds together and leaves
    remote regions exactly at rest.
    """
    sd, normals = field.ordered_sample(rest)
    need = np.maximum(0, gap - sd)
    ids = np.flatnonzero(need > 0)
    if not len(ids):
        return rest.copy()
    e = edges(faces)
    length = np.linalg.norm(rest[e[:, 0]] - rest[e[:, 1]], axis=1)
    reach = max(2.2 * need.max(), 0.06 * field.surfaces[0].scale)
    rel = rest - field.center
    radial = unit(rel - (rel @ field.axis)[:, None] * field.axis)
    preferred = unit(np.average(normals[ids], weights=need[ids], axis=0))
    basis = np.linalg.svd(rest - rest.mean(0), full_matrices=False)[2]
    candidates = [preferred, unit(rel.mean(0)), *basis, *-basis, radial]

    # Score the deepest contact as well as its measure. A candidate cannot
    # win just by smoothing out one tiny but deeply intersecting component.
    def energy(n):
        return np.mean(n * n) + np.max(n) ** 2 / 16

    best_cost, best = energy(need), rest.copy()
    for direction in candidates:
        d = np.broadcast_to(direction, rest.shape)
        if not d[ids].any(1).all():
            continue
        h = _support_height(field, rest[ids], d[ids], reach, gap[ids])
        offset = _envelope(len(rest), e, 0.25 * length, ids, h)[:, None] * d
        move = np.any(offset != 0, axis=1)
        if not move.any():
            continue
        candidate = rest + offset
        residual = need.copy()
        residual[move] = np.maximum(0, gap[move] - field.ordered_sample(candidate[move])[0])
        change = np.linalg.norm(candidate[e[:, 0]] - candidate[e[:, 1]], axis=1) - length
        cost = energy(residual) + 0.0025 * np.mean(offset * offset) + np.mean(change * change)
        if cost < best_cost:
            best_cost, best = cost, candidate
    return best
