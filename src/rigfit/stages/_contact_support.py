"""Coherent unilateral initial displacements on a material graph."""

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import dijkstra

from rigfit.core.topology import edges, unit

from ._contact_geometry import contact_sample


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


def strain_guard(rest, x, e):
    """Attenuate actual edge strain; allow isometric bending and preserve untouched material."""
    a, b = e.T
    p = rest[a] - rest[b]
    displacement = x - rest
    q = displacement[a] - displacement[b]
    ll = np.einsum("ni,ni->n", p, p)
    pq = np.einsum("ni,ni->n", p, q)
    qq = np.einsum("ni,ni->n", q, q)
    final = ll + 2 * pq + qq
    if not np.any((final < 0.85**2 * ll) | (final > 1.25**2 * ll)):
        return x

    # For equal endpoint attenuation t, |p+t*q|² is a scalar quadratic.
    # Find the first positive crossing of either inner bound. Reserve 5%
    # of each edge length for *differences* between endpoint attenuations.
    stretch, shrink = (1.20**2 - 1) * ll, (1 - 0.90**2) * ll
    den = np.sqrt(pq**2 + qq * stretch) + pq
    cap = np.minimum(1, np.divide(stretch, den, out=np.ones_like(ll), where=den > 0))
    cap[(ll == 0) & (qq > 0)] = 0
    disc = pq**2 - qq * shrink
    compress = (pq < 0) & (disc > 0)
    cap[compress] = np.minimum(
        cap[compress], shrink[compress] / (np.sqrt(disc[compress]) - pq[compress])
    )
    n = len(x)
    local = np.ones(n)
    np.minimum.at(local, a, cap)
    np.minimum.at(local, b, cap)
    ids = np.flatnonzero(local < 1)
    speed = np.linalg.norm(displacement, axis=1)
    speed = np.maximum(speed[a], speed[b])
    budget = np.divide(0.05 * np.sqrt(ll), speed, out=np.ones_like(ll), where=speed > 0)
    # The greatest graph-Lipschitz minorant of the safe local factors keeps
    # |t_a-t_b| * max(|u_a|, |u_b|) within that reserved edge budget.
    graph = sparse.csr_matrix(
        (np.r_[budget, budget, local[ids]], (np.r_[a, b, np.full(len(ids), n)], np.r_[b, a, ids])),
        shape=(n + 1, n + 1),
    )
    factor = np.minimum(1.0, dijkstra(graph, indices=n, directed=True, limit=1.0)[:n])
    reduced = factor < 1
    out = x.copy()
    out[reduced] = rest[reduced] + factor[reduced, None] * displacement[reduced]
    return out


def _support_height(field, p, d, reach, gap, samples=None):
    """First outward exit of material containing p, never a distant back-projected surface."""
    height = np.zeros(len(p))
    gap = np.broadcast_to(gap, height.shape)
    if samples is None:
        samples = [contact_sample(s, p)[:2] for s in field.surfaces]
    for surface, (sd, normal) in zip(field.surfaces, samples):
        need = gap - sd
        cap = np.minimum(reach, 4 * np.maximum(need, gap))
        cos = np.sum(d * normal, axis=1)
        near = (sd >= 0) & (need > 0) & (cos > 0)
        height[near] = np.maximum(
            height[near], np.minimum(cap[near], need[near] / np.maximum(cos[near], 0.25))
        )
        ids = np.flatnonzero(sd < 0)
        if len(ids):
            t, fi = surface.raycast(p[ids], d[ids])
            cos = np.sum(d[ids] * surface.normals[fi], axis=1)
            h = t + gap[ids] / np.maximum(cos, 0.25)
            valid = (cos > 0) & (h <= cap[ids])
            height[ids[valid]] = np.maximum(height[ids[valid]], h[valid])
    return height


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
    basis *= np.where(basis[np.arange(len(basis)), abs(basis).argmax(1)] < 0, -1, 1)[:, None]
    candidates = [preferred, unit(rel.mean(0)), *basis, *-basis, radial]
    samples = [contact_sample(s, rest[ids])[:2] for s in field.surfaces]

    # Score the deepest contact as well as its measure. A candidate cannot
    # win just by smoothing out one tiny but deeply intersecting component.
    def energy(n):
        return np.mean(n * n) + np.max(n) ** 2 / 16

    best_cost, best = energy(need), rest.copy()
    for direction in candidates:
        d = np.broadcast_to(direction, rest.shape)
        if not d[ids].any(1).all():
            continue
        h = _support_height(field, rest[ids], d[ids], reach, gap[ids], samples)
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
