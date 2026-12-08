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
    """Keep a proposed displacement local without scaling back the entire garment.

    On overstretched material, upper/lower graph-distance cones bound the slope of
    each displacement coordinate. Their median with zero is Lipschitz, preserves
    an untouched vertex exactly, and cannot amplify or reverse a proposed move.
    """
    a, b = e.T
    length = np.linalg.norm(rest[a] - rest[b], axis=1)
    deformed = np.linalg.norm(x[a] - x[b], axis=1)
    if not np.any((deformed < 0.85 * length) | (deformed > 1.25 * length)):
        return x
    n = len(x)
    source = np.full(n, n)
    budget = 0.15 * length / np.sqrt(3)
    graph = sparse.csr_matrix(
        (np.r_[budget, budget, np.zeros(n)], (np.r_[a, b, source], np.r_[b, a, np.arange(n)])),
        shape=(n + 1, n + 1),
    )
    start = graph.indptr[n]
    displacement = x - rest
    for v in displacement.T:
        if not np.any(v):
            continue
        low, high = v.min(), v.max()
        graph.data[start:] = v - low
        lower = low + dijkstra(graph, indices=n, directed=True)[:n]
        graph.data[start:] = high - v
        upper = high - dijkstra(graph, indices=n, directed=True)[:n]
        v[:] = np.clip(
            np.maximum(lower, np.minimum(0.0, upper)), np.minimum(0.0, v), np.maximum(0.0, v)
        )
    return rest + displacement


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
