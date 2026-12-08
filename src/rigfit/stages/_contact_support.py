"""Coherent unilateral initial displacements on a material graph."""

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import dijkstra
from scipy.sparse.linalg import factorized

from rigfit.core.topology import edges, unit

from ._contact_geometry import contact_sample


def _strain_limit(rest, x, e, repeats=2, support=None):
    """Project material edge lengths without damping translations or pinning cloth to rest.

    Split the proximal problem into independent length-band projections and a
    sparse compatibility solve. Corrections are differences from the *proposed*
    pose. A disconnected clear panel or an isometric fold has zero right-hand side.
    """
    a, b = e.T
    fiber = rest[a] - rest[b]
    length = np.linalg.norm(fiber, axis=1)
    desired = x[a] - x[b]
    lo, hi = 0.85 * length, 1.25 * length
    dist = np.linalg.norm(desired, axis=1)
    if not ((dist < lo) | (dist > hi)).any():
        return x

    positive = length[length > 0]
    if not len(positive):
        return x
    spacing = np.median(positive)
    travel = np.linalg.norm(x - rest, axis=1)
    reach = max(spacing, np.quantile(travel[travel > 0], 0.95))
    weight = (reach / np.maximum(length, max(0.1 * spacing, np.finfo(float).tiny))) ** 2
    degree = np.bincount(e.ravel(), np.repeat(weight, 2), minlength=len(x))
    adj = sparse.csr_matrix((np.tile(weight, 2), (np.r_[a, b], np.r_[b, a])), shape=(len(x),) * 2)
    fidelity = 1.0
    if support is not None:
        # A mutually compatible contact patch should not be smoothed back into
        # its collider. A large, incompatible target is not a hard pin.
        compliance = np.minimum(1, 0.25 * length / np.maximum(abs(dist - length), 1e-12 * spacing))
        mean = np.bincount(e.ravel(), np.repeat(compliance, 2), minlength=len(x))
        count = np.bincount(e.ravel(), minlength=len(x))
        fidelity += np.minimum(support, count) * (mean / np.maximum(1, count)) ** 2
    solve = factorized((sparse.diags(fidelity + degree) - adj).tocsc())
    current, dual = desired, np.zeros_like(desired)
    for _ in range(repeats):
        trial = current + dual
        norm = np.linalg.norm(trial, axis=1)
        bad = (norm < lo) | (norm > hi)
        target = trial.copy()
        direction = unit(trial[bad])
        direction[norm[bad] == 0] = unit(fiber[bad][norm[bad] == 0])
        target[bad] = np.clip(norm[bad], lo[bad], hi[bad])[:, None] * direction
        error = (target - dual - desired) * weight[:, None]
        rhs = np.zeros_like(x)
        np.add.at(rhs, a, error)
        np.add.at(rhs, b, -error)
        correction = solve(rhs)
        current = desired + correction[a] - correction[b]
        dual += current - target
    return x + correction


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
    candidates = [preferred, unit(rel.mean(0)), *basis, *-basis, radial, normals]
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
        candidate = _strain_limit(rest, rest + offset, e, repeats=4)
        offset = candidate - rest
        move = np.any(offset != 0, axis=1)
        residual = need.copy()
        residual[move] = np.maximum(0, gap[move] - field.ordered_sample(candidate[move])[0])
        change = np.linalg.norm(candidate[e[:, 0]] - candidate[e[:, 1]], axis=1) - length
        strain = change / np.maximum(length, np.finfo(float).tiny)
        cost = (
            energy(residual) + 0.25 * np.mean(offset * offset) + np.mean((need.max() * strain) ** 2)
        )
        if cost < best_cost:
            best_cost, best = cost, candidate
    return best
