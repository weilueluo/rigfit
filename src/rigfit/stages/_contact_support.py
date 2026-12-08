"""Coherent unilateral initial displacements on a material graph."""

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import dijkstra

from rigfit.core.bvh import Surface
from rigfit.core.predicates import crossing_pairs
from rigfit.core.topology import edges, unit
from rigfit.core.types import Mesh

from ._contact_geometry import _intercepts, contact_sample


def _span(x, cells):
    return np.linalg.norm(np.ptp(x[cells], axis=1), axis=1)


def _witnesses(a, e, da, es, b, db, fs, eps):
    # Distance to a set is 1-Lipschitz. An intersecting simplex cannot have a
    # vertex farther from the opposite surface than its diameter. Include the
    # native closest-point precision band before exact closed-set predicates.
    ei = np.flatnonzero(np.max(abs(da[e]), axis=1) <= es + eps)
    fi = np.flatnonzero(np.max(abs(db[b.faces]), axis=1) <= fs + eps)
    if not len(ei) or not len(fi):
        return
    patch = Mesh(b.vertices, b.faces[fi])
    for i, j in crossing_pairs(a, e[ei], patch):
        yield ei[i], fi[j]


class RigidManifold:
    """All vertices, moving exact witnesses and reciprocal constraints on material inside a part."""

    def __init__(self, field, rest, faces, pivot, gap):
        self.field, self.rest, self.faces, self.pivot, self.gap = field, rest, faces, pivot, gap
        self.source = Surface(Mesh(rest, faces))
        self.e = edges(faces)
        self.spans = _span(rest, self.e), _span(rest, faces)
        self.obstacle_spans = [
            (_span(s.mesh.vertices, e), _span(s.mesh.vertices, s.mesh.faces))
            for s, e in zip(field.surfaces, field.edges)
        ]

    def query(self, rotation, shift, scale):
        center = self.pivot + shift
        x = center + scale * ((self.rest - self.pivot) @ rotation.T)
        moving = Mesh(x, self.faces)
        lo, hi = x.min(0), x.max(0)
        positions, reciprocal, witnesses = [], [], 0
        minimum, normals = np.full(len(x), np.inf), np.zeros_like(x)
        for surface, oe, (low, high), (oes, ofs) in zip(
            self.field.surfaces, self.field.edges, self.field.bounds, self.obstacle_spans
        ):
            margin = self.spans[1].max() * scale + self.gap
            lower = np.linalg.norm(np.maximum(0, np.maximum(low - x, x - high)), axis=1)
            mask = (lower <= margin) | (lower < minimum)
            if not surface.is_watertight:
                mask[:] = True
            sd = np.full(len(x), np.inf)
            ids = np.flatnonzero(mask)
            if len(ids):
                sd[ids], normal, _ = contact_sample(surface, x[ids])
                keep = sd[ids] < minimum[ids]
                use = ids[keep]
                minimum[use], normals[use] = sd[use], normal[keep]
            if np.any(hi + self.gap < low) or np.any(lo - self.gap > high):
                continue
            ov = surface.mesh.vertices
            eps = 16 * np.finfo(np.float32).eps * max(surface.scale, scale * self.source.scale)
            margin = max(self.gap, ofs.max()) + eps
            inside_box = ((ov >= lo - margin) & (ov <= hi + margin)).all(axis=1)
            back = np.full(len(ov), np.inf)
            if inside_box.any():
                lp = (ov[inside_box] - center) @ rotation / scale + self.pivot
                dist, n, material = contact_sample(self.source, lp)
                back[inside_box] = dist * scale
                bad = dist * scale < self.gap
                if bad.any():
                    q = center + scale * ((material[bad] - self.pivot) @ rotation.T)
                    reciprocal.append((q, self.gap - dist[bad] * scale, -n[bad] @ rotation.T))
            for reverse in (False, True):
                if reverse:
                    a, e, b = surface.mesh, oe, moving
                    pairs = _witnesses(a, e, back, oes, b, sd, self.spans[1] * scale, eps)
                else:
                    a, e, b = moving, self.e, surface.mesh
                    pairs = _witnesses(a, e, sd, self.spans[0] * scale, b, back, ofs, eps)
                for ei, fi in pairs:
                    seg, tri = a.vertices[e[ei]], b.vertices[b.faces[fi]]
                    witnesses += len(ei)
                    positions.extend((_intercepts(seg, tri), (tri if reverse else seg).mean(1)))
        minimum, normals = self.field.order(x, minimum, normals)
        rows = [(x, self.gap - minimum, normals), *reciprocal]
        if positions:
            p = np.vstack(positions)
            sd, n = self.field.ordered_sample(p)
            rows.append((p, self.gap - sd, n))
        p, need, n = zip(*rows)
        return np.vstack(p), np.concatenate(need), np.vstack(n), witnesses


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


def rigid_probes(field, x, e, faces, pivot, shift, size, gap, limit, preferred, fixed, contacts):
    """Generate bounded corrections from the *current* full-resolution contact manifold."""
    points, need, n, hits = contacts
    bad = np.flatnonzero(need > field.surfaces[0].scale * 1e-6)
    if not len(bad) and not hits:
        return None

    def evenly(p, count):
        return p[np.linspace(0, len(p) - 1, min(len(p), count), dtype=int)]

    bad = np.unique(np.r_[evenly(bad, 384), bad[np.argsort(need[bad])[-128:]]])
    patch = np.vstack((points[bad], evenly(points[len(x) :], 384)))
    guard = np.vstack((evenly(x, 512), x[evenly(e, 256)].mean(1), x[evenly(faces, 256)].mean(1)))
    probe = np.vstack((patch, guard))
    options = [(shift, size)]
    lever = points[bad] - pivot - shift
    jac = np.einsum("ni,ni->n", n[bad], lever)
    for sign, bound in ((1.0, 1.35), (-1.0, 0.88)):
        if (sign * jac > 0).any():
            good = sign * jac > 0
            change = np.max(need[bad][good] / abs(jac[good]))
            options.append((shift, np.clip(size * (1 + sign * change), 0.88, 1.35)))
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
