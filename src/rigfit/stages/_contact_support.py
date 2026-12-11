"""Coherent unilateral initial displacements on a material graph."""

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.sparse.linalg import factorized

from rigfit.core.topology import edges, unit
from rigfit.core.types import Mesh

from ._contact_geometry import _damp_inversions, contact_sample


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


def _height_budget(fiber, length, direction):
    """Symmetric height differences that keep |fiber + dh * direction| in its band."""
    parallel = abs(fiber @ direction)
    squared = np.einsum("ni,ni->n", fiber, fiber)
    upper = np.maximum(0, (1.25 * length) ** 2 - squared)
    lower = np.maximum(0, squared - (0.85 * length) ** 2)
    tiny = np.finfo(float).tiny
    stretch = upper / np.maximum(tiny, np.sqrt(parallel**2 + upper) + parallel)
    compress = lower / np.maximum(tiny, parallel + np.sqrt(np.maximum(0, parallel**2 - lower)))
    return np.minimum.reduce(
        (0.35 * length, stretch, np.where(parallel**2 < lower, np.inf, compress))
    )


def press_witnesses(field, rest, x, faces, e, adjacency, walls, gap, *, initial_audit=None):
    """Resolve crossing strips by moving coherent material outward, never back towards rest."""
    a, b = e.T
    length = np.linalg.norm(rest[a] - rest[b], axis=1)
    reach = max(2 * gap, 0.05 * np.ptp(rest, axis=0).max())
    links = np.vstack((e, walls)) if len(walls) else e
    tied = np.zeros(len(e), bool)
    if len(walls):
        i, j = np.sort(walls, axis=1).T
        tied = np.isin(a.astype(np.int64) * len(x) + b, i.astype(np.int64) * len(x) + j)
    if initial_audit is not None:
        hits, nodes, points, obstacles = initial_audit
    else:
        hits, nodes, points, obstacles = field.audit(x, faces, e)
    sd, normal = None, None
    single_obs = len(field.surfaces) == 1
    for _ in range(8):
        if not hits:
            break
        prev_hits = hits
        ids = np.unique(nodes)
        if sd is None:
            sd, normal = field.ordered_sample(x)
        inside = np.maximum(0, -sd)
        _, labels = connected_components(adjacency[ids][:, ids], directed=False)
        all_ids = np.ones(len(ids), bool)
        corners = np.searchsorted(ids, nodes)
        outward = np.zeros_like(points)
        for i in np.unique(obstacles):
            mask = obstacles == i
            outward[mask] = field.surfaces[i].closest(points[mask]).normals
        h_plane = (
            np.maximum(0, np.einsum("nki,ni->nk", points[:, None] - x[nodes], outward).max(1)) + gap
        )
        clusters = np.argsort(-np.bincount(labels), kind="stable")[:4]
        samples = [contact_sample(s, x[ids])[:2] for s in field.surfaces]
        fiber = x[a] - x[b]
        accepted = False
        trials = [(all_ids, unit(normal[ids].mean(0)))]
        for cluster in clusters:
            local = labels == cluster
            if not local.all():
                trials.append((local, unit(outward[local[corners].any(1)].mean(0))))
        trials.append((all_ids, unit((x[ids] - rest[ids]).mean(0))))
        dv_cur = np.abs(sd) if single_obs else None
        for mask, direction in trials:
            if not direction.any():
                continue
            d = np.broadcast_to(direction, (len(ids), 3))
            height = _support_height(field, x[ids], d, reach, gap, samples)
            # A chord can graze an obstacle even with all of its corners
            # outside. Press its whole local stencil past the witness plane.
            cos = outward @ direction
            forward = (cos > 0.25) & (h_plane <= reach * cos)
            np.maximum.at(
                height, corners[forward].ravel(), np.repeat(h_plane[forward] / cos[forward], 3)
            )
            if not height[mask].any():
                continue
            budget = _height_budget(fiber, length, direction)
            budget[tied] = 0  # An explicit lining link may also be an existing rim edge.
            budget = np.r_[budget, np.zeros(len(walls))]
            # A saturated edge (and each paired lining) translates as one;
            # it does not throttle an existing displacement anywhere else.
            h = _envelope(len(x), links, budget, ids[mask], height[mask])
            moving = h > 0
            old = inside[moving]
            for fraction in (1, 0.5):
                proposed = x.copy()
                proposed[moving] += fraction * h[moving, None] * direction
                proposed = _damp_inversions(x, proposed, rest, faces)
                changed = np.any(proposed != x, axis=1)
                if not changed.any():
                    continue
                sd_prop = sd.copy()
                normal_prop = normal.copy()
                sd_upd, n_upd = field.ordered_sample(proposed[changed])
                sd_prop[changed] = sd_upd
                normal_prop[changed] = n_upd
                depth = np.maximum(0, -sd_prop[moving])
                if (
                    np.count_nonzero(depth) > np.count_nonzero(old)
                    or depth.max() > old.max() + 2 * gap
                    or np.linalg.norm(depth) > np.linalg.norm(old) + np.sqrt(len(old)) * gap
                ):
                    continue
                dv_prop = np.abs(sd_prop) if single_obs else None
                if int(changed.sum()) * 2 < len(x):
                    old_local = field.audit(x, faces, e, active=changed, vertex_dist=dv_cur)[0]
                    new_local = field.audit(proposed, faces, e, active=changed, vertex_dist=dv_prop)[
                        0
                    ]
                    if hits - old_local + new_local >= hits:
                        continue
                count, next_nodes, q, obs = field.audit(proposed, faces, e, vertex_dist=dv_prop)
                if count < hits:
                    hits, nodes, x, accepted = count, next_nodes, proposed, True
                    points, obstacles = q, obs
                    sd, normal = sd_prop, normal_prop
                    break
            if accepted:
                break
        if not accepted:
            break
        if len(faces) > 25_000 and prev_hits > 200 and (prev_hits - hits) < max(8, prev_hits // 100):
            break
    return x


def warm_start(field, rest, faces, gap):
    """Choose a low-strain material escape before independently linearizing closest points.

    Across a medial axis the nearest two exits can point in opposite directions.
    Test coherent translations, anatomical radial and surface-normal fields.
    Propagate local exit depths along the material graph before scoring the
    resulting pose for clearance, displacement and relative material strain.
    """
    gap = np.broadcast_to(gap, (len(rest),))
    sd, normals = field.ordered_sample(rest)
    need = np.maximum(0, gap - sd)
    if not need.any():
        return rest.copy()
    e = edges(faces)
    adjacency = sparse.csr_matrix((np.ones(len(e), bool), e.T), shape=(len(rest),) * 2)
    count, labels = connected_components(adjacency, directed=False)
    if count == 1:
        return _warm_component(field, rest, faces, gap, need, normals, e)
    result = rest.copy()
    face_labels = labels[faces[:, 0]]
    for label in np.unique(labels[need > 0]):
        vertices = np.flatnonzero(labels == label)
        f = np.searchsorted(vertices, faces[face_labels == label])
        result[vertices] = _warm_component(
            field, rest[vertices], f, gap[vertices], need[vertices], normals[vertices], edges(f)
        )
    return result


def _warm_component(field, rest, faces, gap, need, normals, e):
    ids = np.flatnonzero(need > 0)
    reach = min(2 * need.max(), 0.08 * field.surfaces[0].scale)
    if not len(e):
        step = field.support(rest, normals * need[:, None], gap.min())
        trial = rest + unit(step) * np.minimum(np.linalg.norm(step, axis=1), reach)[:, None]
        improves = np.maximum(0, gap - field.ordered_sample(trial)[0]) < need
        return np.where(improves[:, None], trial, rest)
    length = np.linalg.norm(rest[e[:, 0]] - rest[e[:, 1]], axis=1)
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

    initial = field.count(Mesh(rest, faces))
    initial_cost = energy(need)
    best_key, best = (initial, initial_cost), rest.copy()
    proposals = []

    def consider(candidate):
        offset = candidate - rest
        move = np.any(offset != 0, axis=1)
        residual = need.copy()
        residual[move] = np.maximum(0, gap[move] - field.ordered_sample(candidate[move])[0])
        change = np.linalg.norm(candidate[e[:, 0]] - candidate[e[:, 1]], axis=1) - length
        strain = change / np.maximum(length, np.finfo(float).tiny)
        cost = (
            energy(residual) + 0.25 * np.mean(offset * offset) + np.mean((need.max() * strain) ** 2)
        )
        if cost < initial_cost:
            proposals.append((float(cost), candidate))

    for direction in candidates:
        d = np.broadcast_to(direction, rest.shape)
        if not d[ids].any(1).all():
            continue
        h = _support_height(field, rest[ids], d[ids], reach, gap[ids], samples)
        if not h.any():
            continue
        offset = _envelope(len(rest), e, 0.25 * length, ids, h)[:, None] * d
        consider(
            _damp_inversions(rest, _strain_limit(rest, rest + offset, e, repeats=4), rest, faces)
        )
        if direction.ndim == 1 and initial:
            # A broad coherent overlap can need an isometric escape; a height
            # gradient should not be mandatory where it would fold thin sheets.
            consider(rest + np.quantile(h[h > 0], 0.95) * direction)
    if initial:
        # A radial stretch is orientation preserving even across the medial
        # axis, unlike independent nearest-normal displacements on two flanks.
        arm = rel - (rel @ field.axis)[:, None] * field.axis
        jac = np.einsum("ni,ni->n", arm[ids], normals[ids])
        facing = jac > 0
        if facing.any():
            rate = np.clip(
                np.quantile(need[ids][facing] / jac[facing], 0.85),
                0,
                min(0.25, reach / max(np.linalg.norm(arm, axis=1).max(), 1e-30)),
            )
            consider(rest + rate * arm)

        # Diffuse *vectors*, not just scalar heights. Opposing pressure on a
        # folded sheet then varies over the contact depth, not over one edge.
        a, b = e.T
        spacing = (
            np.maximum(length, np.median(length[length > 0]) / 4)
            if (length > 0).any()
            else np.ones(len(e))
        )
        radius = max(np.quantile(need[ids], 0.75), np.median(spacing))
        weight = (radius / spacing) ** 2
        adj = sparse.csr_matrix(
            (np.tile(weight, 2), (np.r_[a, b], np.r_[b, a])), shape=(len(rest),) * 2
        )
        solve = factorized((sparse.diags(1 + np.asarray(adj.sum(1)).ravel()) - adj).tocsc())
        current = rest
        for _ in range(6):
            sd, n = field.ordered_sample(current)
            depth = np.maximum(0, gap - sd)
            step = field.support(current, n * depth[:, None], gap.min())
            delta = solve(step)
            trial = (
                current
                + delta
                * np.minimum(
                    1,
                    (0.04 * field.surfaces[0].scale)
                    / np.maximum(np.linalg.norm(delta, axis=1), 1e-30),
                )[:, None]
            )
            travel = trial - rest
            trial = (
                rest
                + travel
                * np.minimum(1, reach / np.maximum(np.linalg.norm(travel, axis=1), 1e-30))[:, None]
            )
            current = _damp_inversions(current, trial, rest, faces)
        consider(current)
    for cost, candidate in sorted(proposals, key=lambda row: row[0])[:4]:
        key = field.count(Mesh(candidate, faces)), cost
        if key < best_key:
            best_key, best = key, candidate
    return best
