"""Fit previously draped material between its supports and a rigid shell's lining."""

from dataclasses import replace

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu

from rigfit.core.predicates import count_crossings
from rigfit.core.topology import edges, face_normals, unit, weld

from ._contact_geometry import Field, _damp_inversions, contact_sample
from ._contact_lining import relax_lining
from ._contact_support import _envelope, _strain_limit, _support_height
from .contact import _rotations


def _origins(shell, axis, heights):
    """Interpolate centers of actual transverse slices, independent of vertex density."""
    points = shell.mesh.vertices
    along = points @ axis
    a, b = edges(shell.mesh.faces).T
    side = unit(np.cross(axis, np.eye(3)[np.abs(axis).argmin()]))
    basis = np.stack((side, np.cross(axis, side)))
    cross = points @ basis.T
    knots = along.min() + np.linspace(0.01, 0.99, 32) * np.ptp(along)
    centers, samples, sections = [], [], []
    for k in knots:
        ids = (along[a] < k) != (along[b] < k)
        i, j = a[ids], b[ids]
        if len(i):
            t = (k - along[i]) / (along[j] - along[i])
            section = cross[i] + t[:, None] * (cross[j] - cross[i])
            centers.append((section.min(0) + section.max(0)) / 2)
            samples.append(k)
            sections.append(section)
    if not samples:
        return None
    centers, samples = np.array(centers), np.array(samples)
    central = np.median(centers, axis=0)
    good = []
    for section in sections:
        angle = np.sort(np.arctan2(*(section - central)[:, ::-1].T))
        good.append(np.diff(np.r_[angle, angle[0] + 2 * np.pi]).max() < np.pi)
    # A rim corner or a lone shoulder strap cannot locate the cavity axis.
    if any(good):
        centers, samples = centers[good], samples[good]
    centerline = np.column_stack([np.interp(heights, samples, c) for c in centers.T])
    return centerline @ basis + heights[:, None] * axis


def _spread(need, edge, lengths):
    """Least nonnegative majorant with bounded material gradient (a geodesic taper)."""
    ids = np.flatnonzero(need > 0)
    return _envelope(len(need), edge, lengths, ids, need[ids]) if len(ids) else need


def _outside(surface, x, direction, gap):
    """A nearest triangle may be inside another overlapping body primitive. Find an exterior exit."""
    gap = np.broadcast_to(gap, (len(x),))
    for _ in range(3):
        sd, normal, _ = contact_sample(surface, x)
        ids = np.flatnonzero(sd < gap - surface.scale * 1e-7)
        if not len(ids):
            return
        x[ids] += (gap[ids] - sd[ids])[:, None] * normal[ids]
    sd, normal, _ = contact_sample(surface, x)
    ids = np.flatnonzero(sd < gap - surface.scale * 1e-6)
    if not len(ids):
        return
    p = x[ids]
    reach = 2 * np.linalg.norm(np.ptp(surface.bounds, axis=0)) + gap.max()
    best = np.full(len(p), np.inf)
    for d in (direction[ids], normal[ids], *np.eye(3), *-np.eye(3)):
        dr = np.broadcast_to(d, p.shape).copy()
        dr[~dr.any(1)] = [1, 0, 0]
        t, f = surface.raycast(p + reach * dr, -dr)
        cosine = np.abs(np.einsum("ni,ni->n", dr, surface.normals[f]))
        distance = reach - t + 1.01 * gap[ids] / np.maximum(cosine, 0.1)
        valid = (distance >= 0) & (distance < best)
        q = p[valid] + distance[valid, None] * dr[valid]
        good = surface.signed_distance(q) >= gap[ids[valid]] - surface.scale * 1e-6
        j = np.flatnonzero(valid)[good]
        best[j], x[ids[j]] = distance[j], q[good]


def _solve_spd(a_csr, b, *, x0=None, tol=1e-5, maxiter=200):
    """Exact splu on small systems; warm-started Jacobi block-PCG on large SPD Laplacians."""
    if a_csr.shape[0] <= 4000:
        return splu(a_csr.tocsc()).solve(b)
    inv_diag = (1.0 / np.maximum(a_csr.diagonal(), 1e-12))[:, None]
    x = b * inv_diag if x0 is None else np.array(x0, dtype=float, copy=True)
    r = b - a_csr @ x
    bnorm = np.maximum(np.linalg.norm(b, axis=0), 1e-12)
    if float((np.linalg.norm(r, axis=0) / bnorm).max()) <= tol:
        return x
    z = r * inv_diag
    p = z.copy()
    rz = np.sum(r * z, axis=0, keepdims=True)
    for it in range(1, maxiter + 1):
        ap = a_csr @ p
        pap = np.maximum(np.sum(p * ap, axis=0, keepdims=True), 1e-30)
        alpha = rz / pap
        x += alpha * p
        r -= alpha * ap
        if it % 5 == 0 and float((np.linalg.norm(r, axis=0) / bnorm).max()) <= tol:
            return x
        z = r * inv_diag
        rz_new = np.sum(r * z, axis=0, keepdims=True)
        p = z + (rz_new / np.maximum(rz, 1e-30)) * p
        rz = rz_new
    if float((np.linalg.norm(r, axis=0) / bnorm).max()) <= 1e-3:
        return x
    return splu(a_csr.tocsc()).solve(b)


def yield_under_shell(ctx, part, contact, shell, axis, *, outer_layers=0, material=None):
    """Return contact on the original render topology, using welded material constraints."""
    mesh = contact.mesh
    w = weld(mesh.vertices, mesh.faces, tolerance=mesh.extent * 1e-6)
    rest, edge = w.vertices, edges(w.faces)
    height, rim = rest @ axis, shell.mesh.vertices @ axis
    rows = np.flatnonzero((height >= rim.min()) & (height <= rim.max()))
    if not len(rows):
        return contact
    origin = _origins(shell, axis, height)
    if origin is None:
        return contact
    vec = rest - origin
    radius = np.linalg.norm(vec, axis=1)
    direction = unit(vec)
    rows = rows[radius[rows] > shell.scale * 1e-8]
    # A cuff/sleeve island can be in the same height band but centered on a *different*
    # limb. A ray through the torso is not permission to drag that island through it.
    graph = sparse.csr_matrix((np.ones(len(edge)), edge.T), shape=(len(rest),) * 2)
    count, islands = connected_components(graph, directed=False)
    if count > 1:
        center = np.column_stack([np.bincount(islands, d) for d in vec.T])
        center /= np.bincount(islands)[:, None]
        away = unit(center)
        relative = shell.mesh.vertices - shell.mesh.vertices.mean(0)
        remote = np.zeros(count, bool)
        for i in np.flatnonzero(np.linalg.norm(center, axis=1) > 0.15 * shell.scale):
            reach = (relative @ away[i]).max()
            remote[i] = (
                np.linalg.norm(center[i]) > 0.85 * reach
                and (vec[islands == i] @ away[i]).max() > 1.4 * reach
            )
        rows = rows[~remote[islands[rows]]]
    wall, faces = shell.raycast(origin[rows], direction[rows])
    field = Field(ctx.colliders, ctx.target, part.over, gap=ctx.scale * ctx.config.gap_ratio)
    gap = field.gap
    floor = np.zeros(len(rows))
    substrate = floor.copy()
    for surface in field.surfaces:
        # A first hit from the axis can be buried in a second body primitive. Probe
        # back from the lining, not from beyond a distant arm.
        reach = np.where(np.isfinite(wall), wall, radius[rows]) + gap
        hit, ids = surface.raycast(
            origin[rows] + reach[:, None] * direction[rows], -direction[rows]
        )
        cosine = np.abs(np.einsum("ni,ni->n", surface.normals[ids], direction[rows]))
        floor = np.maximum(floor, reach - hit + gap / np.maximum(cosine, 0.25))
        substrate = np.maximum(substrate, reach - hit)
    cosine = np.abs(np.einsum("ni,ni->n", shell.normals[faces], direction[rows]))
    padding = (1 + outer_layers) * gap / np.maximum(cosine, 0.25)
    share = np.minimum(1, (wall - substrate) / np.maximum(floor - substrate + padding, 1e-30))
    share[wall <= substrate] = 1  # No corridor: honor the wearer and report residual contact.
    hi = wall - share * padding
    floor = substrate + share * (floor - substrate)
    body_gap = np.full(len(rest), gap)
    body_gap[rows] *= share
    covered = np.isfinite(wall)
    rows, hi, floor = rows[covered], hi[covered], floor[covered]
    # Follow the body where the shell itself intersects the substrate. Do not pull a
    # sleeve through its limb merely because a different wall was visible down the ray.
    goal = np.maximum(floor, hi - np.minimum(4 * gap, 0.4 * np.maximum(0, hi - floor)))
    need = np.zeros(len(rest))
    need[rows] = np.maximum(0, radius[rows] - goal)
    if not need.any() and not np.any(radius[rows] < floor):
        return contact
    # A triangle may straddle a rim although its far vertex has no ray hit. Hold the
    # first free material ring at the lip before tapering, so the face exits the opening.
    measured = np.zeros(len(rest), bool)
    measured[rows] = True
    for i, j in (edge.T, edge[:, ::-1].T):
        border = measured[i] & ~measured[j]
        np.maximum.at(need, j[border], need[i[border]])
    lengths = np.linalg.norm(rest[edge[:, 1]] - rest[edge[:, 0]], axis=1)
    pull = _spread(need, edge, 0.55 * lengths)
    lower = np.zeros(len(rest))
    lower[rows] = np.maximum(0, floor - (radius - pull)[rows])
    push = _spread(lower, edge, 0.65 * lengths)
    fitted_radius = radius + push - np.minimum(radius, pull)
    fitted_radius[rows] = np.clip(fitted_radius[rows], floor, np.maximum(floor, hi))
    x = rest + (fitted_radius - radius)[:, None] * direction
    valid = direction.any(1)
    escape = np.zeros(len(x))
    escape[valid] = _support_height(
        field, x[valid], direction[valid], 0.08 * ctx.scale, body_gap[valid]
    )
    x += _spread(escape, edge, 0.4 * lengths)[:, None] * direction
    for surface in field.surfaces:
        _outside(surface, x, direction, body_gap)
    # Screen local material rotations against the contact targets. Keep the hem fixed
    # beyond the taper, and keep both the covered rings and their rim stencils feasible.
    a, b = edge.T
    strength = (0.025 * ctx.scale / np.maximum(lengths, 0.002 * ctx.scale)) ** 2
    adj = sparse.csr_matrix((np.tile(strength, 2), (np.r_[a, b], np.r_[b, a])), shape=graph.shape)
    active = np.any(x != rest, axis=1)
    if not active.any():
        return contact
    lap = sparse.diags(np.asarray(adj.sum(1)).ravel()) - adj
    system = (sparse.eye(len(rest)) + lap).tocsr()[active][:, active].tocsr()
    small_solver = splu(system.tocsc()).solve if system.shape[0] <= 4000 else None
    goals = x.copy()
    border = (~measured) & (need > 0)
    cap = np.full(len(x), np.inf)
    cap[rows] = np.maximum(hi, floor)
    cap[border] = radius[border] - need[border]
    reference = rest if material is None else material.vertices[w.first]
    fixed = lap[active][:, ~active] @ rest[~active]
    active_edge_mask = active[edge].any(1)
    active_edges = edge[active_edge_mask]
    active_strength = strength[active_edge_mask]
    active_touch = np.zeros(len(rest), bool)
    active_touch[active_edges.ravel()] = True
    rot_edge_mask = active_touch[edge].any(1)
    rot_edges_global = edge[rot_edge_mask]
    rot_nodes = np.unique(rot_edges_global)
    rot_edges = np.searchsorted(rot_nodes, rot_edges_global)
    rot_strength = strength[rot_edge_mask]
    rot_a, rot_b = active_edges.T
    ra_loc = np.searchsorted(rot_nodes, rot_a)
    rb_loc = np.searchsorted(rot_nodes, rot_b)
    ref_loc = reference[rot_nodes]
    ref_diff = reference[rot_a] - reference[rot_b]
    for _ in range(8):
        rotations = _rotations(ref_loc, x[rot_nodes], rot_edges, rot_strength)
        desired = (
            0.5
            * np.einsum("nij,nj->ni", rotations[ra_loc] + rotations[rb_loc], ref_diff)
            * active_strength[:, None]
        )
        rhs = goals.copy()
        np.add.at(rhs, rot_a, desired)
        np.add.at(rhs, rot_b, -desired)
        b_rhs = rhs[active] - fixed
        x[active] = (
            small_solver(b_rhs)
            if small_solver is not None
            else _solve_spd(system, b_rhs, x0=x[active], tol=1e-5)
        )
        r = np.einsum("ni,ni->n", x - origin, direction)
        x -= np.maximum(0, r - cap)[:, None] * direction
        for surface in field.surfaces:
            _outside(surface, x, direction, body_gap)
    patch = edge[active[edge].any(1)]
    safe = x.copy()
    if len(patch):
        trial = _strain_limit(reference, x, patch, repeats=8)
        # A few long triangles can request an unbounded correction while most of
        # the material is already between two walls. Limit the material slide.
        step = trial - x
        trial = x + step * np.minimum(
            1,
            (gap + np.median(lengths))
            / np.maximum(np.linalg.norm(step, axis=1, keepdims=True), 1e-30),
        )
        trial[~active] = x[~active]
        x = _damp_inversions(x, trial, reference, w.faces)
        r = np.einsum("ni,ni->n", x - origin, direction)
        x -= np.maximum(0, r - cap)[:, None] * direction
    # Material relaxation slides points along the attachment. Recast their actual
    # rays rather than clamping them to the wall at the original azimuth.
    origins = _origins(shell, axis, x @ axis)
    radial = x - origins
    d = unit(radial)
    take = active & d.any(1)
    if count > 1:
        take &= ~remote[islands]
    ids = np.flatnonzero(take)
    wall, f = shell.raycast(origins[ids], d[ids])
    hit = np.isfinite(wall)
    ids, wall, f = ids[hit], wall[hit], f[hit]
    cos = np.abs(np.einsum("ni,ni->n", shell.normals[f], d[ids]))
    slack = (1 + outer_layers) * body_gap[ids] / np.maximum(0.25, cos)
    x[ids] -= np.maximum(0, np.linalg.norm(radial[ids], axis=1) - wall + slack)[:, None] * d[ids]
    for surface in field.surfaces:
        _outside(surface, x, d, body_gap)

    def audits(y):
        rendered = mesh.with_vertices(y[w.inverse])
        return np.array([field.count(rendered), count_crossings(rendered, shell.mesh)])

    orig_counts = audits(rest)
    counts, previous = audits(x), audits(safe)
    if np.any(counts > previous):
        x, counts = safe, previous
    if counts.any() and gap > 0:
        fiber = np.linalg.norm(reference[a] - reference[b], axis=1)
        measurable = fiber > 0
        area = face_normals(reference, w.faces, normalize=False)

        def shape(y):
            size = np.linalg.norm(y[a] - y[b], axis=1)[measurable]
            flips = np.einsum("ni,ni->n", area, face_normals(y, w.faces, normalize=False)) < 0
            return np.array([np.quantile(abs(size / fiber[measurable] - 1), 0.95), flips.sum()])

        def rays(y):
            o = _origins(shell, axis, y @ axis)
            return o, unit(y - o)

        def exterior(y, moving):
            _, dr = rays(y[moving])
            trial = y[moving]
            for surface in field.surfaces:
                _outside(surface, trial, dr, body_gap[moving])
            y[moving] = trial
            return y

        baseline, integrity = counts.copy(), shape(x)
        torso = ~remote[islands] if count > 1 else np.ones(len(rest), bool)
        for trial in relax_lining(
            field,
            shell,
            ctx.target,
            reference,
            x,
            w.faces,
            edge,
            active,
            torso,
            gap,
            outer_layers,
            rays,
            exterior,
        ):
            quality = shape(trial)
            if np.any(quality > integrity):
                continue
            collisions = audits(trial)
            if np.all(collisions <= baseline) and collisions.sum() < counts.sum():
                x, counts = trial, collisions
                if not counts.any():
                    break
    # Never let yielding under a tight shell blow up inner-body bleed-through crossings.
    body_limit = max(orig_counts[0] + 128, int(orig_counts[0] * 1.25))
    if orig_counts[0] > 0 and counts[0] > body_limit:
        best_x, best_c = rest, orig_counts
        for alpha in (0.75, 0.5, 0.25, 0.125):
            cand = _damp_inversions(rest, rest + alpha * (x - rest), reference, w.faces)
            c_cand = audits(cand)
            if c_cand[0] <= body_limit and c_cand.sum() <= counts.sum():
                best_x, best_c = cand, c_cand
                break
        if best_x is rest:
            return contact
        x, counts = best_x, best_c
    attrs = dict(mesh.attributes)
    if "NORMAL" in attrs or "TANGENT" in attrs:
        frames = _rotations(rest, x, edge)[w.inverse]
        for key in ("NORMAL", "TANGENT"):
            if key in attrs:
                old = attrs[key]
                rotated = unit(np.einsum("nij,nj->ni", frames, old[:, :3]))
                attrs[key] = rotated if key == "NORMAL" else np.column_stack((rotated, old[:, 3]))
    fitted = replace(mesh, vertices=x[w.inverse], attributes=attrs)
    violation = field.max_violation(x, edge, w.faces, gap)
    count, shell_count = map(int, counts)
    return replace(
        contact,
        mesh=fitted,
        max_violation_m=violation,
        diagnostics={
            **contact.diagnostics,
            "yielded_under": [*contact.diagnostics.get("yielded_under", ()), shell.mesh.name],
            "rest_crossings": count,
            "shell_crossings": shell_count,
            "converged": count == shell_count == 0 and violation <= ctx.scale * 1e-6,
        },
    )
