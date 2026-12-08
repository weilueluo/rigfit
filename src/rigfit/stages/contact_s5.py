"""Welded, mode-aware rest contact. Similarities for solids; local/global ARAP for cloth."""

from dataclasses import replace

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

from rigfit.core.bvh import Surface
from rigfit.core.topology import edges, graph, unit, vertex_normals, weld, welded_surface
from rigfit.core.transforms import so3_exp, so3_log
from rigfit.core.types import ContactReport

from ._contact_geometry import Field, carrier, lift, signed_at, wall_pairs
from ._contact_proxy import proxy
from ._contact_support import RigidManifold, rigid_probes, warm_start
from .contact import S2, _rotations

__all__ = ["S5"]

_RIGID = {"rigid", "paired_rigid", "single_boot", "hinge", "socket", "cap"}


def _limited(v, radius):
    return v * np.minimum(1, radius / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-30))


def _subset(a, n):
    return a[np.linspace(0, len(a) - 1, min(len(a), n), dtype=int)]


class _Samples:
    """Linear interpolation stencils with persistent row IDs for the unilateral multipliers."""

    def __init__(self, x, f):
        self.n, self.e = len(x), edges(f)
        i = np.arange(len(x))
        self.ids = np.vstack((np.stack((i, i, i), axis=1), self.e[:, [0, 1, 1]], f))
        self.weights = np.repeat(
            [[1.0, 0, 0], [0.5, 0.5, 0], [1 / 3] * 3], [len(x), len(self.e), len(f)], axis=0
        )
        self.matrix = sparse.csr_matrix(
            (self.weights.ravel(), (np.repeat(np.arange(len(self.ids)), 3), self.ids.ravel())),
            shape=(len(self.ids), len(x)),
        )
        self.matrix.eliminate_zeros()

    def query(self, field, x, gap, dual=None, active=None):
        selected = np.ones(len(x), bool) if active is None else active
        rows = np.flatnonzero(selected)
        sd, normal = field.sample(x[rows])
        need = np.full(len(self.ids), -np.inf)
        n = np.zeros((len(need), 3))
        need[rows], n[rows] = gap[rows] - sd, normal
        ids = self.ids[self.n :]
        ix = np.flatnonzero(selected[ids].any(1)) + self.n
        centers = np.einsum("ni,nij->nj", self.weights[ix], x[self.ids[ix]])
        reach = np.linalg.norm(x[self.ids[ix]] - centers[:, None], axis=2)
        g = self.matrix @ gap
        # A clear vertex farther than its distance to the sample plus the
        # desired gap certifies clearance there by the distance Lipschitz bound.
        upper = (
            np.min(
                np.where(
                    selected[self.ids[ix]], need[self.ids[ix]] - gap[self.ids[ix]] + reach, np.inf
                ),
                axis=1,
            )
            + g[ix]
        )
        keep = upper > -(dual[ix] if dual is not None else 0)
        ix = ix[keep]
        sd, n[ix] = field.sample(centers[keep])
        need[ix] = g[ix] - sd
        return need, n


def _rigid_loss(need):
    p = np.maximum(need, 0) ** 2
    k = max(1, p.shape[-1] // 16)
    return (
        np.partition(p, -k, axis=-1)[..., -k:].mean(axis=-1)
        + 2 * p.mean(axis=-1)
        + 0.1 * p.max(axis=-1)
        + 0.025 * np.maximum(0.0, -need.max(axis=-1)) ** 2
    )


def _rigid_seed(field, rest, pivot, gap, scale, limit, fixed, preferred):
    """Probe a bounded trust region before linearizing a nonconvex signed-distance field."""
    p = _subset(rest, 192) - pivot
    basis = np.linalg.svd(p, full_matrices=False)[2]
    directions = np.vstack((basis, -basis, np.eye(3), -np.eye(3), unit(preferred)))
    poses = [(np.zeros(3), np.zeros(3), s) for s in (1.0, 1.15, 1.35, 0.88)]
    if not fixed:
        poses += [
            (frac * limit * d, np.zeros(3), s)
            for d in directions
            for frac in (0.5, 1.0)
            for s in (1.0, 1.2)
        ]
    poses += [(np.zeros(3), a * d, 1.0) for d in basis for a in (-np.pi / 12, np.pi / 12)]
    q = np.vstack([pivot + t + s * (p @ so3_exp(r).T) for t, r, s in poses])
    sd, _ = field.ordered_sample(q)
    cost = _rigid_loss((gap - sd.reshape(len(poses), -1)) / scale)
    cost += [1e-5 * ((t / scale) @ (t / scale) + r @ r + np.log(s) ** 2) for t, r, s in poses]
    return [poses[i] for i in np.argsort(cost)[:3]]


def _rigid_fit(field, rest, faces, pivot, gap, scale, iterations, fixed, preferred):
    e = edges(faces)
    manifold = RigidManifold(field, rest, faces, pivot, gap)
    limit = max(0.10 * scale, 2.5 * max(0.0, -field.sample(rest)[0].min()))
    angles, shift, size = np.zeros(3), np.zeros(3), 1.0
    witness_weight = 0.0

    def transformed(p):
        return pivot + shift + size * ((p - pivot) @ so3_exp(angles).T)

    def evaluate():
        q, need, normal, hits = manifold.query(so3_exp(angles), shift, size)
        need /= scale
        # Witness rows have variable multiplicity. Score vertex clearance
        # independently so that adding intersections cannot dilute a deep residual.
        energy = _rigid_loss(need[: len(rest)]) + witness_weight * hits
        if len(need) > len(rest):
            energy += _rigid_loss(need[len(rest) :])
        energy += 1e-6 * ((shift / scale) @ (shift / scale) + angles @ angles + np.log(size) ** 2)
        return energy, need, normal, (q - pivot - shift) / scale, hits

    state = evaluate()
    initial = state[-1]
    witness_weight = state[0] / max(1.0, initial, np.sqrt(len(faces)))
    state = (state[0] + witness_weight * initial, *state[1:])
    if state[1].max() > gap / scale or initial:
        options = [(state, shift, angles, size)]
        seed = np.vstack((_subset(rest, 768), _subset(pivot + scale * state[3][len(rest) :], 384)))
        shift, angles, size = _rigid_seed(field, seed, pivot, gap, scale, limit, fixed, preferred)[
            0
        ]
        if shift.any() or angles.any() or size != 1:
            options.append((evaluate(), shift, angles, size))
        state, shift, angles, size = min(options, key=lambda a: a[0][0])
    step, damping = 0, 1.0
    for step in range(1, max(12, 2 * iterations) + 1):
        energy, need, n, lever, hits = state
        active = need > 0
        if not active.any():
            if -need.max() < 1e-6 and not hits:
                break
            active = need >= need.max() - 0.1 * abs(need.max())
        h, d = n[active], lever[active]
        jac = np.column_stack((h, np.cross(d, h), np.sum(d * h, axis=1)))
        if fixed:
            jac[:, :3] = 0
        wt = np.maximum(0.1, np.abs(need[active]) / max(np.max(np.abs(need[active])), 1e-30)) ** 2
        wt /= wt.sum()
        reg = np.array([1e-6] * 3 + [5e-6] * 3 + [1e-5])
        jtw = jac.T * wt
        params = np.r_[shift / scale, angles, np.log(size)]
        change = np.linalg.solve(jtw @ jac + np.diag(reg), jtw @ need[active] - reg * params)
        old_t, old_r, old_s = shift, angles, size
        shift = _limited(old_t + damping * scale * change[:3], limit)
        angles = _limited(so3_log(so3_exp(damping * change[3:6]) @ so3_exp(old_r)), np.pi / 12)
        size = np.clip(old_s * np.exp(np.clip(damping * change[6], -1, 1)), 0.88, 1.35)
        if (
            max(
                np.linalg.norm(shift - old_t) / scale,
                np.linalg.norm(angles - old_r),
                abs(size - old_s),
            )
            < 1e-7
        ):
            break
        trial = evaluate()
        if trial[0] < energy:
            state = trial
            damping = min(1.0, 2 * damping)
        else:
            shift, angles, size = old_t, old_r, old_s
            damping *= 0.5
            if damping < 0.1:
                break
    out = transformed(rest)
    if initial or state[1].max() > 1e-6:
        probes = rigid_probes(
            field,
            out,
            e,
            faces,
            pivot,
            shift,
            size,
            gap,
            limit,
            preferred,
            fixed,
            (pivot + shift + scale * state[3], scale * state[1], state[2], state[-1]),
        )
        if probes is not None:
            options, needs = probes
            cost = _rigid_loss(needs / scale) + [
                1e-5 * ((t / scale) @ (t / scale) + np.log(s) ** 2) for t, s in options
            ]
            old_t, old_s = shift, size
            shift, size = options[np.argmin(cost)]
            if np.any(shift != old_t) or size != old_s:
                trial = evaluate()
                if trial[0] < state[0]:
                    out, state = transformed(rest), trial
                else:
                    shift, size = old_t, old_s
    return (
        out,
        step,
        {
            "initial_crossings": initial,
            "similarity_scale": float(size),
            "translation_m": shift.tolist(),
            "rotation_deg": float(np.rad2deg(np.linalg.norm(angles))),
            "rotation_vector": angles.tolist(),
            "translation_limit_m": limit,
            "objective": float(state[0]),
        },
    )


def _strain_limit(rest, x, e, repeats=2):
    a, b = e.T
    length = np.linalg.norm(rest[a] - rest[b], axis=1)
    median = max(np.median(length), np.finfo(float).tiny)
    weights = median / np.maximum(length, 0.1 * median)
    degree = np.maximum(1e-12, np.bincount(e.ravel(), np.repeat(weights, 2), minlength=len(x)))[
        :, None
    ]
    for _ in range(repeats):
        delta = x[a] - x[b]
        dist = np.linalg.norm(delta, axis=1)
        corr = (weights * (dist - np.clip(dist, 0.85 * length, 1.25 * length)))[:, None] * unit(
            delta
        )
        move = np.zeros_like(x)
        np.add.at(move, a, -corr)
        np.add.at(move, b, corr)
        x += 0.5 * move / degree
    return x


def _elastic(field, rest, f, gap, iterations, tolerance):
    anchor_pose = warm_start(field, rest, f, gap)
    x = anchor_pose.copy()
    samples = _Samples(x, f)
    e = samples.e
    a, b = e.T
    depth = np.maximum(0, gap - field.sample(rest)[0])
    length = np.linalg.norm(rest[a] - rest[b], axis=1)
    # A deep contact needs a displacement field smooth over its depth, not
    # over one triangle. This also keeps refinement from softening the cloth.
    h = np.maximum(length, max(np.median(length) / 4, tolerance))
    stiffness = 1 + ((depth[a] + depth[b]) / (2 * h)) ** 2
    adj = sparse.csr_matrix(
        (np.tile(stiffness, 2), (np.r_[a, b], np.r_[b, a])), shape=(len(x), len(x))
    )
    degree = np.asarray(adj.sum(1)).ravel()
    lap = sparse.diags(degree) - adj
    dual = np.zeros(len(samples.ids))
    rho = 4.0
    for step in range(iterations):
        need, normal = samples.query(field, x, gap, dual)
        if need.max() <= tolerance:
            return x, step
        active = need + dual > 0
        p = samples.matrix[active]
        band = np.asarray(p.T @ np.ones(active.sum())).ravel() > 0
        band |= need[: len(x)] >= -2 * gap
        anchor = np.where(band, 0.12, 3.0)
        rot = _rotations(rest, x, e, stiffness)
        delta = rest[a] - rest[b]
        rotated = 0.5 * np.einsum("nij,nj->ni", rot[a] + rot[b], delta)
        ratio = np.linalg.norm(x[a] - x[b], axis=1) / np.maximum(
            np.linalg.norm(delta, axis=1), tolerance
        )
        adapt = (band[a] | band[b]) * 0.5 * (np.clip(ratio, 0.85, 1.25) - 1)
        d = rotated * (stiffness * (1 + adapt))[:, None]
        rhs = anchor[:, None] * anchor_pose
        np.add.at(rhs, a, d)
        np.add.at(rhs, b, -d)
        q = p @ x
        push = (need[active] + dual[active])[:, None] * normal[active]
        rhs += rho * (p.T @ (q + field.support(q, push, gap.min())))
        lhs = lap + sparse.diags(anchor) + rho * (p.T @ p)
        x = _strain_limit(rest, spsolve(lhs.tocsc(), rhs), e)
        next_rho = min(64.0, 1.3 * rho)
        dual = (rho / next_rho) * np.maximum(0, dual + need)
        rho = next_rho
    return x, iterations


def _witness_moves(field, x, f, nodes, points, obstacles, gap, tolerance):
    """A long chord can tunnel even with clear ends. Escape across, not along, its triangle."""
    normals = vertex_normals(x, f)
    out = np.zeros_like(points)
    for i, surface in enumerate(field.surfaces):
        selected = obstacles == i
        if not selected.any():
            continue
        p = points[selected]
        ids = nodes[selected]
        hit = surface.closest(p)
        ds = signed_at(surface, p, hit, tolerance)
        outward = unit(p - hit.points) * np.where(ds < 0, -1.0, 1.0)[:, None]
        near = abs(ds) < tolerance
        outward[near] = hit.normals[near]
        # On a resolved patch translate the whole simplex above its local
        # obstacle support plane, not just the (zero-depth) intersection.
        height = np.einsum("nij,nj->ni", hit.points[:, None] - x[ids], outward).max(1)
        plane = (np.maximum(height, 0) + gap + tolerance)[:, None] * outward
        span = np.linalg.norm(np.ptp(x[ids], axis=1), axis=1)
        chord = height > np.maximum(2 * gap, 0.3 * span)
        out[selected] = plane
        if not chord.any():
            continue
        p, ids = p[chord], ids[chord]
        n = unit(normals[ids].sum(1))
        missing = ~n.any(1)
        n[missing] = surface.closest(p[missing]).normals
        n[~n.any(1)] = [0, 0, 1]
        # Prefer the nearest exit; break ties using oriented material normals.
        exits = []
        for dr in (n, -n):
            start = p + tolerance * dr
            inside = signed_at(surface, start, surface.closest(start), 0.05 * tolerance) < 0
            t = np.zeros(len(p))
            if inside.any():
                t[inside] = surface.rays(start[inside], dr[inside])
            exits.append(t)
        reverse = exits[1] + tolerance < exits[0]
        dist = np.minimum(*exits)
        dist = np.where(np.isfinite(dist), dist, 0)
        use = np.flatnonzero(selected)[chord]
        shorter = dist < height[chord]
        out[use[shorter]] = ((dist + gap + tolerance)[:, None] * np.where(reverse[:, None], -n, n))[
            shorter
        ]
    return field.support(points, out, gap)


def _ccd(field, x, move, active, diagnostics):
    """Bounded point/triangle trajectory audit of the actual moving contact patch, not a certificate."""
    try:
        from ipctk import TightInclusionCCD
    except ImportError:
        return
    ids = np.flatnonzero(active & np.any(move != 0, axis=1))
    if not len(ids):
        return
    ccd = TightInclusionCCD(max_iterations=64)
    budget = 48
    for i, s in enumerate(field.surfaces):
        if not budget:
            break
        patch = _subset(ids, max(1, budget // (len(field.surfaces) - i)))
        budget -= len(patch)
        end = x[patch] + move[patch]
        hit = s.closest(end)
        for i, j, q in zip(patch, hit.faces, end):
            tri = s.mesh.vertices[s.mesh.faces[j]]
            touched, _ = ccd.point_triangle_ccd(x[i], *tri, q, *tri)
            diagnostics["ccd_tests"] += 1
            diagnostics["ccd_hits"] += int(touched)


def _restore_walls(x, outer, carrier_rest, carrier_faces, mapping, offset):
    r = _rotations(carrier_rest, outer, edges(carrier_faces))
    x[:] = outer[mapping] + np.einsum("nij,nj->ni", r[mapping], offset)


def _polish(field, rest, x, faces, gap, walls, carrier_data, tol, info):
    samples = _Samples(x, faces)
    adj = graph(faces, len(x))
    degree = np.maximum(1, np.asarray(adj.sum(1)).ravel())[:, None]
    g = np.full(len(x), gap)
    active = None
    for sweep in range(4):
        need, n = samples.query(field, x, g, active=active)
        bad = need > tol
        count, nodes, points, obs = field.audit(x, faces, samples.e, active)
        if not sweep:
            info["pre_polish_crossings"] = count
        if not (bad.any() or count):
            break
        p = samples.matrix[bad]
        goals = field.support(p @ x, n[bad] * need[bad, None], gap)
        push = p.T @ goals
        mass = np.asarray(p.sum(0)).ravel()
        if count:
            dr = _witness_moves(field, x, faces, nodes, points, obs, gap, tol)
            for ids in nodes.T:
                np.add.at(push, ids, dr)
                np.add.at(mass, ids, 1)
        contact = mass > 0
        push /= np.maximum(mass, 1e-12)[:, None]
        move = push.copy()
        for _ in range(3):
            avg = adj @ move / degree
            move = np.where(contact[:, None], 0.55 * push + 0.45 * avg, 0.75 * avg)
        # Bound local displacement gradients, rather than discarding an entire
        # update because a remote edge did not improve.
        a, b = samples.e.T
        lengths = np.linalg.norm(rest[a] - rest[b], axis=1)
        radius = (
            np.bincount(samples.e.ravel(), np.repeat(lengths, 2), minlength=len(x))[:, None]
            / degree
        )
        avg = adj @ move / degree
        move = np.where(
            np.any(move != 0, axis=1)[:, None], avg + _limited(move - avg, 0.25 * radius), move
        )
        if sweep == 0:
            _ccd(field, x, move, contact, info)
        new = x + move
        neighborhood = np.any(move != 0, axis=1)
        patch_edges = samples.e[neighborhood[samples.e].any(1)]
        if len(patch_edges):
            new = _strain_limit(rest, new, patch_edges, repeats=6)
        if sweep >= 2 and len(goals):
            # Smoothing a sharp fold can undo its entire unilateral move.
            # Restore only the missing normal displacement on active stencils;
            # leave tangential smoothing and all remote vertices intact.
            direction = unit(goals)
            weight = np.asarray(p.sum(0)).ravel()
            for _ in range(3):
                deficit = np.maximum(0, np.einsum("ni,ni->n", goals - p @ (new - x), direction))
                new += (p.T @ (deficit[:, None] * direction)) / np.maximum(weight[:, None], 1e-12)
        if len(walls):
            cr, cf, mapping, off, rep = carrier_data
            outer = new[rep].copy()
            a, b = walls.T
            inner = np.linalg.norm(move[b], axis=1) > np.linalg.norm(move[a], axis=1)
            outer[mapping[a[inner]]] = x[a[inner]] + move[b[inner]]
            _restore_walls(new, outer, cr, cf, mapping, off)
        active = np.any(new != x, axis=1)
        active |= (adj @ active.astype(float)) > 0
        x = new
        info["polish_sweeps"] += 1
    return x


class S5:
    """Mode-aware welded clearance with exact rest audits on the exported topology."""

    def solve(self, ctx, part, placement):
        mesh = placement.mesh
        w = weld(mesh.vertices, mesh.faces, tolerance=mesh.extent * 1e-6)
        rigid = part.mode in _RIGID
        try:
            import open3d  # noqa: F401

            if not rigid and len(w.faces) > 25_000:
                import fast_simplification  # noqa: F401
        except ImportError as exc:
            welded = replace(placement, mesh=mesh.with_vertices(w.vertices[w.inverse]))
            result = S2().solve(ctx, part, welded)
            return replace(
                result, diagnostics={**result.diagnostics, "solver": "S2", "fallback": str(exc)}
            )

        previous = getattr(self, "_previous", {})
        current = {}
        for m in ctx.colliders:
            if m in previous:
                current[m] = previous[m]
            else:
                obstacle = welded_surface(m)
                current[m] = (Surface(obstacle), edges(obstacle.faces))
        self._previous = current
        field = Field(
            ctx.colliders, ctx.target, part.over, tuple(current[m] for m in ctx.colliders)
        )
        gap = ctx.scale * ctx.config.gap_ratio
        tol = max(1e-6 * ctx.scale, np.finfo(float).tiny)
        x = w.vertices.copy()
        n_iter = ctx.config.contact_iterations
        info = {"solver": "S5", "rigid": rigid, "ccd_tests": 0, "ccd_hits": 0, "polish_sweeps": 0}
        if rigid:
            labels = np.zeros(len(x), int)
            if placement.vertex_joints is not None:
                labels = placement.vertex_joints[w.first]
            elif placement.instances:
                for k, (lo, hi, _) in enumerate(placement.instances):
                    labels[w.inverse[lo:hi]] = k
            elif part.mode == "paired_rigid":
                _, labels = connected_components(graph(w.faces, len(x)), directed=False)
            info["instances"] = []
            steps = 0
            for label in np.unique(labels):
                ids = np.flatnonzero(labels == label)
                f = w.faces[labels[w.faces[:, 0]] == label]
                if not len(f):
                    continue
                pivot = ctx.target.center if part.mode in ("hinge", "socket") else x[ids].mean(0)
                x[ids], used, report = _rigid_fit(
                    field,
                    x[ids],
                    np.searchsorted(ids, f),
                    pivot,
                    gap,
                    ctx.scale,
                    n_iter,
                    part.mode in ("hinge", "socket"),
                    pivot - ctx.target.center,
                )
                steps = max(steps, used)
                info["instances"].append(report)
            info["initial_crossings"] = sum(i["initial_crossings"] for i in info["instances"])
        else:
            pairs = wall_pairs(w, part.wall_pairs)
            cr, cf, mapping, thickness = carrier(w, pairs)
            pv, pf, owner = proxy(cr, cf)
            coarse = len(pv) != len(cr) or not np.array_equal(pf, cf)
            pg = thickness[cKDTree(cr).query(pv)[1]] if coarse else thickness
            info.update(wall_pairs=len(pairs), proxy_faces=len(pf), used_proxy=coarse)
            e = edges(w.faces)
            info["initial_crossings"] = field.audit(x, w.faces, e)[0]
            y, steps = _elastic(field, pv, pf, pg + gap, n_iter, tol)
            outer = lift(pv, y, pf, cr, owner) if coarse else y
            off = w.vertices - cr[mapping]
            rep = (
                np.arange(len(cr))
                if not len(pairs)
                else np.flatnonzero(~np.isin(np.arange(len(x)), pairs[:, 1]))
            )
            if len(pairs):
                _restore_walls(x, outer, cr, cf, mapping, off)
            else:
                x = outer.copy()
            x = _polish(
                field, w.vertices, x, w.faces, gap, pairs, (cr, cf, mapping, off, rep), tol, info
            )
        samples = _Samples(x, w.faces)
        need, _ = samples.query(field, x, np.full(len(x), gap))
        violation = max(0.0, float(need.max()))
        attrs = dict(mesh.attributes)
        if "NORMAL" in attrs or "TANGENT" in attrs:
            frame = _rotations(w.vertices, x, samples.e)[w.inverse]
            for key in ("NORMAL", "TANGENT"):
                if key in attrs:
                    old = attrs[key]
                    rotated = unit(np.einsum("nij,nj->ni", frame, old[:, :3]))
                    attrs[key] = (
                        np.column_stack((rotated, old[:, 3])) if key == "TANGENT" else rotated
                    )
        result = replace(mesh, vertices=x[w.inverse], attributes=attrs)
        info["rest_crossings"] = field.count(result)
        info["converged"] = info["rest_crossings"] == 0 and violation <= tol
        return ContactReport(result, steps, violation, info)
