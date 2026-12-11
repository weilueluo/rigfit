"""Welded, mode-aware rest contact. Similarities for solids; local/global ARAP for cloth."""

from dataclasses import replace

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

from rigfit.core.bvh import Surface
from rigfit.core.topology import edges, graph, unit, vertex_normals, weld, welded_surface
from rigfit.core.transforms import so3_exp
from rigfit.core.types import ContactReport, Mesh

from ._contact_continuation import continued_lift
from ._contact_geometry import (
    Field,
    _damp_inversions,
    _inverted_faces,
    carrier,
    lift,
    signed_at,
    wall_pairs,
)
from ._contact_proxy import proxy
from ._contact_rigid import fit_instances
from ._contact_support import _strain_limit, press_witnesses, warm_start
from ._placement_geometry import upper_axial_cap
from ._symmetry import Sagittal
from .contact import S2, _rotations

__all__ = ["S5"]

_RIGID = {"rigid", "paired_rigid", "single_boot", "hinge", "socket", "cap"}


def _enclosed(part, placement):
    return (
        part.mode == "single_boot"
        or part.enclose is True
        or placement.diagnostics.get("minimum_scale", 0) > 0
    )


def _limited(v, radius):
    return v * np.minimum(1, radius / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-30))


def _subset(a, n):
    return a[np.linspace(0, len(a) - 1, min(len(a), n), dtype=int)]


def _monotone_blend(rest, x, faces, counts, initial, field):
    """Stay feasible for each topology's own exact count, including split render seams."""
    end = counts(x)
    if np.all(end <= initial):
        return x
    best = rest
    sd = field.ordered_sample(_subset(rest, 2048))[0]
    best_key = (initial.sum(), np.maximum(0, field.gap - sd).mean())
    for alpha in (0.75, 0.5, 0.25, 0.1):
        trial = _damp_inversions(rest, rest + alpha * (x - rest), rest, faces)
        count = counts(trial)
        if np.all(count <= initial) and count.sum() <= best_key[0]:
            sd = field.ordered_sample(_subset(trial, 2048))[0]
            key = (count.sum(), np.maximum(0, field.gap - sd).mean())
            if key < best_key:
                best, best_key = trial, key
    return best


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
        sd, normal = field.ordered_sample(x[rows])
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
        sd, n[ix] = field.ordered_sample(centers[keep])
        need[ix] = g[ix] - sd
        return need, n


def _elastic(field, rest, f, gap, iterations, tolerance, standoff=None):
    x = warm_start(field, rest, f, gap)
    warm = x
    samples = _Samples(x, f)
    e = samples.e
    a, b = e.T
    depth = np.maximum(0, gap - field.sample(rest)[0])
    length = np.linalg.norm(rest[a] - rest[b], axis=1)
    # A deep contact needs a displacement field smooth over its depth, not
    # over one triangle. This also keeps refinement from softening the cloth.
    h = np.maximum(length, max(np.median(length) / 4, tolerance))
    stiffness = np.minimum(25, 1 + ((depth[a] + depth[b]) / (2 * h)) ** 2)
    adj = sparse.csr_matrix(
        (np.tile(stiffness, 2), (np.r_[a, b], np.r_[b, a])), shape=(len(x), len(x))
    )
    degree = np.asarray(adj.sum(1)).ravel()
    lap = sparse.diags(degree) - adj
    local_length = np.bincount(e.ravel(), np.repeat(length, 2), minlength=len(x)) / np.maximum(
        1, np.bincount(e.ravel(), minlength=len(x))
    )
    scale = field.surfaces[0].scale
    trust = np.minimum(
        np.minimum(np.maximum(1.5 * local_length, gap + 0.5 * depth), 2 * local_length + gap),
        0.04 * scale,
    )[:, None]
    dual = np.zeros(len(samples.ids))
    stencil_gap = samples.matrix @ gap
    rho = 4.0
    best_x = None
    best_count = None
    for step in range(iterations):
        need, normal = samples.query(field, x, gap, dual)
        if need.max() <= tolerance and (step or np.array_equal(x, rest)):
            break
        cap = np.minimum(3 * np.maximum(need, 0) + 4 * stencil_gap, 0.05 * scale)
        dual = np.minimum(dual, cap)
        active = need + dual > 0
        p = samples.matrix[active]
        support = np.asarray(p.sum(0)).ravel()
        band = support > 0
        band |= need[: len(x)] >= -2 * gap
        anchor = np.where(band, 0.12, 3.0)
        if standoff is not None and standoff.any():
            anchor = np.where(standoff & ~band, 2.0, anchor)
        rot = _rotations(rest, x, e, stiffness)
        delta = rest[a] - rest[b]
        rotated = 0.5 * np.einsum("nij,nj->ni", rot[a] + rot[b], delta)
        ratio = np.linalg.norm(x[a] - x[b], axis=1) / np.maximum(
            np.linalg.norm(delta, axis=1), tolerance
        )
        adapt = (band[a] | band[b]) * 0.5 * (np.clip(ratio, 0.85, 1.25) - 1)
        d = rotated * (stiffness * (1 + adapt))[:, None]
        rhs = anchor[:, None] * rest
        np.add.at(rhs, a, d)
        np.add.at(rhs, b, -d)
        q = p @ x
        depth_push = np.maximum(need[active], 0)[:, None] * normal[active]
        push = field.support(q, depth_push, gap.min())
        direction = np.where((need[active] > 0)[:, None], unit(push), normal[active])
        push += (dual[active] + np.minimum(need[active], 0))[:, None] * direction
        rhs += rho * (p.T @ (q + push))
        lhs = lap + sparse.diags(anchor) + rho * (p.T @ p)
        trial = spsolve(lhs.tocsc(), rhs)
        trial = _strain_limit(rest, x + _limited(trial - x, trust), e, repeats=4, support=support)
        x = _damp_inversions(x, x + _limited(trial - x, trust), rest, f, trust)
        next_rho = min(64.0, 1.3 * rho)
        dual = (rho / next_rho) * np.maximum(0, dual + need)
        rho = next_rho
        if (step + 1) % 5 == 0 and step + 1 < iterations:
            c = field.count(Mesh(x, f), e)
            if best_count is None or c < best_count:
                best_count = c
                best_x = x.copy()
            if c == 0:
                step += 1
                break
    else:
        step = iterations
    if not np.array_equal(x, rest):

        def counts(y):
            return np.array([field.count(Mesh(y, f), e)])

        end_count = counts(x)[0]
        if best_x is not None and best_count < end_count:
            x = best_x
            end_count = best_count
        if not np.array_equal(warm, rest) and counts(warm)[0] < end_count:
            x = warm
        x = _monotone_blend(rest, x, f, counts, counts(rest), field)
    return x, step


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
    a, b = samples.e.T
    lengths = np.linalg.norm(rest[a] - rest[b], axis=1)

    def quality(y, prev_x=None, prev_count=None, prev_sd=None):
        nonzero = lengths > 0
        strain = np.linalg.norm(y[a[nonzero]] - y[b[nonzero]], axis=1) / lengths[nonzero] - 1
        inv = int(_inverted_faces(rest, y, faces).sum())
        q_strain = np.quantile(abs(strain), 0.99) if len(strain) else 0
        if prev_x is not None:
            if inv > score[1] or q_strain > max(0.35, 1.3 * score[2]):
                return (score[0] + 1, inv, q_strain, np.inf), None, None
            changed = np.any(y != prev_x, axis=1)
            if not changed.any():
                return score, cached_audit, prev_sd
            if int(changed.sum()) * 2 < len(y):
                old_local = field.audit(
                    prev_x, faces, samples.e, active=changed, vertex_dist=np.abs(prev_sd)
                )[0]
                sd_cand = prev_sd.copy()
                sd_cand[changed] = field.ordered_sample(y[changed])[0]
                new_local = field.audit(
                    y, faces, samples.e, active=changed, vertex_dist=np.abs(sd_cand)
                )[0]
                if prev_count - old_local + new_local > score[0]:
                    return (prev_count - old_local + new_local, inv, q_strain, np.inf), None, None
                sd = sd_cand
            else:
                sd = prev_sd.copy()
                sd[changed] = field.ordered_sample(y[changed])[0]
        else:
            sd = field.ordered_sample(y)[0]
        audit_res = field.audit(y, faces, samples.e, vertex_dist=np.abs(sd))
        count, nodes, hits, obs = audit_res
        depth = np.maximum(0, gap - sd).max()
        if count:
            # Long edges can cross a small obstacle with *all* vertex distances
            # positive. Include the remaining normal exit at the exact witnesses.
            push = _witness_moves(field, y, faces, nodes, hits, obs, gap, tol)
            depth += np.linalg.norm(push, axis=1).mean()
        return (count, inv, q_strain, depth), audit_res, sd

    score, cached_audit, cached_sd = quality(x)
    info["pre_polish_crossings"] = score[0]

    def improves(trial):
        cross, inv, strain, pen = trial
        return (
            inv <= score[1]
            and strain <= max(0.35, 1.3 * score[2])
            and (cross, inv, pen) < (score[0], score[1], score[3])
        )

    for sweep in range(8):
        need, n = samples.query(field, x, g, active=active)
        bad = need > tol
        count, nodes, points, obs = cached_audit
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
        if sweep >= 2 and len(goals):
            direction = unit(goals)
            weight = np.asarray(p.sum(0)).ravel()
            progress = np.einsum("ni,ni->n", p @ (new - x), direction)
            deficit = np.clip(np.linalg.norm(goals, axis=1) - progress, 0, (p @ radius).ravel() / 4)
            local = (p.T @ (deficit[:, None] * direction)) / np.maximum(weight[:, None], 1e-12)
            new += 0.5 * (local + adj @ local / degree)
        if len(patch_edges):
            new = _strain_limit(rest, new, patch_edges, repeats=6, support=mass)
        if len(walls):
            cr, cf, mapping, off, rep = carrier_data
            outer = new[rep].copy()
            front, back = walls.T
            inner = np.linalg.norm(move[back], axis=1) > np.linalg.norm(move[front], axis=1)
            outer[mapping[front[inner]]] = x[front[inner]] + move[back[inner]]
            _restore_walls(new, outer, cr, cf, mapping, off)
        new = _damp_inversions(x, new, rest, faces)
        candidate, cand_audit, cand_sd = quality(new, x, score[0], cached_sd)
        if not improves(candidate):
            for alpha in (0.5, 0.25):
                trial = _damp_inversions(x, x + alpha * (new - x), rest, faces)
                candidate, cand_audit, cand_sd = quality(trial, x, score[0], cached_sd)
                if improves(candidate):
                    new = trial
                    break
            else:
                break
        score, cached_audit, cached_sd = candidate, cand_audit, cand_sd
        active = np.any(new != x, axis=1)
        active |= (adj @ active.astype(float)) > 0
        x = new
        info["polish_sweeps"] += 1
    if score[0]:
        trial = press_witnesses(
            field,
            rest,
            x,
            faces,
            samples.e,
            adj,
            walls,
            gap,
            initial_audit=cached_audit,
        )
        if trial is not x and improves(quality(trial, x, score[0], cached_sd)[0]):
            return trial
    return x


class S5:
    """Mode-aware welded clearance with exact rest audits on the exported topology."""

    yields_under_shell = True

    def _fallback(self, ctx, part, placement, w, reason):
        source = placement.mesh
        welded = replace(placement, mesh=source.with_vertices(w.vertices[w.inverse]))
        result = S2().solve(ctx, part, welded)
        gap = ctx.scale * ctx.config.gap_ratio
        field = Field(
            tuple(welded_surface(m) for m in ctx.colliders), ctx.target, part.over, gap=gap
        )

        def counts(y):
            return np.array(
                [field.count(Mesh(y, w.faces)), field.count(Mesh(y[w.inverse], source.faces))]
            )

        rest = w.vertices
        y = result.mesh.vertices[w.first]
        if part.mode in _RIGID:
            # S2 only proposes translations. Do not retain a solution that
            # needs independent, unchecked shifts of articulated instances.
            shift = y - rest
            plane = Sagittal(ctx)
            if part.mode in ("hinge", "socket", "paired_rigid", "single_boot") or not np.allclose(
                shift, shift[:1], rtol=0, atol=source.extent * 1e-10
            ):
                y = rest
            else:
                delta = shift.mean(0)
                if plane.centered(source):
                    delta -= (delta @ plane.side) * plane.side
                cap = upper_axial_cap(ctx) if _enclosed(part, placement) else None
                if cap is not None:
                    clearance = max(0, cap - np.quantile(rest[w.inverse] @ ctx.up, 0.98))
                    delta -= max(0, delta @ ctx.up - clearance) * ctx.up
                y = rest + _limited(delta, min(0.035 * source.extent, 0.035))
        else:
            y = _damp_inversions(rest, y, rest, w.faces)
        before = counts(rest)
        y = _monotone_blend(rest, y, w.faces, counts, before, field)
        fitted = welded.mesh.with_vertices(y[w.inverse])
        violation = field.max_violation(y, edges(w.faces), w.faces, gap)
        after = field.count(fitted)
        return ContactReport(
            fitted,
            result.iterations,
            violation,
            {
                **result.diagnostics,
                "solver": "S2",
                "fallback": reason,
                "initial_crossings": int(before[1]),
                "welded_initial_crossings": int(before[0]),
                "rest_crossings": after,
                "converged": after == 0 and violation <= ctx.scale * 1e-6,
            },
        )

    def _separate_peer(self, ctx, part, field, geom, sagittal, enclosed, gap, cap, rows):
        if getattr(self, "_body", None) is not ctx.body:
            self._body, self._peers = ctx.body, []
        key = (part.mode, enclosed)
        center = sagittal.center(geom)
        if abs(center @ sagittal.side - sagittal.mid) < 0.08 * geom.extent:
            return None
        preceding = {m.name for m in ctx.colliders[1:]} - set(part.over)
        for name, mode, other, site, q, sdf, report in self._peers:
            if (
                name not in preceding
                or key != mode
                or (center @ sagittal.side - sagittal.mid) * (site @ sagittal.side - sagittal.mid)
                >= 0
            ):
                continue
            if next(sagittal.groups([other, geom])) != (0, 1):
                continue
            probes = center + (q - site) @ sagittal.reflection
            if np.quantile(abs(field.ordered_sample(probes)[0] - sdf), 0.95) > 2 * gap:
                continue  # Asymmetric local supports call for independent fits.
            angle = -sagittal.reflection @ report["rotation_vector"]
            t = sagittal.reflection @ report["translation_m"]
            size = report["similarity_scale"]
            v = geom.vertices
            out = v + (v - v.mean(0)) @ (size * so3_exp(angle) - np.eye(3)).T + t
            if cap is not None and np.quantile(out[rows] @ ctx.up, 0.98) > cap:
                continue
            initial = field.count(geom)
            if field.count(Mesh(out, geom.faces)) <= initial:
                return (
                    out,
                    0,
                    dict(
                        report,
                        rotation_vector=angle.tolist(),
                        translation_m=t.tolist(),
                        initial_crossings=initial,
                        mirrored_attachment=True,
                    ),
                )
        return None

    def solve(self, ctx, part, placement):
        mesh = placement.mesh
        w = weld(mesh.vertices, mesh.faces, tolerance=mesh.extent * 1e-6)
        rigid = part.mode in _RIGID
        try:
            import open3d  # noqa: F401

            if not rigid and len(w.faces) > 25_000:
                import fast_simplification  # noqa: F401
        except ImportError as exc:
            return self._fallback(ctx, part, placement, w, str(exc))

        previous = getattr(self, "_previous", {})
        current = {}
        for m in ctx.colliders:
            if m in previous:
                current[m] = previous[m]
            else:
                obstacle = welded_surface(m)
                current[m] = (Surface.cached(obstacle), edges(obstacle.faces))
        self._previous = current
        gap = ctx.scale * ctx.config.gap_ratio
        field = Field(
            ctx.colliders, ctx.target, part.over, tuple(current[m] for m in ctx.colliders), gap
        )
        tol = max(1e-6 * ctx.scale, np.finfo(float).tiny)
        x = w.vertices.copy()
        n_iter = ctx.config.contact_iterations
        info = {"solver": "S5", "rigid": rigid, "ccd_tests": 0, "ccd_hits": 0, "polish_sweeps": 0}
        rigid_frames = None
        if rigid:
            if "NORMAL" in mesh.attributes or "TANGENT" in mesh.attributes:
                rigid_frames = np.repeat(np.eye(3)[None], len(x), axis=0)
            labels = np.zeros(len(x), int)
            if placement.vertex_joints is not None:
                labels = placement.vertex_joints[w.first]
            elif placement.instances:
                for k, (lo, hi, _) in enumerate(placement.instances):
                    labels[w.inverse[lo:hi]] = k
            elif part.mode == "paired_rigid":
                _, labels = connected_components(graph(w.faces, len(x)), directed=False)
            meshes, subsets, pivots = [], [], []
            for label in np.unique(labels):
                ids = np.flatnonzero(labels == label)
                f = w.faces[labels[w.faces[:, 0]] == label]
                if not len(f):
                    continue
                subsets.append(ids)
                meshes.append(Mesh(x[ids], np.searchsorted(ids, f)))
                pivots.append(
                    ctx.target.center if part.mode in ("hinge", "socket") else x[ids].mean(0)
                )
            sagittal = Sagittal(ctx)
            info["instances"] = [None] * len(meshes)
            steps = 0
            enclosed = _enclosed(part, placement)
            grounded = part.mode == "single_boot" and not part.preplaced
            cap = upper_axial_cap(ctx) if enclosed else None
            ceiling = None if cap is None else (ctx.up, cap)
            separate = len(meshes) == 1 and part.mode not in ("socket", "hinge")
            for group in sagittal.groups(meshes):
                i = group[0]
                rows = None
                if grounded or ceiling is not None:
                    # Measure the same material quantiles as P0, including UV-split vertices.
                    rows = [
                        np.searchsorted(ids, w.inverse[np.isin(w.inverse, ids)])
                        for ids in (subsets[j] for j in group)
                    ]
                ground = (ctx.up, rows) if grounded else None
                peer = None
                if separate:
                    peer = self._separate_peer(
                        ctx,
                        part,
                        field,
                        meshes[i],
                        sagittal,
                        enclosed,
                        gap,
                        cap,
                        None if rows is None else rows[0],
                    )
                solved = (
                    [peer]
                    if peer
                    else fit_instances(
                        field,
                        [meshes[j] for j in group],
                        [pivots[j] for j in group],
                        gap,
                        n_iter,
                        part.mode in ("hinge", "socket"),
                        enclosed,
                        sagittal,
                        ground,
                        ceiling,
                        rows,
                        lined=bool(ctx.yieldable and placement.enclosed),
                    )
                )
                for j, (v, used, report) in zip(group, solved):
                    x[subsets[j]] = v
                    steps = max(steps, used)
                    info["instances"][j] = report
                    if rigid_frames is not None:
                        rigid_frames[subsets[j]] = so3_exp(report["rotation_vector"])
            info["initial_crossings"] = sum(i["initial_crossings"] for i in info["instances"])
        else:
            pairs = wall_pairs(w, part.wall_pairs)
            cr, cf, mapping, thickness = carrier(w, pairs)
            pv, pf, owner = proxy(cr, cf)
            coarse = len(pv) != len(cr) or not np.array_equal(pf, cf)
            pg = thickness[cKDTree(cr).query(pv)[1]] if coarse else thickness
            info.update(wall_pairs=len(pairs), proxy_faces=len(pf), used_proxy=coarse)
            e = edges(w.faces)
            initial = field.count(Mesh(x, w.faces))
            info["initial_crossings"] = initial
            vis_views = ()
            if ctx.observations is not None:
                if ctx.observations.diagnostics.get("provider") == "dense":
                    from ._vision_dense import get_dense_scene

                    scene_d = get_dense_scene(ctx.observations.diagnostics.get("dense_scene_id"))
                    vis_views = (
                        scene_d.part_views.get(part.name, ctx.observations.views)
                        if scene_d is not None
                        else ctx.observations.views
                    )
                elif ctx.observations.views:
                    vis_views = ctx.observations.views
            pv_standoff = None
            if vis_views:
                from ._contact_standoff import standoff_anchor_mask

                st_full = standoff_anchor_mask(ctx, w.vertices, w.faces, vis_views, field, gap)
                if st_full.any():
                    pv_standoff = st_full[cKDTree(w.vertices).query(pv)[1]] if coarse else st_full[
                        np.arange(len(cr))
                        if not len(pairs)
                        else np.flatnonzero(~np.isin(np.arange(len(x)), pairs[:, 1]))
                    ]
            y, steps = _elastic(field, pv, pf, pg + gap, n_iter, tol, standoff=pv_standoff)
            outer = lift(pv, y, pf, cr, owner, cf) if coarse else y
            off = w.vertices - cr[mapping]
            rep = (
                np.arange(len(cr))
                if not len(pairs)
                else np.flatnonzero(~np.isin(np.arange(len(x)), pairs[:, 1]))
            )

            def restore(outer):
                if not len(pairs):
                    return outer
                trial = np.empty_like(w.vertices)
                _restore_walls(trial, outer, cr, cf, mapping, off)
                return _damp_inversions(w.vertices, trial, w.vertices, w.faces)

            x = restore(outer)
            if coarse and initial:
                lifted = field.count(Mesh(x, w.faces))
                if lifted > max(20, initial // 4):
                    trial = restore(
                        continued_lift(field, pv, cr, cf, _Samples(pv, pf), pg + gap, n_iter)
                    )
                    a, b = e.T
                    length = np.linalg.norm(w.vertices[a] - w.vertices[b], axis=1)
                    valid = length > 0

                    def strain(y):
                        ratio = np.linalg.norm(y[a[valid]] - y[b[valid]], axis=1) / length[valid]
                        return np.quantile(abs(ratio - 1), 0.99)

                    max_strain = max(0.35, strain(x))
                    if field.count(Mesh(trial, w.faces)) < min(lifted, initial) and strain(
                        trial
                    ) <= max_strain:
                        sd_x = np.maximum(0.0, field.ordered_sample(_subset(x, 2048))[0])
                        sd_t = np.maximum(0.0, field.ordered_sample(_subset(trial, 2048))[0])
                        med_x, med_t = float(np.median(sd_x)), float(np.median(sd_t))
                        if med_t <= max(med_x + 0.015 * ctx.scale, 1.25 * med_x):
                            x = trial
            x = _polish(
                field, w.vertices, x, w.faces, gap, pairs, (cr, cf, mapping, off, rep), tol, info
            )
            if vis_views:
                from ._contact_standoff import refine_visual_profile

                x = refine_visual_profile(
                    ctx,
                    part,
                    field,
                    w.vertices,
                    x,
                    w.faces,
                    gap,
                    pairs,
                    (cr, cf, mapping, off, rep),
                    vis_views,
                    tol,
                    info,
                )
        initial = info["initial_crossings"]
        split = len(w.vertices) != len(mesh.vertices)
        _counts_cache = {}

        def counts(y):
            entry = _counts_cache.get(id(y))
            if entry is not None and entry[0] is y:
                return entry[1]
            welded = field.count(Mesh(y, w.faces))
            val = np.array(
                [
                    welded,
                    field.count_unwelded(y, y[w.inverse], mesh.faces, w.inverse)
                    if split
                    else welded,
                ]
            )
            _counts_cache[id(y)] = (y, val)
            return val

        before = np.array(
            [
                initial,
                field.count_unwelded(w.vertices, w.vertices[w.inverse], mesh.faces, w.inverse)
                if split
                else initial,
            ]
        )
        _counts_cache[id(w.vertices)] = (w.vertices, before)
        info["welded_initial_crossings"], info["initial_crossings"] = map(int, before)
        if rigid:
            if np.any(counts(x) > before):
                x = w.vertices.copy()
                if rigid_frames is not None:
                    rigid_frames[:] = np.eye(3)
                for report in info["instances"]:
                    report.update(
                        similarity_scale=1.0,
                        translation_m=[0.0] * 3,
                        rotation_vector=[0.0] * 3,
                        rotation_deg=0.0,
                        indexed_backtrack=True,
                    )
            if (
                separate
                and abs(sagittal.center(meshes[0]) @ sagittal.side - sagittal.mid)
                >= 0.08 * meshes[0].extent
            ):
                q = _subset(meshes[0].vertices, 384)
                self._peers.append(
                    (
                        part.name,
                        (part.mode, enclosed),
                        meshes[0],
                        sagittal.center(meshes[0]),
                        q,
                        field.ordered_sample(q)[0],
                        info["instances"][0],
                    )
                )
        else:
            best = _monotone_blend(w.vertices, x, w.faces, counts, before, field)
            if best is not x:
                pressed = press_witnesses(
                    field, w.vertices, best, w.faces, e, graph(w.faces, len(x)), pairs, gap
                )
                x = (
                    pressed
                    if pressed is not best and np.all(counts(pressed) <= counts(best))
                    else best
                )
        e = edges(w.faces)
        violation = field.max_violation(x, e, w.faces, gap)
        attrs = dict(mesh.attributes)
        if "NORMAL" in attrs or "TANGENT" in attrs:
            frame = (rigid_frames if rigid else _rotations(w.vertices, x, e))[w.inverse]
            for key in ("NORMAL", "TANGENT"):
                if key in attrs:
                    old = attrs[key]
                    rotated = unit(np.einsum("nij,nj->ni", frame, old[:, :3]))
                    attrs[key] = (
                        np.column_stack((rotated, old[:, 3])) if key == "TANGENT" else rotated
                    )
        result = replace(mesh, vertices=x[w.inverse], attributes=attrs)
        cached_final = _counts_cache.get(id(x))
        if cached_final is not None and cached_final[0] is x:
            info["rest_crossings"] = int(cached_final[1][1])
        else:
            info["rest_crossings"] = field.count(result)
        info["converged"] = info["rest_crossings"] == 0 and violation <= tol
        return ContactReport(result, steps, violation, info)
