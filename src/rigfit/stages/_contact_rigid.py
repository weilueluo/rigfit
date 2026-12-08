"""Attachment-constrained similarity fitting on a fixed, deterministic material patch."""

from functools import cached_property

import numpy as np

from rigfit.core.bvh import Surface
from rigfit.core.predicates import crossing_pairs
from rigfit.core.topology import edges, unit
from rigfit.core.transforms import so3_exp, so3_log
from rigfit.core.types import Mesh

from ._contact_geometry import _intercepts, contact_sample


def _ball(v, radius):
    return v * min(1.0, radius / max(np.linalg.norm(v), np.finfo(float).tiny))


def _indices(depth, uniform, deepest):
    stride = np.linspace(0, len(depth) - 1, min(uniform, len(depth)), dtype=int)
    ids = np.flatnonzero(depth > 0)
    top = ids[np.argsort(-depth[ids], kind="stable")[:deepest]]
    return np.union1d(stride, top)


def _lining_samples(mesh, axis, gap):
    """Material points on the cavity side, including the space reserved for the cloth."""
    from ._contact_yield import _origins

    basis = unit(np.cross(axis, np.eye(3)[np.abs(axis).argmin()]))
    phi = np.arange(48) * (2 * np.pi / 48)
    directions = np.cos(phi)[:, None] * basis + np.sin(phi)[:, None] * np.cross(axis, basis)
    levels = np.quantile(mesh.vertices @ axis, [0.01, 0.99])
    heights = np.repeat(np.linspace(*levels, 20), len(phi))
    surface = Surface(mesh)
    origin = _origins(surface, axis, heights)
    if origin is None:
        return mesh.vertices[:0]
    d = np.tile(directions, (20, 1))
    t = surface.rays(origin, d)
    ok = np.isfinite(t) & (t > gap)
    return origin[ok] + (t[ok] - gap)[:, None] * d[ok]


def _upper_crossings(mesh, field, vertical, cap):
    """A percentile rim can clear the neck while a few real triangles still cross it."""

    def upper(m):
        used = (m.vertices @ vertical)[m.faces].max(1) >= cap
        return Mesh(m.vertices, m.faces[used])

    top = upper(mesh)
    if not len(top.faces):
        return 0
    result = 0
    for surface in field.surfaces:
        obstacle = upper(surface.mesh)
        if not len(obstacle.faces):
            continue
        for src, dst in ((top, obstacle), (obstacle, top)):
            seg = edges(src.faces)
            for ei, fi in crossing_pairs(src, seg, dst):
                points = _intercepts(src.vertices[seg[ei]], dst.vertices[dst.faces[fi]])
                result += int(np.count_nonzero(points @ vertical >= cap))
    return result


class _Simplices:
    def __init__(self, surface, e):
        self.surface, self.e = surface, e

    @cached_property
    def spans(self):
        x = self.surface.mesh.vertices
        a, b, c = (x[i] for i in self.surface.mesh.faces.T)
        delta = np.maximum(np.maximum(a, b), c) - np.minimum(np.minimum(a, b), c)
        edge = x[self.e[:, 1]] - x[self.e[:, 0]]
        return np.linalg.norm(edge, axis=1), np.linalg.norm(delta, axis=1)

    def distances_to(self, other, gap, eps):
        lo, hi = other.surface.bounds
        x = self.surface.mesh.vertices
        margin = max(gap, self.spans[1].max()) + eps
        take = ((x >= lo - margin) & (x <= hi + margin)).all(1)
        if not other.surface.is_watertight:
            take[:] = True
        sd = np.full(len(x), np.inf)
        if take.any():
            sd[take] = other.surface.signed_distance(x[take])
        return sd


def _witnesses(a, da, b, db, eps):
    # Distance to a surface is 1-Lipschitz. Every vertex of an intersecting
    # simplex must be within its diameter of the other surface.
    am, bm = a.surface.mesh, b.surface.mesh
    ei = np.flatnonzero(np.max(abs(da[a.e]), axis=1) <= a.spans[0] + eps)
    fi = np.flatnonzero(np.max(abs(db[bm.faces]), axis=1) <= b.spans[1] + eps)
    if len(ei) and len(fi):
        for i, j in crossing_pairs(am, a.e[ei], Mesh(bm.vertices, bm.faces[fi])):
            yield am.vertices[a.e[ei[i]]], bm.vertices[bm.faces[fi[j]]]


def material_patch(field, moving, obstacles, gap):
    rest = moving.surface.mesh.vertices
    lo, hi = moving.surface.bounds
    minimum = np.full(len(rest), np.inf)
    hits, fixed, fixed_depth, count = [], [], [], 0
    for obstacle in obstacles:
        low, high = obstacle.surface.bounds
        separate = np.any(hi + gap < low) or np.any(lo - gap > high)
        if separate and obstacle.surface.is_watertight and moving.surface.is_watertight:
            continue
        eps = 16 * np.finfo(np.float32).eps * max(moving.surface.scale, obstacle.surface.scale)
        sd = moving.distances_to(obstacle, gap, eps)
        back = obstacle.distances_to(moving, gap, eps)
        minimum = np.minimum(minimum, sd)
        active = back < gap
        fixed.append(obstacle.surface.mesh.vertices[active])
        fixed_depth.append(gap - back[active])
        for reverse in (False, True):
            args = (obstacle, back, moving, sd) if reverse else (moving, sd, obstacle, back)
            for seg, tri in _witnesses(*args, eps):
                count += len(seg)
                hits.extend((_intercepts(seg, tri), (tri if reverse else seg).mean(1)))
    minimum, _ = field.order(rest, minimum, np.zeros_like(rest))
    guard = rest[_indices(gap - minimum, 2048, 512)]
    if hits:
        p = np.unique(np.vstack(hits), axis=0)
        need = gap - field.ordered_sample(p)[0]
        guard = np.vstack((guard, p[_indices(need, 384, 128)]))
    reciprocal = np.empty((0, 3))
    if fixed:
        reciprocal = np.vstack(fixed)[_indices(np.concatenate(fixed_depth), 384, 128)]
    return guard, reciprocal, count


def _system(field, mesh, pivot, obstacles, gap, extent):
    moving = _Simplices(Surface(mesh), edges(mesh.faces))
    points, reciprocal, _ = material_patch(field, moving, obstacles, gap)
    lever = points - pivot

    def evaluate(p):
        t, angle, log_s = p[:3] * extent, p[3:6], p[6]
        s, r = np.exp(log_s), so3_exp(angle)
        arm = s * (lever @ r.T)
        sd, normal = field.ordered_sample(pivot + t + arm)
        support = int(sd.argmin())
        if len(reciprocal):
            local = (reciprocal - pivot - t) @ r / s + pivot
            back, bn, material = contact_sample(moving.surface, local)
            sd = np.r_[sd, s * back]
            normal = np.vstack((normal, -bn @ r.T))
            arm = np.vstack((arm, s * ((material - pivot) @ r.T)))
        arm /= extent
        jac = np.column_stack((normal, np.cross(arm, normal), np.sum(arm * normal, axis=1)))
        deficit = (gap - sd) / extent
        active = deficit > 0
        # Penalize both contact area and its deepest tail, without allowing
        # an accidental multiplicity of crossing witnesses to erase attachment.
        w = np.full(len(sd), 1 / len(sd))
        tail = np.argsort(-deficit, kind="stable")[: max(1, len(sd) // 16)]
        w[tail] += 1 / len(tail)
        w = 64 * w[active]
        j, b = jac[active], deficit[active]
        if deficit[support] < 0:
            j = np.vstack((j, jac[support], jac[support]))
            b = np.r_[b, deficit[support], min(0.0, deficit[support] + gap / extent)]
            w = np.r_[w, 2.0, 2.0]
        jw = j.T * w
        return w @ (b * b), jw @ j, jw @ b, np.maximum(0, deficit).max()

    return evaluate, dict(material_samples=len(points), reciprocal_samples=len(reciprocal))


def fit_instances(
    field,
    meshes,
    pivots,
    gap,
    iterations,
    fixed,
    enclosed,
    sagittal,
    ground=None,
    ceiling=None,
    rim_rows=None,
    *,
    lined=False,
):
    """Solve one similarity, or its reflected copies, in a shared tangent space."""
    extent = max(min(m.extent for m in meshes), np.finfo(float).tiny)
    limit = min(0.035 * extent, 0.035)
    expanded = min(0.06 * extent, 0.06)
    transverse = min(limit, 0.02 * extent) if enclosed else limit
    axis = unit(field.axis)
    projection = np.eye(7)
    mirrors = [np.eye(7)]
    if len(meshes) == 2:
        pivots = [sagittal.center(m) for m in meshes] if not fixed else pivots
        mirror = np.eye(7)
        mirror[:3, :3] = sagittal.reflection
        mirror[3:6, 3:6] = -sagittal.reflection  # angular velocity is an axial vector
        mirrors.append(mirror)
    elif sagittal is not None and sagittal.centered(meshes[0]):
        if not fixed:
            pivots = [sagittal.pivot(meshes[0])]
        lateral = np.outer(sagittal.side, sagittal.side)
        projection[:3, :3] -= lateral
        projection[3:6, 3:6] = lateral
        axis = unit(projection[:3, :3] @ axis)
    if fixed:
        projection[:3, :3] = 0
    obstacles = [_Simplices(s, e) for s, e in zip(field.surfaces, field.edges)]
    systems = [_system(field, m, c, obstacles, gap, extent) for m, c in zip(meshes, pivots)]
    attachment = np.array([0.25] * 6 + [0.5])
    max_scale = 1.15
    if lined:
        # The cavity was sized to the wearer, not the billowing cloth. Allow radial
        # relief of a few working clearances, not another unconstrained garment size.
        arm = meshes[0].vertices - pivots[0]
        radial = arm - (arm @ axis)[:, None] * axis
        radius = np.median(np.linalg.norm(radial, axis=1))
        max_scale = min(max_scale, 1 + 2.75 * gap / max(radius, extent * 1e-8))
    if ceiling is not None:
        vertical, cap = ceiling
        rims = [
            ((m.vertices if rim_rows is None else m.vertices[rim_rows[i]]) - c, c @ vertical)
            for i, (m, c) in enumerate(zip(meshes, pivots))
        ]

    def bounded_translation(t, bound):
        t = _ball(t, bound)
        if enclosed and axis.any():
            axial = (t @ axis) * axis
            t = axial + _ball(t - axial, transverse)
        return t

    def pose(p, bound=limit):
        p = projection @ p
        t = bounded_translation(p[:3] * extent, bound)
        angle, log_s = _ball(p[3:6], np.deg2rad(6)), np.clip(p[6], np.log(0.95), np.log(max_scale))
        if ceiling is not None:
            # A single downward translation preserves both proper similarity and reflection.
            scale = np.exp(log_s)
            tops = []
            for (arm, base), mirror in zip(rims, mirrors):
                local_up = so3_exp(mirror[3:6, 3:6] @ angle).T @ vertical
                tops.append(base + scale * np.quantile(arm @ local_up, 0.98))
            excess = max(tops) + t @ vertical - cap
            pinned = (
                lined
                and abs(max(base + np.quantile(arm @ vertical, 0.98) for arm, base in rims) - cap)
                < 1e-7 * extent
            )
            if excess > 0 or pinned:
                # Scaling about the pivot can require extra axial travel to pin the rim.
                vertical_slack = max(0.0, scale - 1.0) * extent + bound
                if fixed or excess > vertical_slack + 1e-12 * extent:
                    return None
                t = t - excess * vertical
                if (
                    enclosed
                    and axis.any()
                    and np.linalg.norm(t - (t @ axis) * axis) > transverse + 1e-12 * extent
                ):
                    return None
        return np.r_[t / extent, angle, log_s]

    def evaluate(params):
        h = np.diag(attachment)
        g = -attachment * params
        cost = attachment @ (params * params)
        pen = 0
        for (system, _), mirror in zip(systems, mirrors):
            c, hh, gg, d = system(mirror @ params)
            jac = mirror @ projection
            cost += c / len(meshes)
            h += jac.T @ hh @ jac / len(meshes)
            g += jac.T @ gg / len(meshes)
            pen = max(pen, d)
        return cost, params, h, g, pen

    state = evaluate(np.zeros(7))
    for step in range(1, max(12, 2 * iterations) + 1):
        energy, params, h, g, _ = state
        update = np.linalg.solve(h, g)
        if np.linalg.norm(update) < 1e-8:
            break
        for fraction in (1, 0.5, 0.25, 0.125):
            trial = params + fraction * update
            trial[3:6] = so3_log(so3_exp(fraction * update[3:6]) @ so3_exp(params[3:6]))
            feasible = pose(trial)
            if feasible is None:
                continue
            candidate = evaluate(feasible)
            if candidate[0] < energy - 1e-14:
                state = candidate
                break
        else:
            break
    initial = np.array([field.count(m) for m in meshes])

    def output(p):
        res = []
        for m, pivot, mirror in zip(meshes, pivots, mirrors):
            par = mirror @ p
            t, angle, scale = par[:3] * extent, par[3:6], np.exp(par[6])
            # Transform displacements, so identity reproduces even coplanar
            # exact contacts bit-for-bit.
            v = m.vertices + (m.vertices - pivot) @ (scale * so3_exp(angle) - np.eye(3)).T + t
            res.append((v, t, angle, scale))
        return res

    def audit(p):
        return np.array([field.count(Mesh(v, m.faces)) for (v, *_), m in zip(output(p), meshes)])

    p = state[1]
    counts = audit(p)
    if (counts > initial).any() or (initial.any() and counts.sum() > 0):
        best_p, best_state = np.zeros(7), evaluate(np.zeros(7))
        best = (initial.sum(), best_state[-1], best_state[0])

        def consider(trial, extended=False):
            nonlocal best, best_p, best_state
            if trial is None:
                return
            if ceiling is not None:
                extended |= np.linalg.norm(trial[:3]) * extent > limit + 1e-12 * extent
            count = audit(trial)
            if (
                (count > initial).any()
                or (extended and count.sum() >= initial.sum())
                or count.sum() > best[0]
            ):
                return
            if extended and any(
                field.ordered_sample(v)[0].min() > 2 * gap for v, *_ in output(trial)
            ):
                return
            value = evaluate(trial)
            key = (count.sum(), value[-1], value[0])
            if key < best:
                best, best_p, best_state = key, trial, value

        for alpha in (1, 0.75, 0.5, 0.25):
            consider(pose(alpha * p) if ceiling is not None else alpha * p)
        if lined and sagittal is not None:
            front = unit(np.cross(sagittal.side, axis))
            for size in (1, (1 + max_scale) / 2, max_scale):
                for shift in (-transverse, 0.0, transverse):
                    consider(pose(np.r_[shift * front / extent, p[3:6], np.log(size)]))
        if initial.any():
            normals = []
            for m, mirror in zip(meshes, mirrors):
                sd, n = field.ordered_sample(m.vertices)
                normals.append(mirror[:3, :3] @ ((np.maximum(gap - sd, 0)[:, None] * n).sum(0)))
            outward = unit(projection[:3, :3] @ np.sum(normals, axis=0))
            for frac in (0.5, 1.0):
                for shift, scale in ((0, 0.12), (expanded / extent, 0), (expanded / extent, 0.06)):
                    consider(
                        pose(frac * np.r_[shift * outward, np.zeros(3), np.log1p(scale)], expanded),
                        extended=frac * shift * extent > limit,
                    )
            # A stationary sample objective can still straddle a long exact
            # crossing strip. Poll nearby similarities, not individual vertices.
            if best[0] > initial.sum() / 2 and sagittal is not None:
                delta = np.zeros((4, 7))
                delta[0, :3] = 0.5 * limit / extent * outward
                delta[1, :3] = 0.5 * limit / extent * axis
                delta[2, 3:6] = np.deg2rad(3) * sagittal.side
                delta[3, 6] = np.log(1.05)
                for d in delta:
                    origin = best_p
                    for sign in (-1, 1):
                        consider(pose(origin + sign * d))
            if ceiling is not None and not fixed and best[0]:
                # If the tip straddles the cap, trade remaining axial travel for
                # radial clearance without raising *any* vertex past the cap.
                t = best_p[:3] * extent
                tips = np.array(
                    [
                        (arm @ (so3_exp(mirror[3:6, 3:6] @ best_p[3:6]).T @ vertical)).max()
                        for (arm, _), mirror in zip(rims, mirrors)
                    ]
                )
                bases = np.array([base for _, base in rims])
                if (tips > 0).all() and (
                    bases + t @ vertical + np.exp(best_p[6]) * tips > cap
                ).any():
                    horizontal = t - (t @ vertical) * vertical
                    drop = np.sqrt(max(0, expanded**2 - horizontal @ horizontal))
                    t = bounded_translation(horizontal - drop * vertical, expanded)
                    scale = min((cap - bases - t @ vertical) / tips)
                    if scale >= 0.95:
                        consider(pose(np.r_[t / extent, best_p[3:6], np.log(scale)], expanded))
        p, state = best_p, best_state
    if lined and axis.any() and sagittal is not None and len(meshes) == 1 and initial.any():
        # An edge count cannot distinguish an isolated shoulder witness from a whole
        # hem with no room for cloth. Rank feasible similarities by lining clearance.
        lining = _lining_samples(meshes[0], axis, gap) - pivots[0]
        if len(lining):

            def clearance(trial):
                q = (
                    pivots[0]
                    + trial[:3] * extent
                    + np.exp(trial[6]) * (lining @ so3_exp(trial[3:6]).T)
                )
                sd = field.ordered_sample(q)[0]
                return np.clip(gap - sd, 0, max(4 * gap, extent * 1e-6)).mean()

            choices = [(clearance(p), p)]
            front = unit(np.cross(sagittal.side, axis))
            for size in (1, (1 + max_scale) / 2, max_scale):
                for shift in (-transverse, 0, transverse):
                    for tilt in (-6, -3, 0, 3, 6):
                        trial = pose(
                            np.r_[
                                shift * front / extent,
                                np.deg2rad(tilt) * sagittal.side,
                                np.log(size),
                            ]
                        )
                        if trial is not None:
                            choices.append((clearance(trial), trial))
            for _, trial in sorted(choices, key=lambda row: row[0]):
                if trial is p or np.all(audit(trial) <= initial):
                    p, state = trial, evaluate(trial)
                    break
            if ceiling is not None:
                vertical, cap = ceiling

                def upper(trial):
                    return _upper_crossings(
                        Mesh(output(trial)[0][0], meshes[0].faces), field, vertical, cap
                    )

                tip = upper(p)
                if tip:
                    # Preserve the selected size. Relieve protruding rim corners without
                    # sacrificing the lining to clear an unrelated lower-body witness.
                    start = p.copy()
                    best = (tip, clearance(p), 0.0)
                    for tilt in (0, -2, 2, -4, 4, -6, 6):
                        for shift in (0, -0.5 * transverse, 0.5 * transverse):
                            trial = start.copy()
                            trial[3:6] += np.deg2rad(tilt) * sagittal.side
                            trial[:3] += shift * front / extent
                            trial = pose(trial)
                            if trial is None:
                                continue
                            crosses = upper(trial)
                            if crosses >= tip:
                                continue
                            key = (crosses, clearance(trial), np.linalg.norm(trial - start))
                            if key < best and np.all(audit(trial) <= initial):
                                p, state, best = trial, evaluate(trial), key
    if ground is not None and np.any(p):
        # Preserve the measured distal support after rotation and scaling. A
        # projected similarity still has to satisfy both attachment and exact
        # crossing bounds; identity is always feasible.
        original = p
        p = np.zeros(7)
        state = evaluate(p)
        key = (initial.sum(), state[-1], state[0])
        up, rows = ground

        def floor(vertices):
            return np.array([np.quantile(v[ix] @ up, 0.005) for v, ix in zip(vertices, rows)])

        seated = floor(m.vertices for m in meshes)
        for alpha in (1, 0.75, 0.5, 0.25):
            trial = alpha * original
            delta = seated - floor(v for v, *_ in output(trial))
            if np.ptp(delta) > extent * 1e-8:
                continue
            trial[:3] += (delta.mean() / extent) * up
            feasible = pose(trial)
            if feasible is None or not np.allclose(feasible, trial, atol=1e-12, rtol=0):
                continue
            count = audit(trial)
            if (count > initial).any() or count.sum() > key[0]:
                continue
            value = evaluate(trial)
            rank = (count.sum(), value[-1], value[0])
            if rank < key:
                p, state, key = trial, value, rank
    result = []
    for (v, t, angle, scale), count, (_, info) in zip(output(p), initial, systems):
        report = dict(
            **info,
            initial_crossings=int(count),
            similarity_scale=float(scale),
            translation_m=t.tolist(),
            rotation_deg=float(np.rad2deg(np.linalg.norm(angle))),
            rotation_vector=angle.tolist(),
            translation_limit_m=float(max(limit, np.linalg.norm(t))),
            transverse_limit_m=float(transverse),
            objective=float(state[0]),
        )
        result.append((v, step, report))
    return result


def fit_rigid(
    field,
    rest,
    faces,
    pivot,
    gap,
    iterations,
    fixed,
    enclosed,
    sagittal=None,
    ground=None,
    ceiling=None,
    rim_rows=None,
):
    return fit_instances(
        field,
        [Mesh(rest, faces)],
        [pivot],
        gap,
        iterations,
        fixed,
        enclosed,
        sagittal,
        ground,
        ceiling,
        None if rim_rows is None else [rim_rows],
    )[0]
