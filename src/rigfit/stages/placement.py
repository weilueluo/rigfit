"""Anchor registration and calibrated orthographic silhouette fitting."""

from dataclasses import replace
from itertools import combinations

import numpy as np
from PIL import Image, ImageDraw
from scipy.optimize import minimize_scalar
from scipy.spatial import cKDTree

from rigfit.core.bvh import Surface
from rigfit.core.topology import join_meshes, unit
from rigfit.core.transforms import apply, mirror, so3_exp, transform_mesh
from rigfit.core.types import PlacementResult

__all__ = ["P0", "P1", "P2", "P3", "select_views"]


def _horizontal(v, up):
    return unit(v - up * (v @ up))


def _yaw(src, dst, up):
    a, b = _horizontal(src, up), _horizontal(dst, up)
    if not a.any() or not b.any():
        return np.eye(3)
    return so3_exp(up * np.arctan2(np.cross(a, b) @ up, a @ b))


def _symmetry_forward(v, up, forward):
    side = unit(np.cross(forward, up))
    coords = np.column_stack((v @ side, v @ forward))
    dirs = np.linalg.eigh(np.cov(coords.T))[1].T
    tree = cKDTree(v)
    sample = v[np.linspace(0, len(v) - 1, min(len(v), 800), dtype=int)]
    candidates = []
    for pair in (*dirs, (1, 0), (0, 1)):
        n = pair[0] * side + pair[1] * forward
        plane = np.mean(np.quantile(v @ n, [0.01, 0.99]))
        reflected = sample - 2 * ((sample @ n) - plane)[:, None] * n
        depth = unit(np.cross(up, n))
        error = float(np.quantile(tree.query(reflected)[0], 0.75))
        candidates.append((error, -abs(depth @ forward), depth))
    tol = max(np.ptp(v, axis=0)) * 1e-8
    best = min(r[0] for r in candidates)
    depth = min((r for r in candidates if r[0] <= best + tol), key=lambda r: r[1])[2]
    z = v @ up
    low, high = v[z <= np.quantile(z, 0.25)], v[z >= np.quantile(z, 0.75)]
    skew = low.mean(0) @ depth - high.mean(0) @ depth
    polarity = skew if abs(skew) > 0.02 * np.ptp(v @ depth) else depth @ forward
    return depth if polarity >= 0 else -depth


def _affine(rotation, scale, center, pivot):
    a = np.eye(4)
    a[:3, :3] = scale * rotation
    a[:3, 3] = center - a[:3, :3] @ pivot
    return a


def _encloses(part):
    return (
        part.enclose
        if part.enclose is not None
        else (
            part.mode in {"wrap", "tight", "tube", "tube_ik", "single_boot", "paired_rigid", "cap"}
            or bool(part.wall_pairs)
            and part.mode == "rigid"
        )
    )


def _aperture(ctx, part, m, rotation):
    if not _encloses(part):
        return 0.0
    t = ctx.target
    axis = unit(t.axis) if t.joint is not None and t.axis.any() else ctx.up
    u = unit(np.cross(axis, np.eye(3)[np.abs(axis).argmin()]))
    radial = np.column_stack((u, np.cross(axis, u)))
    inner = m.vertices[np.asarray(part.wall_pairs, int)[:, 1]] if part.wall_pairs else m.vertices
    opening = np.ptp(inner @ rotation.T @ radial, axis=0)
    diameter = np.ptp(t.points @ radial, axis=0)
    valid = opening > m.extent * 1e-10
    if not valid.any():
        return 1.0
    return max((diameter[valid] + 2 * ctx.config.gap_ratio * ctx.scale) / opening[valid])


def _prior(ctx, part, m):
    v, target, up = m.vertices, ctx.target, ctx.up
    source = (
        unit(part.source_forward)
        if part.source_forward is not None
        else _symmetry_forward(v, up, ctx.forward)
    )
    wanted = _horizontal(target.axis, up)
    if not wanted.any():
        wanted = ctx.forward
    r = _yaw(source, wanted, up)
    pivot = (v.min(0) + v.max(0)) / 2
    center = target.center.copy()
    scale = 1.0
    if _encloses(part):
        scale = _aperture(ctx, part, m, r)
        if target.joint is None and part.anchor is None:
            center = (target.points.max(0) + target.points.min(0)) / 2
    elif part.anchor is None:
        # A seat rests on the outer support plane, not at an internal joint centre.
        height = np.max(target.points @ up) + ctx.config.gap_ratio * ctx.scale
        for collider in ctx.colliders[1:]:
            if collider.name in part.over:
                origin = center + (np.max(collider.vertices @ up) - center @ up + ctx.scale) * up
                distance = Surface(collider).rays(origin, -up)[0]
                height = max(height, origin @ up - distance + ctx.config.gap_ratio * ctx.scale)
        center += up * (height - center @ up - np.min((v - pivot) @ r.T @ up))
    return _affine(r, scale, center, pivot), pivot, (scale if _encloses(part) else 0.0)


def select_views(views, count):
    views = sorted(
        views, key=lambda v: ({"front": 0, "left": 1, "back": 2, "right": 3}.get(v.name, 4), v.name)
    )
    if len(views) < count or count == 1:
        return views[:count]
    first, other = min(
        combinations(range(len(views)), 2),
        key=lambda ij: round(abs(views[ij[0]].direction @ views[ij[1]].direction), 8),
    )
    ordered = [first, other, *(i for i in range(len(views)) if i not in (first, other))]
    return [views[i] for i in ordered[:count]]


def _raster(v, f, view):
    mask = view.mask
    s = min(1.0, 96 / max(mask.shape))
    w, h = np.maximum(1, np.rint(np.array(mask.shape[::-1]) * s).astype(int))
    xy = (v @ view.projection[:, :3].T + view.projection[:, 3]) * s
    image = Image.new("1", (int(w), int(h)))
    draw = ImageDraw.Draw(image)
    for tri in xy[f].reshape(-1, 6).tolist():
        draw.polygon(tri, fill=1)
    pred = np.asarray(image)
    target = np.asarray(Image.fromarray(mask).resize(image.size, Image.Resampling.NEAREST))
    return 1 - np.count_nonzero(pred & target) / max(1, np.count_nonzero(pred | target))


class _Visible:
    def __init__(self, ctx, view):
        scale = min(1.0, 72 / max(view.mask.shape))
        size = np.maximum(1, np.rint(np.array(view.mask.shape[::-1]) * scale).astype(int))
        self.mask = np.asarray(
            Image.fromarray(view.mask).resize(tuple(size), Image.Resampling.NEAREST)
        )
        self.mat = view.projection * scale
        self.mat[:, 3] += (scale - 1) / 2
        self.ray = view.direction
        self.gap = ctx.scale * ctx.config.gap_ratio
        y, x = np.indices(self.mask.shape)
        pixel = np.column_stack((x.ravel(), y.ravel())) - self.mat[:, 3]
        self.origins = pixel @ np.linalg.pinv(self.mat[:, :3]).T
        self.origins += self.ray * (
            min(np.min(m.vertices @ self.ray) for m in ctx.colliders) - 3 * ctx.scale
        )
        self.depth = np.minimum.reduce(
            [Surface(m).rays(self.origins, self.ray) for m in ctx.colliders]
        )

    def score(self, surface, matrix):
        xy = apply(matrix, surface.mesh.vertices) @ self.mat[:, :3].T + self.mat[:, 3]
        lo = np.maximum(np.floor(xy.min(0)).astype(int) - 1, 0)
        hi = np.minimum(np.ceil(xy.max(0)).astype(int) + 2, self.mask.shape[::-1])
        if np.any(hi <= lo):
            return 1.0
        ids = (
            np.arange(lo[1], hi[1])[:, None] * self.mask.shape[1] + np.arange(lo[0], hi[0])
        ).ravel()
        inverse = np.linalg.inv(matrix[:3, :3]).T
        hit = surface.rays((self.origins[ids] - matrix[:3, 3]) @ inverse, self.ray @ inverse)
        seen = np.isfinite(hit) & (hit <= self.depth[ids] + self.gap)
        overlap = np.count_nonzero(seen & self.mask.ravel()[ids])
        return 1 - overlap / max(1, int(self.mask.sum()) + int(seen.sum()) - overlap)


def _scores(ctx, views):
    observed = [_Visible(ctx, v) if v.visible_only else None for v in views]

    def score(mesh, matrix, surface=None):
        if surface is None and any(observed):
            surface = Surface(mesh)
        xyz = apply(matrix, mesh.vertices)
        return float(
            np.mean(
                [
                    (o.score(surface, matrix) if o else _raster(xyz, mesh.faces, v))
                    for o, v in zip(observed, views)
                ]
            )
        )

    return score


def _register(ctx, m, prior, pivot, views, lower, score):
    base = apply(prior, pivot)
    old_scale = np.cbrt(np.linalg.det(prior[:3, :3]))
    rotation = prior[:3, :3] / old_scale
    rows = np.vstack([v.projection[:, :3] for v in views])
    rect = []
    for v in views:
        yy, xx = np.where(v.mask)
        rect.append((np.array([xx.min(), yy.min()]), np.array([xx.max(), yy.max()])))

    surface = Surface(m) if any(v.visible_only for v in views) else None

    def cost(mat):
        return score(m, mat, surface)

    options = []
    for yaw in (0, np.pi / 2, np.pi, -np.pi / 2):
        r = so3_exp(ctx.up * yaw) @ rotation
        src = (m.vertices - pivot) @ r.T
        spans, mids, targets = [], [], []
        for v, (lo, hi) in zip(views, rect):
            xy = src @ v.projection[:, :3].T
            s = np.ptp(xy, axis=0)
            valid = s > max(s.max(), 1) * 1e-10
            spans.extend(((hi - lo)[valid] / s[valid]).tolist())
            mids.extend((xy.max(0) + xy.min(0)) / 2)
            targets.extend((hi + lo) / 2 - v.projection[:, 3])
        scale = max(lower, np.median(spans) if spans else old_scale, old_scale * 1e-6)
        center = base + np.linalg.pinv(rows) @ (
            np.array(targets) - np.array(mids) * scale - rows @ base
        )
        mat = _affine(r, scale, center, pivot)
        options.append((cost(mat), mat))
    loss, mat = min(options, key=lambda row: row[0])
    for step in (0.035, 0.012, 0.004):
        for axis in range(7):
            c = apply(mat, pivot)
            s = np.cbrt(np.linalg.det(mat[:3, :3]))
            r = mat[:3, :3] / s
            for sign in (-1, 1):
                change = sign * step
                cand = _affine(
                    so3_exp(np.eye(3)[axis - 3] * change * 3) @ r if 3 <= axis < 6 else r,
                    max(lower, s * np.exp(change)) if axis == 6 else s,
                    c + np.eye(3)[axis] * change * ctx.scale if axis < 3 else c,
                    pivot,
                )
                value = cost(cand)
                if value < loss:
                    loss, mat = value, cand
    return mat, float(loss)


def _depth(ctx, m, mat, view):
    ray = view.direction
    body = Surface(ctx.body)
    x = apply(
        mat, m.vertices[np.linspace(0, len(m.vertices) - 1, min(250, len(m.vertices)), dtype=int)]
    )
    coords = np.column_stack(np.where(view.mask))[:, ::-1]
    pixels = coords[np.linspace(0, len(coords) - 1, min(160, len(coords)), dtype=int)]
    origin = (pixels - view.projection[:, 3]) @ np.linalg.pinv(view.projection[:, :3]).T
    origin += ray * (
        min(ctx.body.vertices.min(0) @ ray, np.min(ctx.body.vertices @ ray), np.min(x @ ray))
        - 2 * ctx.scale
    )
    shell = Surface(transform_mesh(m, mat))
    shell_hits, body_hits = shell.rays(origin, ray), body.rays(origin, ray)
    valid = np.isfinite(shell_hits) & np.isfinite(body_hits)
    limit = (body_hits[valid] - shell_hits[valid]) / ctx.scale

    def cost(z):
        sd = body.signed_distance(x + z * ctx.scale * ray) / ctx.scale
        support = np.mean(np.minimum(abs(sd), np.quantile(abs(sd), 0.5)))
        occulted = np.mean(limit + ctx.config.gap_ratio < z) if len(limit) else 0.0
        return support + 1.5 * np.maximum(-sd, 0).mean() + 0.25 * occulted + 0.005 * abs(z)

    grid = np.linspace(-1.0, 1.0, 41)
    scores = np.array([cost(z) for z in grid])
    peaks = np.flatnonzero(
        (scores <= np.r_[np.inf, scores[:-1]]) & (scores <= np.r_[scores[1:], np.inf])
    )
    wells = []
    for i in peaks:
        opt = minimize_scalar(
            cost,
            bounds=(grid[max(0, i - 1)], grid[min(i + 1, len(grid) - 1)]),
            method="bounded",
            options={"xatol": 1e-5},
        )
        wells.append(min((scores[i], grid[i]), (opt.fun, opt.x)))
    wells.sort()
    energy, z = wells[0]
    mat = mat.copy()
    mat[:3, 3] += z * ctx.scale * ray
    ambiguous = any(abs(h - z) > 0.04 and score <= energy * 1.1 + 1e-6 for score, h in wells[1:])
    return mat, ambiguous, {"depth_shift_m": float(z * ctx.scale), "depth_minima": len(wells)}


def _tube(ctx, part, fitted):
    """Transport axial sections to a joint polyline using shortest-arc frame updates."""
    chain = ctx.target.chain
    if not chain or part.preplaced:
        return fitted
    sk = ctx.skeleton
    heads = (ctx.palette @ np.linalg.inv(sk.inverse_bind_matrices))[:, :3, 3]
    points = heads[list(chain)]
    children = np.flatnonzero(sk.parents == chain[-1])
    if len(children):
        points = np.vstack((points, heads[children].mean(0)))
    elif len(points) == 1 and sk.parents[chain[0]] >= 0:
        points = np.vstack((points, points[0] + points[0] - heads[sk.parents[chain[0]]]))
    if len(points) < 2:
        return fitted
    nonzero = np.linalg.norm(np.diff(points, axis=0), axis=1) > ctx.scale * 1e-10
    points = points[np.r_[True, nonzero]]
    if len(points) < 2:
        return fitted
    v = fitted.vertices
    axis = np.linalg.svd(v - v.mean(0), full_matrices=False)[2][0]
    if (points[-1] - points[0]) @ axis < 0:
        axis = -axis
    z = v @ axis
    arc = np.r_[0.0, np.linalg.norm(np.diff(points, axis=0), axis=1).cumsum()]
    s = (z - z.min()) / np.ptp(z) * arc[-1]
    seg = np.clip(np.searchsorted(arc, s, side="right") - 1, 0, len(points) - 2)
    tangents = unit(np.diff(points, axis=0))
    centers = points[seg] + (s - arc[seg])[:, None] * tangents[seg]
    offsets = v - v.mean(0)
    offsets -= (offsets @ axis)[:, None] * axis
    normal = unit(np.cross(axis, np.eye(3)[np.abs(axis).argmin()]))
    base = np.column_stack((normal, np.cross(axis, normal), axis))
    old = axis
    rotations = []
    for next_axis in tangents:
        cross = np.cross(old, next_axis)
        if np.linalg.norm(cross) > 1e-12:
            normal = (
                so3_exp(unit(cross) * np.arctan2(np.linalg.norm(cross), old @ next_axis)) @ normal
            )
        normal = unit(normal - next_axis * (normal @ next_axis))
        rotations.append(np.column_stack((normal, np.cross(next_axis, normal), next_axis)) @ base.T)
        old = next_axis
    return fitted.with_vertices(
        centers + np.einsum("nij,nj->ni", np.asarray(rotations)[seg], offsets)
    )


def _materialize(ctx, part, m, mat):
    fitted = transform_mesh(replace(m, skin=None), mat)
    if part.mode in ("tube", "tube_ik", "chain"):
        return _tube(ctx, part, fitted), ()
    if part.mode != "single_boot":
        return fitted, ()
    sk, t = ctx.skeleton, ctx.target
    g = ctx.palette @ np.linalg.inv(sk.inverse_bind_matrices)
    a, b = g[[t.joint, t.mirror_joint], :3, 3]
    reflection = mirror((a + b) / 2, unit(np.cross(ctx.forward, ctx.up)))
    other_children = np.flatnonzero(sk.parents == t.mirror_joint)
    if len(other_children):
        axis = g[other_children, :3, 3].mean(0) - b
        reflection[:3, :3] = _yaw(reflection[:3, :3] @ t.axis, axis, ctx.up) @ reflection[:3, :3]
    reflection[:3, 3] = b - reflection[:3, :3] @ a
    count = len(m.vertices)
    return join_meshes((fitted, transform_mesh(fitted, reflection)), part.name), (
        (0, count, t.joint),
        (count, 2 * count, t.mirror_joint),
    )


class P0:
    view_count = 0

    def place(self, ctx, part, mesh, observations):
        if not len(mesh.faces) or not mesh.extent:
            raise ValueError("placement requires a nonzero triangle mesh")
        if part.preplaced:
            out, instances = _materialize(ctx, part, mesh, np.eye(4))
            return PlacementResult(
                out, np.eye(4), instances=instances, diagnostics={"preplaced": True}
            )
        mat, pivot, lower = _prior(ctx, part, mesh)
        details = {"minimum_scale": float(lower)}
        if self.view_count:
            views = select_views(observations.views, self.view_count)
            details.update(views=[v.name for v in views], gates=dict(observations.diagnostics))
            if len(views) < self.view_count or (
                len(views) > 1
                and abs(views[0].direction @ views[1].direction) > np.sin(np.deg2rad(15))
            ):
                return PlacementResult(
                    None,
                    None,
                    "needs_hint",
                    diagnostics={**details, "reason": "insufficient independent calibrated views"},
                )
            score = _scores(ctx, views)
            mat, loss = _register(ctx, mesh, mat, pivot, views, lower, score)
            scale = np.cbrt(np.linalg.det(mat[:3, :3]))
            floor = _aperture(ctx, part, mesh, mat[:3, :3] / scale)
            details["minimum_scale"] = float(floor)
            if scale < floor:
                mat = _affine(mat[:3, :3] / scale, floor, apply(mat, pivot), pivot)
            details["silhouette_loss"] = loss
            if self.view_count == 1:
                mat, ambiguous, depth = _depth(ctx, mesh, mat, views[0])
                details.update(depth)
                if ambiguous:
                    return PlacementResult(
                        None,
                        None,
                        "needs_hint",
                        diagnostics={**details, "reason": "ambiguous depth"},
                    )
        out, instances = _materialize(ctx, part, mesh, mat)
        if self.view_count:
            v = out.vertices[: len(mesh.vertices)]
            final = score(mesh.with_vertices(v), np.eye(4))
            details["silhouette_loss"] = final
            if final > 0.40:
                return PlacementResult(
                    None,
                    None,
                    "needs_hint",
                    diagnostics={**details, "reason": "seating conflicts with observed silhouette"},
                )
        return PlacementResult(out, mat, instances=instances, diagnostics=details)


class P1(P0):
    view_count = 1


class P2(P0):
    view_count = 2


class P3(P0):
    view_count = 4
