"""Anchor registration and calibrated orthographic silhouette fitting."""

from dataclasses import replace
from itertools import combinations, product

import numpy as np
from PIL import Image, ImageDraw
from scipy.optimize import minimize_scalar

from rigfit.core.bvh import Surface
from rigfit.core.topology import components, join_meshes, unit
from rigfit.core.transforms import apply, mirror, so3_exp, transform_mesh
from rigfit.core.types import Mesh, PlacementResult

from ._placement_geometry import _cavity, _region, contact_level, seat_chain, support_level
from ._placement_geometry import affine as _affine
from ._placement_geometry import prior as _prior

__all__ = ["P0", "P1", "P2", "P3", "select_views"]

_VISUAL_SCALE = (0.85, 1.15)


def select_views(views, count):
    views = sorted(
        views, key=lambda v: ({"front": 0, "left": 1, "back": 2, "right": 3}.get(v.name, 4), v.name)
    )
    if len(views) < 2 or count == 1:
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
    def __init__(self, ctx, view, obstacles=None):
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
        surfaces = obstacles if obstacles is not None else [Surface(m) for m in ctx.colliders]
        self.depth = np.minimum.reduce([s.rays(self.origins, self.ray) for s in surfaces])

    def overlap(self, surface, matrix, corners=None):
        bounds = surface.mesh.vertices if corners is None else corners
        xy = apply(matrix, bounds) @ self.mat[:, :3].T + self.mat[:, 3]
        lo = np.maximum(np.floor(xy.min(0)).astype(int) - 1, 0)
        hi = np.minimum(np.ceil(xy.max(0)).astype(int) + 2, self.mask.shape[::-1])
        if np.any(hi <= lo):
            return 0, int(self.mask.sum()), 0
        ids = (
            np.arange(lo[1], hi[1])[:, None] * self.mask.shape[1] + np.arange(lo[0], hi[0])
        ).ravel()
        inverse = np.linalg.inv(matrix[:3, :3]).T
        hit = surface.rays((self.origins[ids] - matrix[:3, 3]) @ inverse, self.ray @ inverse)
        seen = np.isfinite(hit) & (hit <= self.depth[ids] + self.gap)
        overlap = np.count_nonzero(seen & self.mask.ravel()[ids])
        return overlap, int(self.mask.sum()), int(seen.sum()) - overlap

    def score(self, surface, matrix):
        overlap, positive, extra = self.overlap(surface, matrix)
        return 1 - overlap / max(1, positive + extra)


def _concept_pose(ctx, part, placed, prior, pivot, views, lower):
    """Treat exemplar matches as positive samples, not the complete extent of a garment."""
    m, _, labels = placed
    obstacles = tuple(Surface(o) for o in ctx.colliders)
    observed = [_Visible(ctx, v, obstacles) for v in views]
    surface = Surface(m)
    corners = np.array(list(product(*zip(m.vertices.min(0), m.vertices.max(0)))))
    points = m.vertices[np.linspace(0, len(m.vertices) - 1, min(384, len(m.vertices)), dtype=int)]
    _, region_center, span = _region(ctx, part)
    center = apply(prior, pivot)
    radius = 0.22 * min(max(span), m.extent)
    scale0 = np.cbrt(np.linalg.det(prior[:3, :3]))
    normal = unit(center - region_center)
    locked = labels is not None or part.mode in ("single_boot", "hinge", "socket")
    seated = not (
        locked
        or lower > 0
        or (part.anchor is not None and ctx.target.joint is None)
        or part.mode in ("paired_rigid", "tube", "tube_ik", "chain")
    )
    flip_offset = -2 * ((center - region_center) @ ctx.forward) * ctx.forward if seated else 0
    yaw_options = (0,) if locked or part.source_forward is not None else (0, 1, 2, 3)
    if len(yaw_options) == 4:
        # A partial color patch cannot disambiguate yaw by destroying a
        # well-resolved anatomical mirror plane. Front/back remains observable.
        error = []
        for axis in (unit(np.cross(ctx.up, ctx.forward)), ctx.forward):
            mirror_points = points - 2 * ((points - center) @ axis)[:, None] * axis
            distance = np.linalg.norm(mirror_points - surface.closest(mirror_points).points, axis=1)
            error.append(np.quantile(distance, 0.85) / m.extent)
        if error[0] < 0.015 and error[1] > max(0.03, 3 * error[0]):
            yaw_options = (0, 2)
    cache = {}

    def evaluate(yaw, s, shift):
        key = (yaw, s, *shift)
        if key in cache:
            return cache[key]
        site = center + shift + (flip_offset if yaw == 2 else 0)
        matrix = _affine(so3_exp(ctx.up * (yaw * np.pi / 2)), s, site, center)
        counts = np.asarray([o.overlap(surface, matrix, corners) for o in observed])
        hits, positive, extra = counts.T
        recall = hits / np.maximum(1, positive)
        iou = hits / np.maximum(1, positive + extra)
        # Unknown colors within the part are not negative labels. Keep true IoU
        # as a tie-breaker, and do not let recall reward unbounded growth.
        score = 0.5 * (iou + recall)
        q = apply(matrix, points)
        h = obstacles[0].closest(q)
        sd = np.einsum("ni,ni->n", q - h.points, h.normals)
        support = np.mean(abs(sd) + 3 * np.maximum(-sd, 0)) / max(m.extent, 1e-30)
        reg = (
            0.4 * support
            + 0.035 * (np.linalg.norm(shift) / max(radius, 1e-30)) ** 2
            + 0.1 * abs(np.log(s))
        )
        cache[key] = (score, recall, iou, reg, matrix)
        return cache[key]

    origin = np.zeros(3)
    old = evaluate(0, 1.0, origin)
    starters = [evaluate(yaw, 1.0, origin) for yaw in yaw_options]
    useful = np.max([s[1] for s in starters], axis=0) >= 0.15
    if not useful.any():
        return prior, {"fallback": "no visible color support near anatomical prior"}

    def loss(item):
        return item[3] - item[0][useful].mean()

    best = min(starters, key=loss)
    yaw = yaw_options[next(i for i, s in enumerate(starters) if s is best)]
    shift, s = origin, 1.0

    # Do not infer motion along an unobserved depth axis, leave an open
    # support surface, or pull an enclosing cavity sideways off its bone.
    def observable(mask):
        axes = np.vstack([v.projection[:, :3] for v, k in zip(views, mask) if k])
        proj = np.linalg.pinv(axes) @ axes
        if lower > 0:
            axis = unit(ctx.target.axis)
            return (
                np.outer(axis, axis)
                if np.linalg.norm(axis - proj @ axis) < 1e-8
                else np.zeros((3, 3))
            )
        if np.linalg.norm(center - region_center) > ctx.scale * ctx.config.gap_ratio:
            n = proj @ normal
            if np.linalg.norm(n) > 1e-8:
                proj -= np.outer(unit(n), unit(n))
        return proj

    proj = observable(useful)
    if not locked:
        for step in (0.6, 0.3, 0.15):
            for d in (ctx.up, ctx.forward, unit(np.cross(ctx.up, ctx.forward))):
                start = shift
                for sign in (-1, 1):
                    delta = start + sign * radius * step * (proj @ d)
                    if np.linalg.norm(delta) > radius:
                        continue
                    trial = evaluate(yaw, s, delta)
                    if loss(trial) < loss(best):
                        best, shift = trial, delta
            start = s
            for sign in (-1, 1):
                trial_scale = np.clip(
                    start * np.exp(sign * step * 0.2),
                    max(_VISUAL_SCALE[0], lower / scale0),
                    _VISUAL_SCALE[1],
                )
                trial = evaluate(yaw, trial_scale, shift)
                if loss(trial) < loss(best):
                    best, s = trial, trial_scale
    keep = useful & (best[1] >= 0.5)
    improved = best[0] - old[0]
    diag = {
        "views": [v.name for v, k in zip(views, keep) if k],
        "yaw_degrees": int((yaw * 90 + 180) % 360 - 180),
        "relative_scale": float(s),
        "translation_m": shift.tolist(),
        "prior_color_iou": old[2].tolist(),
        "color_iou": best[2].tolist(),
        "color_coverage": best[1].tolist(),
    }
    if keep.any() and np.all(old[1][keep] >= 0.8) and (improved[keep].mean() <= 0.005 or locked):
        return prior, {
            **diag,
            "registration": "prior confirmed",
            "yaw_degrees": 0,
            "relative_scale": 1.0,
            "translation_m": origin.tolist(),
            "color_iou": old[2].tolist(),
            "color_coverage": old[1].tolist(),
        }
    if not keep.any() or loss(best) >= loss(old) - 1e-4 or improved[keep].mean() <= 0.005:
        return prior, {**diag, "fallback": "insufficient improvement over anatomical prior"}
    # A rejected view cannot justify a change along its unique sight direction.
    supported = observable(keep) @ shift
    if np.linalg.norm(shift - supported) > 1e-8 * radius:
        clamped = evaluate(yaw, s, supported)
        if (
            not np.all(clamped[1][keep] >= 0.5)
            or (clamped[0] - old[0])[keep].mean() <= 0.005
            or loss(clamped) >= loss(old)
        ):
            return prior, {**diag, "fallback": "unsupported depth after outlier rejection"}
        best = clamped
        diag.update(
            translation_m=supported.tolist(),
            color_iou=best[2].tolist(),
            color_coverage=best[1].tolist(),
        )
    if (
        yaw == 2
        and seated
        and keep.sum() == 1
        and np.linalg.norm(flip_offset) > ctx.scale * ctx.config.gap_ratio
    ):
        unflipped = evaluate(0, s, supported)
        if best[1][keep].item() < 0.7 or (best[0] - unflipped[0])[keep].item() < 0.1:
            return prior, {**diag, "fallback": "single view does not distinguish support sides"}
    return best[4] @ prior, {**diag, "registration": "refined"}


def _scores(ctx, views):
    observed = [_Visible(ctx, v) if v.visible_only else None for v in views]

    def score(mesh, matrix, surface=None, *, individual=False):
        if surface is None and any(observed):
            surface = Surface(mesh)
        xyz = apply(matrix, mesh.vertices)
        losses = np.array(
            [
                (o.score(surface, matrix) if o else _raster(xyz, mesh.faces, v))
                for o, v in zip(observed, views)
            ]
        )
        return losses if individual else float(losses.mean())

    return score


def _register(ctx, m, prior, pivot, views, lower, score, *, bounded=False):
    base = apply(prior, pivot)
    old_scale = np.cbrt(np.linalg.det(prior[:3, :3]))
    upper = np.inf
    if bounded:
        lower = max(lower, old_scale * _VISUAL_SCALE[0])
        upper = old_scale * _VISUAL_SCALE[1]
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
        scale = np.clip(
            np.median(spans) if spans else old_scale, max(lower, old_scale * 1e-6), upper
        )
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
                    np.clip(s * np.exp(change), lower, upper) if axis == 6 else s,
                    c + np.eye(3)[axis] * change * ctx.scale if axis < 3 else c,
                    pivot,
                )
                value = cost(cand)
                if value < loss:
                    loss, mat = value, cand
    return mat, float(loss)


def _depth(ctx, m, mat, view, radius):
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

    grid = np.linspace(-radius / ctx.scale, radius / ctx.scale, 41)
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


def _tube(ctx, part, fitted, support=None):
    """Transport axial sections to a joint polyline using shortest-arc frame updates."""
    chain = ctx.target.chain
    if not part.bone_chain or not chain or part.preplaced:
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
    if axis[np.argmax(abs(axis))] < 0:
        axis = -axis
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
    xyz = centers + np.einsum("nij,nj->ni", np.asarray(rotations)[seg], offsets)
    if support is not None:
        xyz = seat_chain(ctx, fitted, xyz, centers, points, arc, s, seg, support)
    return fitted.with_vertices(xyz)


def _bilateral(ctx, fitted, preplaced):
    pool = ctx.target.chain or (ctx.target.joint, ctx.target.mirror_joint)
    if len(pool) != 2 or None in pool:
        return fitted, None
    sk = ctx.skeleton
    heads = (ctx.palette @ np.linalg.inv(sk.inverse_bind_matrices))[:, :3, 3]
    sites, regions = [], []
    for j in pool:
        children = np.flatnonzero(sk.parents == j)
        site = (heads[j] + heads[children].mean(0)) / 2 if len(children) else heads[j]
        points = np.empty((0, 3))
        if ctx.body.skin is not None:
            w = (ctx.body.skin.values * (ctx.body.skin.joints == j)).sum(1)
            if (w > 0.25).any():
                points = ctx.body.vertices[w > 0.25]
                site = np.median(points, axis=0)
        sites.append(site)
        regions.append(points)
    direction = unit(sites[1] - sites[0])
    comp = components(fitted, tolerance=fitted.extent * 1e-6)
    centers = np.column_stack([np.bincount(comp, a) / np.bincount(comp) for a in fitted.vertices.T])
    if len(centers) < 2 or not direction.any():
        return fitted, None
    projection = centers @ direction
    groups = (projection > (projection.max() + projection.min()) / 2)[comp].astype(int)
    xyz = fitted.vertices.copy()
    if not preplaced:
        middle = (sites[0] + sites[1]) / 2
        shared = np.linalg.norm(heads[pool[0]] - heads[pool[1]]) < 0.25 * np.linalg.norm(
            sites[0] - sites[1]
        )
        surfaces = [Surface(m) for m in ctx.colliders] if shared else []
        for i, (site, points) in enumerate(zip(sites, regions)):
            ids = groups == i
            c = (xyz[ids].max(0) + xyz[ids].min(0)) / 2
            if shared and len(points):
                lateral = (points - middle) @ (direction if i else -direction)
                points = points[lateral >= np.quantile(lateral, 0.65)]
                site = np.median(points, axis=0)
                local = xyz[ids] - c
                vi = np.flatnonzero(ids)
                faces = fitted.faces[ids[fitted.faces].all(1)]
                surface = Surface(Mesh(local, np.searchsorted(vi, faces)))
                h = support_level(
                    surfaces, site, ctx.up, points, max(np.ptp(points, axis=0).max(), surface.scale)
                )
                roof = contact_level(surface, np.zeros(3), ctx.up, local)
                xyz[ids] += site - c + (h + ctx.config.gap_ratio * ctx.scale - roof) * ctx.up
            else:
                xyz[ids] += (site - c) @ direction * direction
    return replace(fitted, vertices=xyz), np.asarray(pool)[groups]


def _materialize(ctx, part, m, mat, support=None):
    fitted = transform_mesh(replace(m, skin=None), mat)
    if part.mode in ("tube", "tube_ik", "chain"):
        return _tube(ctx, part, fitted, support), (), None
    if part.mode == "paired_rigid" and ctx.skeleton is not None:
        fitted, joints = _bilateral(ctx, fitted, part.preplaced)
        return fitted, (), joints
    if part.mode != "single_boot":
        return fitted, (), None
    sk, t = ctx.skeleton, ctx.target
    g = ctx.palette @ np.linalg.inv(sk.inverse_bind_matrices)
    a, b = g[[t.joint, t.mirror_joint], :3, 3]
    reflection = mirror((a + b) / 2, unit(np.cross(ctx.forward, ctx.up)))
    reflection[:3, 3] = b - reflection[:3, :3] @ a
    count = len(m.vertices)
    return (
        join_meshes((fitted, transform_mesh(fitted, reflection)), part.name),
        (
            (0, count, t.joint),
            (count, 2 * count, t.mirror_joint),
        ),
        None,
    )


class P0:
    view_count = 0

    def place(self, ctx, part, mesh, observations):
        if not len(mesh.faces) or not mesh.extent:
            raise ValueError("placement requires a nonzero triangle mesh")
        if part.preplaced:
            out, instances, joints = _materialize(ctx, part, mesh, np.eye(4))
            enclosed = part.enclose is True
            if ctx.yieldable and part.enclose is None:
                pivot = (mesh.vertices.min(0) + mesh.vertices.max(0)) / 2
                enclosed = _cavity(
                    ctx, part, Surface(mesh), Surface(ctx.body), pivot, np.eye(3), pivot
                )[0]
            return PlacementResult(
                out,
                np.eye(4),
                instances=instances,
                diagnostics={"preplaced": True},
                vertex_joints=joints,
                enclosed=enclosed,
            )
        prior_surfaces = tuple(Surface(m) for m in ctx.colliders[1:])
        mat, pivot, lower, chain_support, prior_enclosed = _prior(
            ctx, part, mesh, return_support=True, prior_surfaces=prior_surfaces
        )
        details = {"minimum_scale": float(lower)}
        views = select_views(observations.views, self.view_count) if self.view_count else []
        prior = mat.copy()

        def materialize(matrix):
            return _materialize(ctx, part, mesh, matrix, chain_support)

        def finish(matrix, material, report, anatomical=None, enclosed=prior_enclosed):
            if self.view_count == 4 and not np.array_equal(matrix, prior):
                if anatomical is None:
                    anatomical = materialize(prior)
                rise = np.quantile(material[0].vertices @ ctx.up, 0.92) - np.quantile(
                    anatomical[0].vertices @ ctx.up, 0.92
                )
                if rise > 0.025 * ctx.scale:
                    matrix, material = prior, anatomical
                    enclosed = prior_enclosed
                    report = {
                        "minimum_scale": float(lower),
                        "views": [],
                        "gates": dict(observations.diagnostics),
                        "rejected_upper_rise_m": float(rise),
                        "fallback": "registered upper envelope exceeds anatomical prior",
                    }
            out, instances, joints = material
            return PlacementResult(
                out,
                matrix,
                instances=instances,
                vertex_joints=joints,
                diagnostics=report,
                enclosed=enclosed,
            )

        if len(views) > 1 and abs(views[0].direction @ views[1].direction) > np.sin(np.deg2rad(15)):
            views = views[:1]
        if self.view_count:
            details.update(views=[v.name for v in views], gates=dict(observations.diagnostics))
            if not views and not part.views:
                return PlacementResult(
                    None,
                    None,
                    "needs_hint",
                    diagnostics={**details, "reason": "no observations supplied"},
                )
            if not views:
                details["fallback"] = "no accepted observation; geometric prior"
        support = [
            v
            for v in views
            if observations.diagnostics.get(v.name, {}).get("evidence") == "positive support"
        ]
        if support and len(support) == len(views):
            material = materialize(prior)
            mat, decision = _concept_pose(ctx, part, material, prior, pivot, views, lower)
            candidate = material if "fallback" in decision else materialize(mat)
            return finish(mat, candidate, {**details, **decision}, anatomical=material)
        if support:
            partial_names = {v.name for v in support}
            views = [v for v in views if v.name not in partial_names]
            details["views"] = [v.name for v in views]
        enclosed = prior_enclosed
        if views:
            score = _scores(ctx, views)
            bounded = self.view_count == 4
            mat, loss = _register(ctx, mesh, mat, pivot, views, lower, score, bounded=bounded)
            losses = score(mesh, mat, individual=True)
            consistent = [view for view, err in zip(views, losses) if err <= 0.4]
            if 0 < len(consistent) < len(views):
                details["rejected_registration_views"] = [
                    v.name for v, err in zip(views, losses) if err > 0.4
                ]
                views, score = consistent, _scores(ctx, consistent)
                details["views"] = [v.name for v in views]
                mat, loss = _register(ctx, mesh, prior, pivot, views, lower, score, bounded=bounded)
            scale = np.cbrt(np.linalg.det(mat[:3, :3]))
            _, center, spans = _region(ctx, part)
            enclosed, floor, _ = _cavity(
                ctx,
                part,
                Surface(mesh),
                Surface(ctx.body),
                pivot,
                mat[:3, :3] / scale,
                center,
                prior_surfaces,
                spans.max(),
            )
            details["minimum_scale"] = float(floor)
            if bounded and floor > _VISUAL_SCALE[1] * np.cbrt(np.linalg.det(prior[:3, :3])):
                details["fallback"] = "registered aperture outside anatomical scale range"
            elif scale < floor:
                mat = _affine(mat[:3, :3] / scale, floor, apply(mat, pivot), pivot)
            details["silhouette_loss"] = loss
            radius = max(0.5 * spans.max(), np.linalg.norm(apply(prior, pivot) - center))
            if len(views) == 1:
                mat, ambiguous, depth = _depth(ctx, mesh, mat, views[0], radius)
                details.update(depth)
                if ambiguous:
                    details["fallback"] = "ambiguous depth; geometric prior"
            if np.linalg.norm(apply(mat, pivot) - apply(prior, pivot)) > radius:
                details["fallback"] = "registered center outside anatomical region"
            if "fallback" in details:
                mat = prior
        out, instances, joints = materialize(mat)
        if views and "fallback" not in details:
            final = score(mesh.with_vertices(out.vertices[: len(mesh.vertices)]), np.eye(4))
            details["silhouette_loss"] = final
            if final > 0.4:
                details["fallback"] = "seating conflicts with observed silhouette"
                mat = prior
                out, instances, joints = materialize(mat)
        if "fallback" in details:
            details["minimum_scale"] = float(lower)
            enclosed = prior_enclosed
        return finish(mat, (out, instances, joints), details, enclosed=enclosed)


class P1(P0):
    view_count = 1


class P2(P0):
    view_count = 2


class P3(P0):
    view_count = 4
