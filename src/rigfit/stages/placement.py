"""Anchor registration and calibrated orthographic silhouette fitting."""

from dataclasses import replace
from itertools import combinations

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt
from scipy.optimize import minimize_scalar

from rigfit.core.bvh import Surface
from rigfit.core.topology import components, join_meshes, unit
from rigfit.core.transforms import apply, mirror, so3_exp, transform_mesh
from rigfit.core.types import Mesh, PlacementResult

from ._placement_depth import pixel_depth
from ._placement_geometry import (
    _cavity,
    _region,
    contact_level,
    seat_chain,
    support_level,
    upper_axial_cap,
)
from ._placement_geometry import affine as _affine
from ._placement_geometry import prior as _prior

__all__ = ["P0", "P1", "P2", "P3", "select_views"]

_VISUAL_SCALE = (0.70, 1.38)
_MAX_VIEW_LOSS = 0.48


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


def _bbox(mask):
    yy, xx = np.where(mask)
    return (slice(yy.min(), yy.max() + 1), slice(xx.min(), xx.max() + 1))


class _Silhouette:
    def __init__(self, view):
        scale = min(1.0, 96 / max(view.mask.shape))
        size = np.maximum(1, np.rint(np.array(view.mask.shape[::-1]) * scale).astype(int))

        def resize(mask):
            return np.asarray(Image.fromarray(mask).resize(tuple(size), Image.Resampling.NEAREST))

        self.mask = resize(view.mask)
        self.occluder = (
            resize(view.occluder) if view.occluder is not None else np.zeros_like(self.mask)
        )
        self.positive = int(self.mask.sum())
        self.bbox = _bbox(self.mask) if self.positive else None
        self.sigma = max(1.5, 0.025 * max(self.mask.shape))
        dt_target = distance_transform_edt(~self.mask)
        self.affinity = np.exp(-((dt_target / self.sigma) ** 2))
        pixel_scale = size / np.array(view.mask.shape[::-1])
        self.mat = view.projection * pixel_scale[:, None]
        self.mat[:, 3] += (pixel_scale - 1) / 2

    def counts(self, pred):
        return (
            np.count_nonzero(pred & self.mask),
            self.positive,
            np.count_nonzero(pred & ~self.mask & ~self.occluder),
        )

    def loss(self, pred):
        hits, positive, extra = self.counts(pred)
        if not positive or not pred.any():
            return 1.0
        if hits == positive and not extra:
            return 0.0
        hard_iou = hits / (positive + extra)
        unocc = pred & ~self.occluder
        prec = self.affinity[unocc].mean() if unocc.any() else 0.0
        predicted = _bbox(pred)
        crop = tuple(
            slice(min(a.start, b.start), max(a.stop, b.stop)) for a, b in zip(self.bbox, predicted)
        )
        dt_pred = distance_transform_edt(~pred[crop])[self.mask[crop]]
        recall = np.exp(-((dt_pred / self.sigma) ** 2)).mean()
        f1 = 2 * prec * recall / max(1e-9, prec + recall)
        return 1 - (0.55 * hard_iou + 0.45 * f1)


def _raster(xyz, faces, view):
    observed = view if isinstance(view, _Silhouette) else _Silhouette(view)
    p = observed.mat
    image = Image.new("1", observed.mask.shape[::-1])
    draw = ImageDraw.Draw(image)
    xy = xyz @ p[:, :3].T + p[:, 3]
    for tri in xy[faces].reshape(-1, 6).tolist():
        draw.polygon(tri, fill=1)
    return observed.loss(np.asarray(image))


class _Visible(_Silhouette):
    def __init__(self, ctx, view, obstacles=None):
        super().__init__(view)
        self.ray = view.direction
        self.gap = ctx.scale * ctx.config.gap_ratio
        y, x = np.indices(self.mask.shape)
        pixel = np.column_stack((x.ravel(), y.ravel())) - self.mat[:, 3]
        self.origins = (pixel @ np.linalg.pinv(self.mat[:, :3]).T).reshape(*self.mask.shape, 3)
        self.near = min(np.min(m.vertices @ self.ray) for m in ctx.colliders) - 3 * ctx.scale
        self.origins += self.ray * self.near
        surfaces = (
            obstacles if obstacles is not None else [Surface.cached(m) for m in ctx.colliders]
        )
        lo, hi = np.zeros(2, int), np.array(self.mask.shape[::-1])
        depths = [self._hits(s, np.eye(4), lo, hi) for s in surfaces]
        self.depth = np.minimum.reduce(depths) if depths else None

    def _hits(self, surface, matrix, lo, hi):
        linear = matrix[:3, :3]
        delta = (surface.bounds[1] - surface.bounds[0]) / 2
        near_face = apply(matrix, surface.origin) @ self.ray - abs(self.ray @ linear) @ delta
        # A detached socket can be closer to the camera than the entire base.
        shift = min(0.0, near_face - np.linalg.norm(linear[:, 0]) * surface.scale - self.near)
        if surface.scene is None:
            return shift + pixel_depth(
                apply(matrix, surface.mesh.vertices),
                surface.mesh.faces,
                self.mat,
                self.ray,
                self.near + shift,
                lo,
                hi,
            )
        origins = self.origins[lo[1] : hi[1], lo[0] : hi[0]]
        inverse = np.linalg.inv(linear).T
        local = (origins.reshape(-1, 3) + shift * self.ray - matrix[:3, 3]) @ inverse
        return shift + surface.rays(local, self.ray @ inverse).reshape(origins.shape[:2])

    def _draw(self, pred, surface, matrix):
        p = self.mat @ matrix
        a, b = surface.bounds
        mid = p[:, :3] @ surface.origin + p[:, 3]
        extent = abs(p[:, :3]) @ ((b - a) / 2)
        lo = np.maximum(np.floor(mid - extent).astype(int) - 1, 0)
        hi = np.minimum(np.ceil(mid + extent).astype(int) + 2, self.mask.shape[::-1])
        if np.any(hi <= lo):
            return
        hit = self._hits(surface, matrix, lo, hi)
        patch = np.s_[lo[1] : hi[1], lo[0] : hi[0]]
        seen = np.isfinite(hit)
        if self.depth is not None:
            seen &= hit <= self.depth[patch] + self.gap
        pred[patch] |= seen

    def overlap(self, surface, matrix):
        pred = np.zeros_like(self.mask)
        self._draw(pred, surface, matrix)
        return self.counts(pred)

    def score(self, surface, matrix, *, others=()):
        pred = np.zeros_like(self.mask)
        self._draw(pred, surface, matrix)
        for other, pose in others:
            self._draw(pred, other, pose)
        return self.loss(pred)


def _concept_pose(ctx, part, placed, prior, pivot, views, lower):
    """Treat exemplar matches as positive samples, not the complete extent of a garment."""
    m, _, labels = placed
    obstacles = tuple(Surface.cached(o) for o in ctx.colliders)
    observed = [_Visible(ctx, v, obstacles) for v in views]
    surface = Surface.cached(m)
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
        counts = np.asarray([o.overlap(surface, matrix) for o in observed])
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


def _scores(ctx, views, source=None):
    visible = any(v.visible_only for v in views)
    # For dense meshes a cached BVH is cheaper than drawing every triangle per trial.
    dense = source is not None and len(source.faces) > 96**2
    rays = visible or dense
    raster = not dense and any(not v.visible_only for v in views)
    obstacles = tuple(Surface.cached(o) for o in ctx.colliders) if visible else ()
    observed = [
        _Visible(ctx, v, obstacles if v.visible_only else ())
        if v.visible_only or dense
        else _Silhouette(v)
        for v in views
    ]
    source_surface = Surface.cached(source) if rays and source is not None else None

    def score(mesh, matrix, surface=None, *, individual=False, pair=None, spread=0.0):
        if rays:
            if spread:
                pieces = pair.surfaces(matrix, spread)
            else:
                if surface is None:
                    surface = source_surface if mesh is source else Surface.cached(mesh)
                pieces = [(surface, matrix)]
        if raster:
            xyz = apply(matrix, mesh.vertices)
            if spread:
                xyz += spread * pair.offsets(matrix)
        losses = np.array(
            [
                o.score(*pieces[0], others=pieces[1:])
                if v.visible_only or dense
                else _raster(xyz, mesh.faces, o)
                for o, v in zip(observed, views)
            ]
        )
        return losses if individual else float(losses.mean())

    return score


def _islands(mesh):
    labels = components(mesh, tolerance=mesh.extent * 1e-6)
    counts = np.bincount(labels)
    centers = np.column_stack([np.bincount(labels, a) / counts for a in mesh.vertices.T])
    return labels, centers


def _split(centers, axis):
    projection = (centers - centers[0]) @ axis
    if np.ptp(projection) <= 1e-10 * np.ptp(centers, axis=0).max() * np.linalg.norm(axis):
        return np.zeros(len(centers), bool)
    return projection > (projection.max() + projection.min()) / 2


class _Pair:
    """Translate whole connected islands; never split faces or rebuild a moving BVH."""

    def __init__(self, mesh, ctx):
        self.mesh = mesh
        self.side = unit(np.cross(ctx.forward, ctx.up))
        self.labels, self.centers = _islands(mesh)
        self.cache = {}

    def groups(self, matrix):
        return _split(self.centers, self.side @ matrix[:3, :3])

    def offsets(self, matrix):
        return (2 * self.groups(matrix)[self.labels, None] - 1) * self.side

    def surfaces(self, matrix, spread):
        groups = self.groups(matrix)
        key = groups.tobytes()
        if key not in self.cache:
            pieces = []
            for positive in (False, True):
                ids = np.flatnonzero(groups[self.labels] == positive)
                faces = self.mesh.faces[groups[self.labels[self.mesh.faces[:, 0]]] == positive]
                if len(faces):
                    m = Mesh(self.mesh.vertices[ids], np.searchsorted(ids, faces))
                    pieces.append((Surface(m), 1 if positive else -1))
            self.cache[key] = pieces
        out = []
        for surface, sign in self.cache[key]:
            mat = matrix.copy()
            mat[:3, 3] += sign * spread * self.side
            out.append((surface, mat))
        return out


def _register(
    ctx,
    m,
    prior,
    pivot,
    views,
    lower,
    score,
    *,
    bounded=False,
    lock_yaw=False,
    pair=None,
    upper_cap=None,
):
    base = apply(prior, pivot)
    old_scale = np.cbrt(np.linalg.det(prior[:3, :3]))
    upper = np.inf
    if bounded:
        lower = max(lower, old_scale * _VISUAL_SCALE[0])
        upper = old_scale * _VISUAL_SCALE[1]
    rotation = prior[:3, :3] / old_scale
    rows = np.vstack([v.projection[:, :3] for v in views])
    bounds = []
    for v in views:
        yy, xx = np.where(v.mask)
        bounds.extend(((xx.min(), xx.max()), (yy.min(), yy.max())))
    lo, hi = np.array(bounds).T
    mids = (hi + lo) / 2 - np.concatenate([v.projection[:, 3] for v in views])
    inverse = np.linalg.pinv(rows)
    cap_sample = m.vertices[np.linspace(0, len(m.vertices) - 1, min(2048, len(m.vertices)), dtype=int)]
    cap_limit = None
    if upper_cap is not None:
        limit = upper_cap + 0.02 * ctx.scale
        if np.quantile(apply(prior, cap_sample) @ ctx.up, 0.92) <= limit:
            cap_limit = limit

    def candidate(mat, spread=0.0):
        if spread and not pair.groups(mat).any():
            return np.inf, mat, spread
        value = score(m, mat, pair=pair, spread=spread) if spread else score(m, mat)
        if cap_limit is not None:
            height = np.quantile(apply(mat, cap_sample) @ ctx.up, 0.92)
            if height > cap_limit:
                value += 10.0 * (height - cap_limit) / ctx.scale
        return value, mat, spread

    def fit_box(yaw):
        r = so3_exp(ctx.up * yaw) @ rotation
        xy = (m.vertices - pivot) @ (rows @ r).T
        spans = np.ptp(xy, axis=0)
        valid = spans > spans.max() * 1e-10
        scale = np.clip(
            np.median((hi - lo)[valid] / spans[valid]) if valid.any() else old_scale,
            max(lower, old_scale * 1e-6),
            upper,
        )
        xy *= scale
        center = base + inverse @ (mids - (xy.max(0) + xy.min(0)) / 2 - rows @ base)
        mat = _affine(r, scale, center, pivot)
        best = candidate(mat)
        if pair is not None:
            projected = pair.offsets(mat) @ rows.T
            col = np.arange(len(rows))
            slope = projected[xy.argmax(0), col] - projected[xy.argmin(0), col]
            if slope.any():
                spread = np.clip(
                    slope @ (hi - lo - np.ptp(xy, axis=0)) / (slope @ slope),
                    -0.18 * ctx.scale,
                    0.25 * ctx.scale,
                )
                xy += spread * projected
                center = base + inverse @ (mids - (xy.max(0) + xy.min(0)) / 2 - rows @ base)
                best = min(
                    best, candidate(_affine(r, scale, center, pivot), spread), key=lambda x: x[0]
                )
        return best

    axes = (unit(np.cross(ctx.forward, ctx.up)), ctx.forward, ctx.up)

    def refine(best):
        loss, mat, spread = best
        for step in (0.045, 0.015, 0.005):
            if loss <= 1e-9:
                break
            for axis in range(7 + int(pair is not None)):
                if (axis == 5 and lock_yaw) or (axis == 7 and not pair.groups(mat).any()):
                    continue
                c = apply(mat, pivot)
                s = np.cbrt(np.linalg.det(mat[:3, :3]))
                r = mat[:3, :3] / s
                initial = spread
                for sign in (-1, 1):
                    # Follow an improving direction beyond one coarse step (occluded bboxes).
                    for n in range(1, 5 if axis < 3 or axis >= 6 else 2):
                        change = n * sign * step
                        trial = _affine(
                            so3_exp(axes[axis - 3] * change * 3) @ r if 3 <= axis < 6 else r,
                            np.clip(s * np.exp(change), lower, upper) if axis == 6 else s,
                            c + change * ctx.scale * axes[axis] if axis < 3 else c,
                            pivot,
                        )
                        gap = (
                            np.clip(
                                initial + change * ctx.scale, -0.18 * ctx.scale, 0.25 * ctx.scale
                            )
                            if axis == 7
                            else initial
                        )
                        value = candidate(trial, gap)[0]
                        if value >= loss - 1e-9:
                            break
                        loss, mat, spread = value, trial, gap
        return loss, mat, spread

    best = refine(min(candidate(prior), fit_box(0), key=lambda x: x[0]))
    yaw = 0
    if not lock_yaw and best[0] >= 0.06:
        rotated, angle = min(
            ((fit_box(a), a) for a in (np.pi / 2, np.pi, -np.pi / 2)), key=lambda item: item[0][0]
        )
        rotated = refine(rotated)
        if rotated[0] + 0.06 <= best[0]:
            best, yaw = rotated, angle
    loss, mat, spread = best
    return mat, float(spread), int(round(np.degrees(yaw))), float(loss)


def _depth(ctx, m, mat, views, radius):
    views = (views,) if not isinstance(views, (list, tuple)) else tuple(views)
    ray = views[0].direction
    body = Surface.cached(ctx.body)
    x = apply(
        mat, m.vertices[np.linspace(0, len(m.vertices) - 1, min(250, len(m.vertices)), dtype=int)]
    )
    shell = Surface.cached(transform_mesh(m, mat))
    constraints = []
    for view in views:
        vray = view.direction
        sign = 1.0 if vray @ ray >= 0 else -1.0
        coords = np.column_stack(np.where(view.mask))[:, ::-1]
        pixels = coords[np.linspace(0, len(coords) - 1, min(160, len(coords)), dtype=int)]
        origin = (pixels - view.projection[:, 3]) @ np.linalg.pinv(view.projection[:, :3]).T
        origin += vray * (
            min(ctx.body.vertices.min(0) @ vray, np.min(ctx.body.vertices @ vray), np.min(x @ vray))
            - 2 * ctx.scale
        )
        shell_hits, body_hits = shell.rays(origin, vray), body.rays(origin, vray)
        valid = np.isfinite(shell_hits) & np.isfinite(body_hits)
        if valid.any():
            constraints.append((sign, (body_hits[valid] - shell_hits[valid]) / ctx.scale))

    def cost(z):
        sd = body.signed_distance(x + z * ctx.scale * ray) / ctx.scale
        support = np.mean(np.minimum(abs(sd), np.quantile(abs(sd), 0.5)))
        occulted = (
            float(max(np.mean(lim + ctx.config.gap_ratio < sign * z) for sign, lim in constraints))
            if constraints
            else 0.0
        )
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


def _bilateral(ctx, fitted, keep_positions, *, side=None):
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
    comp, centers = _islands(fitted)
    if len(centers) < 2 or not direction.any():
        return fitted, None
    axis = (
        direction
        if side is None or abs(side @ direction) < 1e-8
        else np.sign(side @ direction) * side
    )
    groups = _split(centers, axis)[comp].astype(int)
    if not groups.any():
        return fitted, None
    labels = np.asarray(pool)[groups]
    if keep_positions:
        return fitted, labels
    xyz = fitted.vertices.copy()
    middle = (sites[0] + sites[1]) / 2
    shared = np.linalg.norm(heads[pool[0]] - heads[pool[1]]) < 0.25 * np.linalg.norm(
        sites[0] - sites[1]
    )
    surfaces = [Surface.cached(m) for m in ctx.colliders] if shared else []
    for i, (site, points) in enumerate(zip(sites, regions)):
        ids = groups == i
        c = (xyz[ids].max(0) + xyz[ids].min(0)) / 2
        if shared and len(points):
            lateral = (points - middle) @ (direction if i else -direction)
            points = points[lateral >= np.quantile(lateral, 0.65)]
            site = np.median(points, axis=0)
            local = xyz[ids] - c
            # A paired mesh whose raw gap between halves was narrow gets inflated
            # when prior() scales its total width to the whole shoulder span.
            # Fit each split pod down to its single-side target region before seating.
            pod_ext = np.ptp(local, axis=0)
            side_ext = np.ptp(points, axis=0)
            valid_ext = pod_ext > 1e-6 * ctx.scale
            if valid_ext.any():
                s_local = float(np.clip(np.median(side_ext[valid_ext] / pod_ext[valid_ext]), 0.65, 1.0))
                if s_local < 0.99:
                    local = local * s_local
                    xyz[ids] = c + local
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
    return replace(fitted, vertices=xyz), labels


def _materialize(ctx, part, m, mat, support=None, *, registered=False, pair=None, spread=0.0):
    fitted = transform_mesh(replace(m, skin=None), mat)
    if spread:
        fitted = replace(fitted, vertices=fitted.vertices + spread * pair.offsets(mat))
    if part.mode in ("tube", "tube_ik", "chain"):
        return _tube(ctx, part, fitted, support), (), None
    if part.mode == "paired_rigid" and ctx.skeleton is not None:
        fitted, joints = _bilateral(
            ctx,
            fitted,
            part.preplaced or registered,
            side=pair.side if registered and pair is not None else None,
        )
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


def _observed_tops(views, up):
    for v in views:
        if v.mask is None or v.projection is None or not v.mask.any():
            continue
        p = v.projection
        # A rolled orthographic view still measures elevation. A tilted one does not.
        coeff = np.linalg.lstsq(p[:, :3].T, up, rcond=None)[0]
        if np.allclose(coeff @ p[:, :3], up):
            yy, xx = np.where(v.mask)
            yield np.max(coeff[0] * xx + coeff[1] * yy) - coeff @ p[:, 3]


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
                    ctx, part, Surface.cached(mesh), Surface.cached(ctx.body), pivot, np.eye(3), pivot
                )[0]
            return PlacementResult(
                out,
                np.eye(4),
                instances=instances,
                diagnostics={"preplaced": True},
                vertex_joints=joints,
                enclosed=enclosed,
            )
        prior_surfaces = tuple(Surface.cached(m) for m in ctx.colliders[1:])
        mat, pivot, lower, chain_support, prior_enclosed = _prior(
            ctx, part, mesh, return_support=True, prior_surfaces=prior_surfaces
        )
        details = {"minimum_scale": float(lower)}
        views = select_views(observations.views, self.view_count) if self.view_count else []
        prior = mat.copy()

        def materialize(matrix, **options):
            return _materialize(ctx, part, mesh, matrix, chain_support, **options)

        def finish(matrix, material, report, anatomical=None, enclosed=prior_enclosed):
            if (
                self.view_count == 4
                and "fallback" not in report
                and (not np.array_equal(matrix, prior) or "bilateral_spread_m" in report)
            ):
                if anatomical is None:
                    anatomical = materialize(prior)
                height = np.quantile(material[0].vertices @ ctx.up, 0.92)
                prior_height = np.quantile(anatomical[0].vertices @ ctx.up, 0.92)
                cap = upper_axial_cap(ctx, traverse_trunk=True)
                tops = list(_observed_tops(views, ctx.up))
                reason = None
                if cap is not None and height > max(cap, prior_height) + 0.02 * ctx.scale:
                    reason = "registered upper envelope exceeds anatomical cap"
                elif tops and height > max(prior_height, np.median(tops)) + 0.05 * ctx.scale:
                    reason = "registered upper envelope exceeds observed silhouette"
                if reason:
                    matrix, material = prior, anatomical
                    enclosed = prior_enclosed
                    report = {
                        "minimum_scale": float(lower),
                        "views": [],
                        "gates": dict(observations.diagnostics),
                        "rejected_upper_rise_m": float(height - prior_height),
                        "fallback": reason,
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

        if self.view_count and observations.diagnostics.get("provider") == "dense":
            from ._vision_dense import align_part_dense, get_dense_scene

            state_d = get_dense_scene(observations.diagnostics.get("dense_scene_id"))
            if state_d is not None and views:
                mat_d, sp_d, yaw_d, enc_d, fl_d, d_diag, p_views = align_part_dense(
                    ctx,
                    part,
                    mesh,
                    tuple(views),
                    state_d,
                    prior,
                    pivot,
                    lower,
                    prior_enclosed,
                    prior_surfaces,
                )
                views = list(p_views)
                reg_ok = "fallback" not in d_diag
                pair_d = _Pair(mesh, ctx) if part.mode == "paired_rigid" else None
                report_d = {
                    **details,
                    "views": [v.name for v in p_views],
                    "gates": dict(observations.diagnostics),
                    "minimum_scale": float(fl_d),
                    "yaw_degrees": float(yaw_d),
                    **d_diag,
                }
                if pair_d is not None and reg_ok:
                    report_d["bilateral_spread_m"] = float(sp_d)
                cand_d = materialize(
                    mat_d, registered=reg_ok, pair=pair_d, spread=sp_d if reg_ok else 0.0
                )
                return finish(mat_d, cand_d, report_d, enclosed=enc_d)
        if len(views) > 1 and abs(views[0].direction @ views[1].direction) > np.sin(np.deg2rad(15)):
            opposite = [v for v in views[1:] if v.direction @ views[0].direction < -np.cos(np.deg2rad(15))]
            views = [views[0], *opposite[:1]]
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
            candidate = (
                materialize(mat, registered=True)
                if decision.get("registration") == "refined"
                else material
            )
            return finish(mat, candidate, {**details, **decision}, anatomical=material)
        if support:
            partial_names = {v.name for v in support}
            views = [v for v in views if v.name not in partial_names]
            details["views"] = [v.name for v in views]
        enclosed = prior_enclosed
        pair, spread = None, 0.0
        if views:
            score = _scores(ctx, views, mesh)
            bounded = self.view_count == 4
            upper_cap = upper_axial_cap(ctx, traverse_trunk=True) if bounded else None
            if part.mode == "paired_rigid":
                pair = _Pair(mesh, ctx)

            def register():
                return _register(
                    ctx,
                    mesh,
                    prior,
                    pivot,
                    views,
                    lower,
                    score,
                    bounded=bounded,
                    lock_yaw=part.source_forward is not None,
                    pair=pair,
                    upper_cap=upper_cap,
                )

            mat, spread, yaw, loss = register()
            losses = score(mesh, mat, individual=True, pair=pair, spread=spread)
            consistent = [view for view, err in zip(views, losses) if err <= _MAX_VIEW_LOSS]
            if 0 < len(consistent) < len(views):
                details["rejected_registration_views"] = [
                    v.name for v, err in zip(views, losses) if err > _MAX_VIEW_LOSS
                ]
                views, score = consistent, _scores(ctx, consistent, mesh)
                details["views"] = [v.name for v in views]
                mat, spread, yaw, loss = register()
            scale = np.cbrt(np.linalg.det(mat[:3, :3]))
            _, center, spans = _region(ctx, part)
            enclosed, floor, _ = _cavity(
                ctx,
                part,
                Surface.cached(mesh),
                Surface.cached(ctx.body),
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
            details.update(silhouette_loss=loss, yaw_degrees=yaw)
            radius = max(
                0.5 * np.linalg.norm(spans),
                0.22 * ctx.scale,
                np.linalg.norm(apply(prior, pivot) - center),
            )
            collinear = len(views) == 1 or all(
                abs(v.direction @ views[0].direction) > np.cos(np.deg2rad(15)) for v in views[1:]
            )
            if collinear:
                ray = views[0].direction
                placed_v = apply(mat, mesh.vertices)
                u = unit(np.cross(ray, ctx.up if abs(ray @ ctx.up) < 0.9 else ctx.forward))
                w = np.cross(ray, u)
                uv = np.column_stack((placed_v @ u, placed_v @ w))
                buv = np.column_stack((ctx.body.vertices @ u, ctx.body.vertices @ w))
                band = (buv >= uv.min(0)).all(1) & (buv <= uv.max(0)).all(1)
                b_proj = ctx.body.vertices[band] @ ray if band.any() else ctx.body.vertices @ ray
                p_proj = placed_v @ ray
                b_lo, b_hi = np.quantile(b_proj, [0.10, 0.90])
                single_straddle = len(views) == 1 and (
                    enclosed
                    or (
                        b_hi > b_lo
                        and np.quantile(p_proj, 0.05) <= b_lo
                        and np.quantile(p_proj, 0.95) >= b_hi
                    )
                )
                if not single_straddle:
                    source = mesh
                    if spread:
                        shift = spread * pair.offsets(mat) @ np.linalg.inv(mat[:3, :3]).T
                        source = mesh.with_vertices(mesh.vertices + shift)
                    mat, ambiguous, depth = _depth(ctx, source, mat, views, radius)
                    details.update(depth)
                    if ambiguous:
                        details["fallback"] = "ambiguous depth; geometric prior"
            if np.linalg.norm(apply(mat, pivot) - apply(prior, pivot)) > radius:
                details["fallback"] = "registered center outside anatomical region"
            if "fallback" in details:
                mat = prior
        registered = bool(views) and "fallback" not in details
        out, instances, joints = materialize(
            mat, registered=registered, pair=pair, spread=spread if registered else 0.0
        )
        if registered:
            observed_mesh = (
                mesh.with_vertices(out.vertices[: len(mesh.vertices)]) if instances else out
            )
            final = score(observed_mesh, np.eye(4))
            details["silhouette_loss"] = final
            if final > _MAX_VIEW_LOSS:
                details["fallback"] = "seating conflicts with observed silhouette"
                mat = prior
                out, instances, joints = materialize(mat)
            elif pair is not None:
                details["bilateral_spread_m"] = spread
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
