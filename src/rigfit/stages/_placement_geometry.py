"""Geometric hypotheses for unregistered parts, evaluated in the declared assembly frame."""

import numpy as np
from scipy.spatial import cKDTree

from rigfit.core.bvh import Surface
from rigfit.core.topology import unit
from rigfit.core.transforms import so3_exp


def affine(rotation, scale, center, pivot):
    a = np.eye(4)
    a[:3, :3] = scale * rotation
    a[:3, 3] = center - a[:3, :3] @ pivot
    return a


def _sample(v, n):
    return v[np.linspace(0, len(v) - 1, min(n, len(v)), dtype=int)]


def _frame(up, forward):
    right = unit(np.cross(up, forward))
    return np.column_stack((right, np.cross(up, right), up))


def _region(ctx, part):
    basis = _frame(ctx.up, ctx.forward)
    points = ctx.target.points @ basis
    lo, hi = np.quantile(points, [0.025, 0.975], axis=0)
    span = hi - lo
    center = (lo + hi) / 2 @ basis.T
    t = ctx.target
    if part.mode in ("socket", "hinge") or (part.anchor is not None and t.joint is None):
        center = t.center.copy()
    elif t.joint is not None:
        heads = (ctx.palette @ np.linalg.inv(ctx.skeleton.inverse_bind_matrices))[:, :3, 3]
        ids = t.chain or (t.joint,)
        joints = heads[list(ids)]
        ends = []
        for j in ids:
            children = heads[ctx.skeleton.parents == j]
            if len(children):
                ends.append(children.mean(0))
        span = np.maximum(span, np.ptp(np.vstack((joints, *ends)) @ basis, axis=0))
        # A joint head is the start, not necessarily the centre of its weighted region.
        site = t.center if part.anchor is not None else joints.mean(0)
        center = 0.65 * center + 0.35 * site
    return basis, center, span


def _radii(surface, center, axis, spokes):
    u = unit(np.cross(axis, np.eye(3)[np.abs(axis).argmin()]))
    phi = 2 * np.pi * np.arange(spokes) / spokes
    rays = np.outer(np.cos(phi), u) + np.outer(np.sin(phi), np.cross(axis, u))
    distance, faces = surface.raycast(np.broadcast_to(center, rays.shape), rays)
    inward = np.einsum("ni,ni->n", surface.normals[faces], rays) < 0
    return distance, inward


def _encloses(surface, center, axis, radii, inward):
    if np.isfinite(radii).mean() <= 0.75:
        return False
    # A solid block also subtends a full turn. A cavity sees inner-facing
    # triangles, or (for a one-sided tube) can escape down its open axis.
    return (
        inward[np.isfinite(radii)].mean() > 0.5
        or np.isinf(surface.rays([center, center], np.stack((axis, -axis)))).any()
    )


def _aperture(ctx, part, surface, body, pivot, rotation, center):
    if part.enclose is False or part.mode in ("paired_rigid", "socket", "hinge") or (
        part.enclose is not True and part.mode in ("seat", "laid_on")
    ):
        return 0.0
    axis = ctx.target.axis if ctx.target.joint is not None else ctx.up
    if part.mode == "single_boot" or not axis.any():
        axis = ctx.up
    local = unit(rotation.T @ axis)
    proj = (surface.mesh.vertices - pivot) @ local
    # Test multiple interior slices: a hood or a boot need not be open at both ends.
    diameters = []
    relative = ctx.target.points - center
    along = abs(relative @ axis)
    section = relative[along <= np.quantile(along, 0.4)]
    for z in np.quantile(proj, [0.35, 0.5, 0.65]):
        o = pivot + z * local
        radii, inward = _radii(surface, o, local, 24)
        if not _encloses(surface, o, local, radii, inward):
            continue
        # Query the same angular spokes in world space at the target section.
        u = unit(np.cross(local, np.eye(3)[np.abs(local).argmin()]))
        phi = np.arange(24) * (2 * np.pi / 24)
        rays = (np.outer(np.cos(phi), u) + np.outer(np.sin(phi), np.cross(local, u))) @ rotation.T
        body_r = body.rays(np.broadcast_to(center, rays.shape), rays)
        source = radii[:12] + radii[12:]
        target = body_r[:12] + body_r[12:]
        # A first hit can be a different limb or the far side of the trunk
        # if the joint lies outside an asymmetric/nonconvex cross-section.
        local_width = np.ptp(section @ rays[:12].T, axis=0)
        measurable = local_width > ctx.scale * 1e-8
        target[measurable] = np.minimum(target[measurable], local_width[measurable])
        valid = np.isfinite(target) & np.isfinite(source) & (source > surface.scale * 1e-6)
        if valid.sum() >= 4:
            diameters.append(
                np.quantile(
                    (target[valid] + 2 * ctx.config.gap_ratio * ctx.scale) / source[valid], 0.9
                )
            )
    return float(np.median(diameters)) if len(diameters) >= 2 else 0.0


def _section(points, center, normal):
    rel = points - center
    z = rel @ normal
    transverse = np.linalg.norm(rel - z[:, None] * normal, axis=1)
    return z[transverse <= np.quantile(transverse, 0.15)]


def prior(ctx, part, mesh):
    target, up, forward = ctx.target, ctx.up, ctx.forward
    basis, center, ext = _region(ctx, part)
    region = max(ext.max(), np.finfo(float).eps * ctx.scale)
    v = mesh.vertices
    pivot = (v.max(0) + v.min(0)) / 2
    points = _sample(v - pivot, 1536)
    tree = cKDTree(v - pivot)
    shell, body = Surface(mesh), Surface(ctx.body)
    gap = ctx.scale * ctx.config.gap_ratio
    axis = unit(target.axis)
    if not axis.any():
        axis = up
    wanted = axis - up * (up @ axis)
    if np.linalg.norm(wanted) < 0.5 or part.mode == "single_boot":
        wanted = forward
    support_axes = (up, forward, -forward)
    if target.joint is None and part.anchor is None:
        support_axes = (up,)
    elif target.joint is not None and abs(axis @ up) > np.sqrt(0.5):
        support_axes = (forward, -forward)
    elif target.joint is not None:
        support_axes = tuple(n for n in support_axes if abs(n @ axis) < np.sqrt(0.5))
    lower = [Surface(m) for m in ctx.colliders[1:] if m.name in part.over]
    heights = {}
    for k, n in enumerate(support_axes):
        h = np.quantile(_section(target.points, center, n), 0.95)
        origin = center + (h + 0.25 * region) * n
        for obstacle in (body, *lower):
            hit = obstacle.rays(origin, -n)[0]
            if np.isfinite(hit) and hit <= 0.5 * region:
                h = max(h, (origin - center) @ n - hit)
        heights[k] = h + gap
    best = None
    for i, native_up in enumerate((np.eye(3)[2], np.eye(3)[1])):
        fwd = np.array([0, -1, 0]) if i == 0 else np.array([0, 0, 1])
        if part.source_forward is not None:
            fwd = np.asarray(part.source_forward, float)
            if np.linalg.norm(np.cross(fwd, native_up)) < 1e-10:
                continue
        upright = (
            _frame(up, unit(wanted) if part.source_forward is not None else forward)
            @ _frame(native_up, fwd).T
        )
        for j in range(1 if part.source_forward is not None else 4):
            r = so3_exp(up * (j * np.pi / 2)) @ upright
            x = points @ r.T
            sizes = np.ptp(x @ basis, axis=0)
            main = int(sizes.argmax())
            s = np.clip(ext[main], 0.75 * region, 1.35 * region) / sizes[main]
            if part.mode == "single_boot":
                valid = sizes > mesh.extent * 1e-8
                s = np.median((ext / np.where(valid, sizes, 1))[valid])
            floor = _aperture(ctx, part, shell, body, pivot, r, center)
            if (
                part.enclose is None
                and part.mode not in ("tube", "tube_ik", "wrap", "tight")
                and floor * sizes.max() > 1.35 * region
            ):
                # This section is a small hole or a transverse cut, not an
                # aperture compatible with the designated anatomical span.
                floor = 0.0
            enclosed = floor > 0
            if enclosed:
                s = max(floor, s)
            if not np.isfinite(s) or s <= 0:
                continue
            scale = s * mesh.extent
            aspect = np.linalg.norm((s * sizes - ext) / region)
            side = r.T @ basis[:, 0]
            probe = _sample(points, 192)
            plane = np.median(points @ side)
            sym = tree.query(probe - 2 * (probe @ side - plane)[:, None] * side)[0].mean()
            shape = 0.20 * aspect + 2 * sym / mesh.extent - 0.15 * enclosed
            if part.mode == "single_boot":
                h = x @ up
                toe = x[h <= h.min() + 0.3 * np.ptp(h)].mean(0) - x[
                    h >= h.max() - 0.3 * np.ptp(h)
                ].mean(0)
                toe -= up * (toe @ up)
                if np.linalg.norm(toe) > 0.03 * mesh.extent:
                    shape += 1 - unit(toe) @ forward
            paired = part.mode == "paired_rigid"
            if paired:
                shape += 1 - sizes[0] / sizes.max()
            anchored = part.anchor is not None and target.joint is None
            seated = not (
                enclosed
                or anchored
                or paired
                or part.mode in ("single_boot", "hinge", "socket", "tube", "tube_ik", "chain")
            )
            for k, n in enumerate(support_axes if seated else (up,)):
                c = center.copy()
                if seated:
                    inside = np.quantile(_section(x, np.zeros(3), n), 0.10)
                    c += n * (heights[k] - s * inside)
                q = c + s * (probe @ r.T)
                hit = body.closest(q)
                d = np.einsum("ni,ni->n", q - hit.points, hit.normals)
                loss = shape + (np.mean(abs(d)) + 2 * np.mean(np.maximum(-d, 0))) / region
                if seated:
                    # A seat hugs its support with its broad face, not its edge.
                    loss += 0.25 * s * np.ptp(x @ n) / scale + 0.12 * abs(axis @ n)
                if best is None or loss < best[0] - 1e-9:
                    best = (loss, affine(r, s, c, pivot), floor)
    if best is None:
        raise ValueError("degenerate part orientation or target region")
    return best[1], pivot, best[2]
