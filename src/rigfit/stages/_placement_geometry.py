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


def _perpendicular(axis):
    a = unit(np.cross(axis, np.eye(3)[np.abs(axis).argmin()]))
    return np.stack((a, np.cross(axis, a)))


def _cavity(ctx, part, surface, body, pivot, rotation, center):
    if (
        part.enclose is False
        or part.mode in ("paired_rigid", "socket", "hinge")
        or (part.enclose is not True and part.mode in ("seat", "laid_on"))
    ):
        return False, 0.0, 0.0
    axis = ctx.target.axis if ctx.target.joint is not None else ctx.up
    if part.mode == "single_boot" or not axis.any():
        axis = ctx.up
    local = unit(rotation.T @ axis)
    proj = (_sample(surface.mesh.vertices, 8192) - pivot) @ local
    phi = np.arange(32) * np.pi / 16
    rays = np.stack((np.cos(phi), np.sin(phi)), axis=1) @ _perpendicular(local)
    world = rays @ rotation.T
    origins = (
        pivot
        + (proj.min() + np.ptp(proj) * np.array([0.25, 0.4, 0.55, 0.7, 0.82]))[:, None] * local
    )
    d, faces = surface.raycast(
        np.repeat(origins, len(rays), axis=0), np.tile(rays, (len(origins), 1))
    )
    d, faces = d.reshape(-1, len(rays)), faces.reshape(-1, len(rays))
    ok = np.isfinite(d)
    inward = np.einsum("nki,ki->nk", surface.normals[faces], rays) < 0
    through = (
        np.isinf(
            surface.rays(np.repeat(origins, 2, axis=0), np.tile([local, -local], (len(origins), 1)))
        )
        .reshape(-1, 2)
        .sum(1)
    )
    sections = []
    for i, mask in enumerate(ok):
        if mask.mean() < 0.65 or np.median(d[i, mask]) < 0.12 * surface.scale:
            continue
        if np.convolve(np.tile(~mask, 2).astype(int), np.ones(8, int), mode="valid").max() >= 8:
            continue
        if not (
            inward[i, mask].mean() > 0.65
            or through[i] == 2
            or (through[i] and mask.mean() >= 0.875)
        ):
            continue
        # A long contiguous opening is an arch, not an interior tube with
        # intermittent vents. For transverse bones explicitly test the underside.
        if abs(axis @ ctx.up) < 0.7 and not mask[np.argmin(world @ ctx.up)]:
            continue
        sections.append(i)
    if len(sections) < 2:
        return False, 0.0, 0.0
    # Size only against a local, anatomically referenced ring. A long hem
    # must never turn a detected cavity into an external seat.
    if ctx.target.joint is not None:
        center = ctx.target.center + ((center - ctx.target.center) @ axis) * axis
    relative = ctx.target.points - center
    along = abs(relative @ axis)
    section = relative[along <= np.quantile(along, 0.4)]
    rays_body = body.rays(np.broadcast_to(center, world.shape), world)
    widths = rays_body[:16] + rays_body[16:]
    local_width = np.ptp(section @ world[:16].T, axis=0)
    widths = np.minimum(widths, np.where(local_width > ctx.scale * 1e-8, local_width, np.inf))
    diam = d[sections, :16] + d[sections, 16:]
    estimates = []
    for ring in diam:
        valid = np.isfinite(ring) & np.isfinite(widths) & (ring > surface.scale * 1e-6)
        if valid.sum() >= 4:
            estimates.append(
                np.quantile(
                    (widths[valid] + 2 * ctx.scale * ctx.config.gap_ratio) / ring[valid], 0.85
                )
            )
    right = unit(np.cross(ctx.up, ctx.forward))
    lateral = np.abs(world @ right) > 0.9
    frontal = np.abs(world @ ctx.forward) > 0.9
    openings = 0.0
    if abs(axis @ ctx.up) > 0.7 and lateral.any() and frontal.any():
        openings = float(ok[-2:, frontal].mean() - ok[-2:, lateral].mean())
    return True, float(np.median(estimates)) if estimates else 0.0, openings


def _aperture(ctx, part, surface, body, pivot, rotation, center):
    return _cavity(ctx, part, surface, body, pivot, rotation, center)[1]


def _section(points, center, normal):
    rel = points - center
    z = rel @ normal
    transverse = np.linalg.norm(rel - z[:, None] * normal, axis=1)
    return z[transverse <= np.quantile(transverse, 0.15)]


def contact_level(surface, center, n, cloud):
    """First material above the central footprint, in coordinates relative to center."""
    basis = _perpendicular(n)
    span = np.ptp(cloud @ basis.T, axis=0)
    z = cloud @ n
    lo = z.min() - 0.02 * surface.scale
    grid = np.stack(np.meshgrid(np.linspace(-1, 1, 5), np.linspace(-1, 1, 5)), -1).reshape(-1, 2)
    for radius in (0.08, 0.22):
        origins = center + lo * n + (radius * span * grid) @ basis
        h = surface.rays(origins, n)
        if np.isfinite(h).sum() >= 3:
            return float(lo + np.median(h[np.isfinite(h)]))
    return float(np.quantile(_section(cloud, np.zeros(3), n), 0.1))


def support_level(surfaces, center, n, points, region):
    z = _section(points, center, n)
    top = float(np.quantile(z, 0.95))
    start = top + region * 0.25
    basis = _perpendicular(n)
    offsets = 0.035 * region * np.vstack((np.zeros((1, 3)), basis, -basis))
    origins = center + start * n + offsets
    heights = []
    for surface in surfaces:
        t = surface.rays(origins, -n)
        good = np.isfinite(t) & (t <= region)
        if good.any():
            heights.append(start - np.median(t[good]))
    return max(heights) if heights else top


def _arch_scale(
    shell, body, pivot, rotation, normal, side, center, height, roof, cloud, scale, gap
):
    n, lateral = rotation.T @ normal, rotation.T @ side
    depth = roof - (cloud @ n).min()
    if depth <= 0.15 * np.ptp(cloud @ n) or abs(n @ lateral) > 0.1:
        return scale, 0.0
    z = roof - 0.55 * depth
    dr = np.stack((lateral, -lateral))
    widths, faces = shell.raycast(np.tile(pivot + z * n, (2, 1)), dr)
    if (
        not np.isfinite(widths).all()
        or widths.min() <= 0
        or np.any(np.einsum("ni,ni->n", shell.normals[faces], dr) >= 0)
    ):
        return scale, 0.0
    site = center + (height - scale * (roof - z)) * normal
    target_width = body.rays(np.tile(site, (2, 1)), [side, -side]).sum()
    if np.isfinite(target_width):
        scale *= np.clip((target_width + 2 * gap) / (scale * widths.sum()), 1, 1.35)
    return scale, depth / max(np.ptp(cloud @ n), np.finfo(float).tiny)


def prior(ctx, part, mesh):
    target, up, forward = ctx.target, ctx.up, ctx.forward
    basis, center, ext = _region(ctx, part)
    region = max(ext.max(), np.finfo(float).eps * ctx.scale)
    v = mesh.vertices
    pivot = (v.max(0) + v.min(0)) / 2
    points = _sample(v - pivot, 4096)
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
    heights = [
        support_level((body, *lower), center, n, target.points, region) + gap for n in support_axes
    ]
    cloth = part.mode in ("deformable", "drape", "wrap", "sleeved", "sleeveless")
    ceiling = np.quantile(target.points @ up, 0.97)
    if target.joint is not None and ctx.skeleton is not None:
        heads = (ctx.palette @ np.linalg.inv(ctx.skeleton.inverse_bind_matrices))[:, :3, 3]
        ceiling = np.max(heads[list(target.chain or (target.joint,))] @ up)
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
            enclosed, floor, openings = _cavity(ctx, part, shell, body, pivot, r, center)
            hanging = (
                cloth
                and sizes[0] > mesh.extent * 1e-8
                and sizes[2] * ext[0] > 1.4 * sizes[0] * ext[2]
                and ext[0] > ext[1]
            )
            if hanging:
                s = ext[0] / sizes[0]
            if enclosed:
                s = max(floor, s)
            if not np.isfinite(s) or s <= 0:
                continue
            aspect = np.linalg.norm(((s * sizes - ext) / region)[: 2 if hanging else 3])
            side = r.T @ basis[:, 0]
            probe = _sample(points, 384)
            reflected = probe - 2 * (probe @ side)[:, None] * side
            sym = np.quantile(tree.query(reflected)[0], 0.85) / mesh.extent
            horizontal = np.maximum(sizes[:2], mesh.extent * 1e-4)
            target_width = np.maximum(ext[:2], region * 1e-4)
            ratio = np.log(horizontal[0] / horizontal[1]) - np.log(
                target_width[0] / target_width[1]
            )
            shape = 0.20 * aspect + 6 * sym + 0.18 * abs(ratio) - 0.2 * openings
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
                if hanging and seated and n @ up > 0.9 and len(support_axes) > 1:
                    continue
                c = center.copy()
                fit_scale, arch = s, 0.0
                if enclosed and target.joint is not None:
                    c = target.center + ((c - target.center) @ axis) * axis
                if hanging or (enclosed and abs(axis @ up) > 0.6 and s * sizes[2] > 1.4 * ext[2]):
                    top = np.quantile(target.points @ up, 0.97)
                    c += (top - c @ up - s * np.quantile(x @ up, 0.90)) * up
                if seated:
                    underside = contact_level(shell, pivot, r.T @ n, points)
                    fit_scale, arch = _arch_scale(
                        shell,
                        body,
                        pivot,
                        r,
                        n,
                        basis[:, 0],
                        center,
                        heights[k],
                        underside,
                        points,
                        s,
                        gap,
                    )
                    c += n * (heights[k] - (c - center) @ n - fit_scale * underside)
                q = c + fit_scale * (probe @ r.T)
                hit = body.closest(q)
                d = np.einsum("ni,ni->n", q - hit.points, hit.normals)
                loss = shape + (np.mean(abs(d)) + 2 * np.mean(np.maximum(-d, 0))) / region
                if seated:
                    loss += 0.25 * np.ptp(x @ n) / mesh.extent + 0.12 * abs(axis @ n) - 0.4 * arch
                # Topology is not a soft size threshold. Prefer a real coaxial
                # cavity over placing a different orientation outside the body.
                key = (not (enclosed or arch > 0.15), loss)
                if best is None or key < best[0]:
                    best = (key, affine(r, fit_scale, c, pivot), floor, hanging and not enclosed)
    if best is None:
        raise ValueError("degenerate part orientation or target region")
    _, mat, floor, hanging = best
    if hanging:
        # A lower joint ceiling locates the attachment; it is not evidence for
        # flipping a front/back support or choosing a different native up axis.
        height = v @ (mat[:3, :3].T @ up) + mat[:3, 3] @ up
        mat[:3, 3] += (ceiling - np.quantile(height, 0.92)) * up
    return mat, pivot, floor
