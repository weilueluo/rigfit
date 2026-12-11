"""Geometric hypotheses for unregistered parts, evaluated in the declared assembly frame."""

import numpy as np
from scipy.spatial import cKDTree

from rigfit.core.bvh import Surface
from rigfit.core.topology import components, unit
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
        if part.mode != "single_boot":
            center = 0.65 * center + 0.35 * site
    return basis, center, span


def _perpendicular(axis):
    a = unit(np.cross(axis, np.eye(3)[np.abs(axis).argmin()]))
    return np.stack((a, np.cross(axis, a)))


def upper_axial_cap(ctx, *, traverse_trunk=False):
    """First upper continuation beyond the target with no lateral descendant branches."""
    target, sk, up = ctx.target, ctx.skeleton, ctx.up
    if target.joint is None or sk is None or abs(unit(target.axis) @ up) <= 0.6:
        return None
    included = set(target.chain or (target.joint,))
    heads = (ctx.palette @ np.linalg.inv(sk.inverse_bind_matrices))[:, :3, 3]
    heights = heads @ up
    scale = ctx.scale
    above = max(heights[j] for j in included) + 0.02 * scale
    side = unit(np.cross(up, ctx.forward))
    if not side.any():
        side = _perpendicular(up)[0]
    children = [[] for _ in heads]
    for j, parent in enumerate(sk.parents):
        if parent >= 0:
            children[parent].append(j)

    def axial(delta, direction):
        rise = delta @ direction
        return rise > 0 and np.linalg.norm(delta - rise * direction) < 0.5 * rise

    caps = []
    frontier = list(included)
    seen = set(included)
    while frontier:
        p = frontier.pop(0)
        for c in children[p]:
            if c in seen or heights[c] <= above:
                continue
            diff = heads[c] - heads[p]
            dz = diff @ up
            if dz <= 0.03 * scale:
                continue
            if not axial(diff, up):
                # A joint can be offset within an unbranched rising column. Its two-edge
                # chord must be axial, and the first edge must follow that same chord.
                if len(children[c]) != 1:
                    continue
                tip = children[c][0]
                chord = heads[tip] - heads[p]
                returning = np.linalg.norm(chord - (chord @ up) * up) < np.linalg.norm(
                    diff - dz * up
                )
                if (
                    not returning
                    or heights[tip] <= heights[c]
                    or not axial(chord, up)
                    or not axial(diff, unit(chord))
                ):
                    continue
            subtree = [c]
            while subtree:
                d = subtree.pop()
                if abs((heads[d] - heads[p]) @ side) >= 0.08 * scale:
                    break
                subtree.extend(children[d])
            else:
                caps.append(heights[c])
                continue
            if traverse_trunk:
                seen.add(c)
                frontier.append(c)
    return float(min(caps)) if caps else None


def _surround(mask):
    """Angular centers of distinct struts must enclose the origin, not one broad arc."""
    starts = np.flatnonzero(mask & ~np.roll(mask, 1))
    if len(starts) < 3 or mask.reshape(4, -1).any(1).sum() < 3:
        return False
    ends = np.flatnonzero(mask & ~np.roll(mask, -1))
    length = ((ends[None, :] - starts[:, None]) % len(mask)).min(1)
    centers = np.sort((starts + 0.5 * length) % len(mask))
    return np.diff(np.r_[centers, centers[0] + len(mask)]).max() < len(mask) / 2


def _ring_widths(body, center, world, section, prior_surfaces, region, eps):
    half = len(world) // 2
    origins = np.broadcast_to(center, world.shape)
    rays = body.rays(origins, world)
    sample = section @ world[:half].T
    local_width = np.ptp(sample, axis=0)
    widths = np.minimum(rays[:half] + rays[half:], np.where(local_width > eps, local_width, np.inf))
    if not prior_surfaces:
        return widths

    # Split the local body diameter at the actual ray origin, not at its midpoint.
    # A missing body hit may still be bounded by the local anatomical section.
    valid = np.isfinite(widths)
    w = widths[valid]
    positive = np.clip(
        sample[:, valid].max(0),
        np.maximum(0, w - rays[half:][valid]),
        np.minimum(w, rays[:half][valid]),
    )
    body_reach = np.where(np.isfinite(rays), rays, 0)
    body_reach[:half][valid], body_reach[half:][valid] = positive, w - positive
    reach = body_reach.copy()
    radius = 1.25 * region
    for obs in prior_surfaces:
        lo, hi = obs.bounds
        if np.linalg.norm(np.maximum(0, np.maximum(lo - center, center - hi))) > radius:
            continue
        r_in = obs.rays(origins, world)
        hit = np.isfinite(r_in) & (r_in < radius)
        if not hit.any():
            continue
        # Probe just beyond the first wall, not from beyond a sleeve or wing.
        r_obs = r_in[hit]
        probe = np.minimum(radius, r_obs + 0.12 * region)
        directions = world[hit]
        back = obs.rays(center + probe[:, None] * directions, -directions)
        valid_back = np.isfinite(back) & (back <= probe)
        r_obs[valid_back] = np.maximum(r_obs[valid_back], probe[valid_back] - back[valid_back])
        reach[hit] = np.maximum(reach[hit], r_obs)
    grew = reach > body_reach
    measured = (grew[:half] | grew[half:]) & (valid | ((reach[:half] > 0) & (reach[half:] > 0)))
    widths[measured] = (reach[:half] + reach[half:])[measured]
    return widths


def _cavity_measure(ctx, part, surface, body, pivot, rotation, center, prior_surfaces=(), region=None):
    if (
        part.enclose is False
        or part.mode in ("paired_rigid", "socket", "hinge")
        or (part.enclose is not True and part.mode in ("seat", "laid_on"))
    ):
        return False, 0.0, 0.0, False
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
    sections, cage, partial = [], [], []
    for i, mask in enumerate(ok):
        lining = mask & inward[i]
        if (
            0.20 <= mask.mean() < 0.65
            and lining.sum() >= 0.70 * mask.sum()
            and np.median(d[i, lining]) >= 0.15 * surface.scale
        ):
            if _surround(lining):
                cage.append(i)
            elif (lining & ~np.roll(lining, 1)).sum() >= 2:
                partial.append(i)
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
    if len(cage) < 2:
        # Staggered struts need not occlude the same directions at both
        # heights. Two disconnected unilateral arcs still do not surround.
        eligible = sorted(cage + partial)
        for k, i in enumerate(eligible):
            for j in eligible[k + 1 :]:
                a, b = ok[i] & inward[i], ok[j] & inward[j]
                # Each height must supply a distinct strut, not just
                # repeat a subset of a single surrounding slice.
                new_a = a & ~(b | np.roll(b, 1) | np.roll(b, -1))
                new_b = b & ~(a | np.roll(a, 1) | np.roll(a, -1))
                if new_a.any() and new_b.any() and _surround(a | b):
                    cage.extend((i, j))
        cage = sorted(set(cage))
    is_cage = len(cage) >= 2
    if is_cage:
        sections.extend(cage)
    if len(sections) < 2:
        return False, 0.0, 0.0, False
    prior_surfaces = tuple(s for s in prior_surfaces if s.mesh.name not in ctx.yieldable)
    diameter_gap = 2 * ctx.scale * ctx.shell_gap_ratio
    # Size each cavity ring against its height-matched anatomical slice on the body
    # rather than comparing narrow waists/collars against the widest torso cross-section.
    if ctx.target.joint is not None:
        center = ctx.target.center + ((center - ctx.target.center) @ axis) * axis
    relative = ctx.target.points - center
    along = relative @ axis
    abs_along = abs(along)
    base_section = relative[abs_along <= np.quantile(abs_along, 0.4)]
    if prior_surfaces and region is None:
        region = _region(ctx, part)[2].max()
    z_lo, z_hi = np.quantile(along, [0.05, 0.95])
    z_span = float(z_hi - z_lo)
    ring_fracs = np.array([0.25, 0.4, 0.55, 0.7, 0.82])
    rigid_shell = part.mode == "rigid" and not is_cage
    ring_q = 0.74 if rigid_shell else 0.60
    diam = d[sections, :16] + d[sections, 16:]
    estimates = []
    for i, ring in zip(sections, diam):
        if z_span > ctx.scale * 1e-4 and len(ctx.target.points) >= 32:
            z_target = z_lo + ring_fracs[i] * z_span
            local_mask = abs(along - z_target) <= max(0.22 * z_span, ctx.scale * 1e-4)
            if local_mask.sum() >= 12:
                ring_center = center + z_target * axis
                ring_section = ctx.target.points[local_mask] - ring_center
            else:
                ring_center, ring_section = center, base_section
        else:
            ring_center, ring_section = center, base_section
        widths = _ring_widths(
            body, ring_center, world, ring_section, prior_surfaces, region, ctx.scale * 1e-8
        )
        valid = np.isfinite(ring) & np.isfinite(widths) & (ring > surface.scale * 1e-6)
        if is_cage and i in cage:
            mask = ok[i] & inward[i]
            both = mask[:16] & mask[16:] & valid
            if both.any():
                estimates.append(np.median((widths[both] + diameter_gap) / ring[both]))
            elif np.isfinite(widths).any():
                estimates.append(
                    (np.median(widths[np.isfinite(widths)]) + diameter_gap)
                    / (2 * np.quantile(d[i, mask], 0.375))
                )
            continue
        if valid.sum() >= 4:
            estimates.append(np.quantile((widths[valid] + diameter_gap) / ring[valid], ring_q))
    right = unit(np.cross(ctx.up, ctx.forward))
    lateral = np.abs(world @ right) > 0.9
    frontal = np.abs(world @ ctx.forward) > 0.9
    openings = 0.0
    if abs(axis @ ctx.up) > 0.7 and lateral.any() and frontal.any():
        openings = float(ok[-2:, frontal].mean() - ok[-2:, lateral].mean())
    val = (
        float(np.quantile(estimates, 0.75) if rigid_shell else np.median(estimates))
        if estimates
        else 0.0
    )
    return True, val, openings, is_cage


def _cavity(ctx, part, surface, body, pivot, rotation, center, prior_surfaces=(), region=None):
    return _cavity_measure(ctx, part, surface, body, pivot, rotation, center, prior_surfaces, region)[:3]


_DEFAULT_CAVITY = _cavity


def _aperture(ctx, part, surface, body, pivot, rotation, center, prior_surfaces=(), region=None):
    return _cavity(ctx, part, surface, body, pivot, rotation, center, prior_surfaces, region)[1]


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


def seat_chain(ctx, mesh, xyz, centerline, knots, arc, s, seg, support):
    """Transport a seat along the tapered support, then locate each island's underside."""
    body = Surface.cached(ctx.body)
    gap = ctx.scale * ctx.config.gap_ratio
    tangents = unit(np.diff(knots, axis=0))
    joint_axis = unit(np.vstack((tangents[0], tangents[1:] + tangents[:-1], tangents[-1])))
    normals = unit(support - (joint_axis @ support)[:, None] * joint_axis)
    active = body.inside(knots) & normals.any(1)
    shifts = np.zeros_like(knots)
    if active.any():
        height = body.rays(knots[active], normals[active])
        shifts[active] = np.where(np.isfinite(height), height + gap, 0)[:, None] * normals[active]
    fraction = (s - arc[seg]) / (arc[seg + 1] - arc[seg])
    xyz = xyz + shifts[seg] + fraction[:, None] * (shifts[seg + 1] - shifts[seg])

    # A strip can overhang the axial radius or tilt into a sloping section. Measure from
    # inside the local body to the material footprint, not from a remote outer surface.
    relief = (xyz - centerline) @ support
    footprint = xyz - relief[:, None] * support
    active = body.inside(footprint)
    if active.any():
        height = body.rays(footprint[active], support) - relief[active]
        valid = np.isfinite(height)
        labels = components(mesh, tolerance=mesh.extent * 1e-6)
        lift = np.full(labels.max() + 1, -np.inf)
        np.maximum.at(lift, labels[active][valid], height[valid] + gap)
        xyz += np.where(np.isfinite(lift), lift, 0)[labels, None] * support
    return xyz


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
    if not body.inside(site[None])[0]:
        return scale, 0.0
    target_width = body.rays(np.tile(site, (2, 1)), [side, -side]).sum()
    if np.isfinite(target_width):
        scale *= np.clip((target_width + 2 * gap) / (scale * widths.sum()), 0.82, 1.25)
    return scale, depth / max(np.ptp(cloud @ n), np.finfo(float).tiny)


def _shaft(points, basis):
    p = points @ basis
    h = p[:, 2]
    shaft = p[h >= h.min() + 0.6 * np.ptp(h), :2]
    lo, hi = np.quantile(shaft, [0.025, 0.975], axis=0)
    center = (lo + hi) / 2
    toe = p[h <= h.min() + 0.3 * np.ptp(h), :2].mean(0) - center
    return center, hi - lo, toe, np.quantile(h, [0.005, 0.975])


def _layer_cost(lower, q, n, body_depth, region, gap):
    """Local material between the seat and the base, including crossed lower sheets."""
    far = region + gap
    top = np.maximum.reduce([far - s.rays(q + far * n, -n) for s in lower])
    between = np.minimum(np.maximum(0, top + body_depth), region)
    return (np.mean(between) + 2 * np.mean(np.maximum(0, top + gap))) / region


def _hang_relief(surface, up, normal):
    """Extra material length needed to follow the exposed rigid profile under gravity."""
    side, v = unit(np.cross(up, normal)), surface.mesh.vertices
    if not side.any():
        return 0.0
    h, w, depth = v @ up, v @ side, v @ normal
    heights = h.min() + np.linspace(0.1, 0.9, 25) * np.ptp(h)
    if not np.ptp(heights):
        return 0.0
    widths = np.median(w) + np.linspace(-0.3, 0.3, 11) * np.ptp(w)
    start = depth.max() + 0.01 * surface.scale
    q = heights[:, None, None] * up + widths[None, :, None] * side + start * normal
    reach = start - surface.rays(q.reshape(-1, 3), -normal).reshape(len(heights), len(widths))
    exposed = reach > np.median(depth)
    pairs = exposed[1:] & exposed[:-1]
    if not pairs.any():
        return 0.0
    slope = (reach[1:][pairs] - reach[:-1][pairs]) / (heights[1] - heights[0])
    return float(np.mean(np.hypot(1, slope) - 1))


def prior(ctx, part, mesh, *, return_support=False, prior_surfaces=None):
    target, up, forward = ctx.target, ctx.up, ctx.forward
    basis, center, ext = _region(ctx, part)
    region = max(ext.max(), np.finfo(float).eps * ctx.scale)
    v = mesh.vertices
    pivot = (v.max(0) + v.min(0)) / 2
    points = _sample(v - pivot, 4096)
    tree = cKDTree(v - pivot)
    shell, body = Surface.cached(mesh), Surface.cached(ctx.body)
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
    if prior_surfaces is None:
        prior_surfaces = tuple(Surface.cached(m) for m in ctx.colliders[1:])
    lower = [s for s in prior_surfaces if s.mesh.name in part.over]
    relief = [
        sum(_hang_relief(s, up, n) for s in lower if s.mesh.name in ctx.lined_supports)
        for n in support_axes
    ]
    heights = [
        support_level((body, *lower), center, n, target.points, region) + gap for n in support_axes
    ]
    cloth = part.mode in ("deformable", "drape", "wrap", "sleeved", "sleeveless")
    cap = upper_axial_cap(ctx)
    ceiling = np.quantile(target.points @ up, 0.97)
    supported_chain = False
    if target.joint is not None and ctx.skeleton is not None:
        heads = (ctx.palette @ np.linalg.inv(ctx.skeleton.inverse_bind_matrices))[:, :3, 3]
        joints = heads[list(target.chain or (target.joint,))]
        ceiling = np.max(joints @ up)
        if part.mode == "chain" and part.bone_chain:
            # Free-standing articulation has no local body on which to seat a strip.
            supported_chain = body.inside(joints).any()
    candidates = []
    probe = _sample(points, 384)
    boot = part.mode == "single_boot"
    if boot:
        target_shaft, target_widths, target_toe, target_height = _shaft(target.points, basis)
        toe_direction = (
            unit(target_toe)
            if np.linalg.norm(target_toe) > 0.03 * region
            else forward @ basis[:, :2]
        )
    native_frames = [(np.eye(3)[2], -np.eye(3)[1]), (np.eye(3)[1], np.eye(3)[2])]
    u = unit(up)
    if not any(native @ u > 1 - 1e-6 for native, _ in native_frames):
        f = forward - (forward @ u) * u
        native_frames.append((u, unit(f) if np.linalg.norm(f) > 1e-10 else _perpendicular(u)[0]))
    for native_up, fwd in native_frames:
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
            if boot:
                # Use full-resolution quantiles for the sole; never let a long toe
                # determine where the shaft sits on the limb.
                shaft, widths, toe, height = _shaft((v - pivot) @ r.T, basis)
                valid = widths > mesh.extent * 1e-8
                shaft_s = (
                    float(np.quantile((target_widths[valid] + 2 * gap) / widths[valid], 0.75))
                    if valid.any()
                    else 0.0
                )
                s = max(
                    shaft_s,
                    np.ptp(target_height) / max(np.ptp(height), mesh.extent * 1e-8),
                )
            if _cavity is _DEFAULT_CAVITY:
                enclosed, floor, openings, is_cage = _cavity_measure(
                    ctx, part, shell, body, pivot, r, center, prior_surfaces, region
                )
            else:
                enclosed, floor, openings = _cavity(
                    ctx, part, shell, body, pivot, r, center, prior_surfaces, region
                )
                is_cage = False
            hanging = (
                cloth
                and sizes[0] > mesh.extent * 1e-8
                and sizes[2] * ext[0] > 1.4 * sizes[0] * ext[2]
                and ext[0] > ext[1]
                and (not enclosed or sizes[0] > sizes[1])
            )
            if hanging:
                s = ext[0] / sizes[0]
            if enclosed and floor > 0:
                s = max(floor, 0.5 * s) if (not cloth or is_cage) else max(floor, s)
            if not np.isfinite(s) or s <= 0:
                continue
            aspect = np.linalg.norm(((s * sizes - ext) / region)[: 2 if hanging else 3])
            side = r.T @ basis[:, 0]
            reflected = probe - 2 * (probe @ side)[:, None] * side
            sym = np.quantile(tree.query(reflected)[0], 0.85) / mesh.extent
            horizontal = np.maximum(sizes[:2], mesh.extent * 1e-4)
            target_width = np.maximum(ext[:2], region * 1e-4)
            ratio = np.log(horizontal[0] / horizontal[1]) - np.log(
                target_width[0] / target_width[1]
            )
            shape = 0.20 * aspect + 6 * sym + 0.18 * abs(ratio) - 0.2 * openings
            if boot:
                if np.linalg.norm(toe) > 0.03 * mesh.extent:
                    shape += 1 - unit(toe) @ toe_direction
            paired = part.mode == "paired_rigid"
            if paired:
                shape += 1 - sizes[0] / sizes.max()
            anchored = part.anchor is not None and target.joint is None
            seated = not (
                enclosed
                or anchored
                or paired
                or part.mode in ("single_boot", "hinge", "socket", "tube", "tube_ik")
                or (part.mode == "chain" and part.bone_chain and not supported_chain)
            )
            for k, n in enumerate(support_axes if seated else (up,)):
                if hanging and seated and n @ up > 0.9 and len(support_axes) > 1:
                    continue
                c = center.copy()
                fit_scale, arch = s, 0.0
                if enclosed and target.joint is not None:
                    c = target.center + ((c - target.center) @ axis) * axis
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
                if hanging or (enclosed and abs(axis @ up) > 0.6 and s * sizes[2] > 1.4 * ext[2]):
                    top = np.quantile(target.points @ up, 0.97)
                    rim = np.quantile(x @ up, 0.95 if seated else 0.90)
                    c += (top - c @ up - fit_scale * rim) * up
                if boot:
                    c = (
                        np.r_[target_shaft - s * shaft, target_height[0] - gap / 2 - s * height[0]]
                        @ basis.T
                    )
                if enclosed and cap is not None:
                    rim = np.quantile((v - pivot) @ (r.T @ up), 0.98)
                    height = cap - fit_scale * rim
                    if boot or part.mode in ("chain", "tube", "tube_ik", "seat", "laid_on"):
                        height = max(height, (target.points @ up).min())
                    c += min(0.0, height - c @ up) * up
                if seated:
                    c += n * (heights[k] - (c - center) @ n - fit_scale * underside)
                q = c + fit_scale * (probe @ r.T)
                hit = body.closest(q)
                d = np.einsum("ni,ni->n", q - hit.points, hit.normals)
                loss = shape + (np.mean(abs(d)) + 2 * np.mean(np.maximum(-d, 0))) / region
                mat = affine(r, fit_scale, c, pivot)
                if hanging and not enclosed:
                    height = v @ (mat[:3, :3].T @ up) + mat[:3, 3] @ up
                    slide = (ceiling - np.quantile(height, 0.92)) * up
                    mat[:3, 3] += slide
                    if seated and lower:
                        # The joint locates the attachment; a layer can obstruct only the
                        # returned pose, not the provisional seat at the upper skin.
                        q = q + slide
                        hit = body.closest(q)
                if seated:
                    loss += 0.25 * np.ptp(x @ n) / mesh.extent + 0.12 * abs(axis @ n) - 0.4 * arch
                    if hanging:
                        loss += relief[k]
                    if lower:
                        loss += _layer_cost(lower, q, n, (q - hit.points) @ n, region, gap)
                        # A small embedded corner is easily hidden by an otherwise
                        # well-supported broad face. Score the depth of its contact
                        # tail against the union, not the area of thin sheets alone.
                        clearance = np.minimum.reduce(
                            [
                                body.signed_distance(q, closest=hit),
                                *(layer.signed_distance(q) for layer in lower),
                            ]
                        )
                        depth = np.maximum(0, gap - clearance)
                        loss += (depth.max() + np.quantile(depth, 0.95)) / region
                candidates.append(
                    (
                        sym,
                        enclosed or arch > 0.15,
                        loss,
                        mat,
                        floor,
                        n if seated and supported_chain else None,
                        enclosed,
                    )
                )
    if not candidates:
        raise ValueError("degenerate part orientation or target region")
    best_sym = min(row[0] for row in candidates)

    def rank(row):
        sym, coaxial, loss = row[:3]
        broken = best_sym < 0.02 and sym > max(0.04, 3 * best_sym)
        return broken, not coaxial, loss

    _, _, _, mat, floor, support, enclosed = min(candidates, key=rank)
    result = mat, pivot, floor
    return (*result, support, enclosed) if return_support else result
