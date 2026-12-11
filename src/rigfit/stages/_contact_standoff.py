"""Visual silhouette-excess pull and L1-sparse side-view standoff preservation for S5."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw
from scipy import sparse
from scipy.ndimage import binary_dilation, distance_transform_edt
from scipy.sparse.linalg import LinearOperator, cg
from scipy.spatial import cKDTree

from rigfit.core.topology import edges, graph, unit
from rigfit.core.types import Mesh

from ._contact_geometry import _damp_inversions, _inverted_faces
from ._contact_support import _strain_limit
from .contact import _rotations

__all__ = ["refine_visual_profile", "standoff_anchor_mask"]


def _downsample_mask(mask: np.ndarray, size: int) -> np.ndarray:
    h, w = mask.shape
    scale = min(1.0, size / max(h, w))
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    if (nh, nw) == (h, w):
        return np.asarray(mask, dtype=bool)
    return (
        np.asarray(
            Image.fromarray(mask.astype(np.uint8) * 255).resize((nw, nh), Image.Resampling.NEAREST)
        )
        > 127
    )


def _scaled_projection(view, shape_hw: tuple[int, int]) -> tuple[np.ndarray, float]:
    orig_h, orig_w = view.foreground.shape
    nh, nw = shape_hw
    sx = nw / max(orig_w, 1)
    sy = nh / max(orig_h, 1)
    p = view.projection.copy().astype(float)
    p[0] *= sx
    p[1] *= sy
    p[0, 3] += 0.5 * (sx - 1.0)
    p[1, 3] += 0.5 * (sy - 1.0)
    px_per_m = float(0.5 * (np.linalg.norm(p[0, :3]) + np.linalg.norm(p[1, :3])))
    return p, max(px_per_m, 1e-6)


def _restore_double_walls(x: np.ndarray, outer: np.ndarray, carrier_data) -> np.ndarray:
    cr, cf, mapping, off, _ = carrier_data
    rot = _rotations(cr, outer, edges(cf))
    out = np.empty_like(x)
    out[:] = outer[mapping] + np.einsum("nij,nj->ni", rot[mapping], off)
    return out


def _is_side_view(view, forward: np.ndarray) -> bool:
    return view.name in ("left", "right") or (
        view.direction is not None and abs(float(view.direction @ forward)) < 0.35
    )


def standoff_anchor_mask(
    ctx,
    rest: np.ndarray,
    views_or_faces,
    field_or_views,
    gap_or_field,
    gap_opt: float | None = None,
    *,
    grid_size: int = 256,
) -> np.ndarray:
    """Identify collision-free vertices projecting into side-view confirmed concept overhang."""
    if gap_opt is not None:
        faces, views, field, gap = views_or_faces, field_or_views, gap_or_field, float(gap_opt)
    else:
        faces, views, field, gap = None, views_or_faces, field_or_views, float(gap_or_field)
    n = len(rest)
    keep = np.zeros(n, dtype=bool)
    if not views:
        return keep
    sd_body = field.ordered_sample(rest)[0]
    clear = sd_body > max(4.0 * gap, 0.022 * ctx.scale)
    if not clear.any():
        return keep

    # Never anchor vertices within 2 rings of any body collision or tight contact
    if faces is not None and len(faces):
        near_hit = sd_body < max(2.2 * gap, 0.006 * ctx.scale)
        if near_hit.any():
            adj = graph(faces, n)
            blocked = near_hit.astype(np.float64)
            for _ in range(2):
                blocked = np.maximum(blocked, (adj @ blocked) > 0)
            clear = clear & (blocked == 0)
            if not clear.any():
                return keep

    side_views = [v for v in views if _is_side_view(v, ctx.forward)]
    for v in side_views:
        if v.projection is None or v.foreground is None or v.base_foreground is None:
            continue
        fg_s = _downsample_mask(v.foreground, grid_size)
        base_s = _downsample_mask(v.base_foreground, grid_size)
        nh, nw = fg_s.shape
        overhang = fg_s & ~binary_dilation(base_s, iterations=3)
        if v.mask is not None:
            m_s = _downsample_mask(v.mask, grid_size)
            overhang = overhang & binary_dilation(m_s, iterations=2)
        if not overhang.any():
            continue
        p_mat, _ = _scaled_projection(v, (nh, nw))
        uv = rest @ p_mat[:, :3].T + p_mat[:, 3][None, :]
        ix = np.rint(uv[:, 0]).astype(int)
        iy = np.rint(uv[:, 1]).astype(int)
        in_img = (ix >= 0) & (ix < nw) & (iy >= 0) & (iy < nh)
        hit = np.zeros(n, dtype=bool)
        idx = np.flatnonzero(in_img & clear)
        if len(idx):
            hit[idx] = overhang[iy[idx], ix[idx]]
            keep |= hit

    # Cap anchored fraction to the highest-clearance overhang vertices so we never freeze a whole shell
    if keep.mean() > 0.35:
        thresh = float(np.quantile(sd_body[keep], 0.65))
        keep &= sd_body >= thresh
    return keep


def _solve_smooth_displacement(
    rest: np.ndarray,
    x: np.ndarray,
    faces: np.ndarray,
    target_disp: np.ndarray,
    weights: np.ndarray,
    *,
    smooth_weight: float = 2.5,
    keep_weight: float = 0.25,
    max_step_m: float = 0.06,
) -> np.ndarray:
    n = len(x)
    adj = graph(faces, n)
    deg = np.asarray(adj.sum(1)).ravel()
    lap = sparse.diags(deg) - adj
    w_tot = weights + np.where(weights > 0, 0.0, keep_weight)
    lhs = (smooth_weight * lap + sparse.diags(w_tot)).tocsr()
    rhs = weights[:, None] * target_disp
    inv_diag = 1.0 / np.maximum(smooth_weight * deg + w_tot, 1e-12)
    precond = LinearOperator((n, n), matvec=lambda v: inv_diag * v, dtype=np.float64)
    u = np.empty((n, 3), dtype=np.float64)
    for k in range(3):
        sol, _ = cg(lhs, rhs[:, k], rtol=2e-3, maxiter=30, M=precond)
        u[:, k] = sol
    norm = np.linalg.norm(u, axis=1, keepdims=True)
    u *= np.minimum(1.0, max_step_m / np.maximum(norm, 1e-30))
    cand = x + u
    e = edges(faces)
    cand = _strain_limit(rest, cand, e, repeats=4)
    return _damp_inversions(x, cand, rest, faces)


def refine_visual_profile(
    ctx,
    part,
    field,
    rest: np.ndarray,
    x: np.ndarray,
    faces: np.ndarray,
    gap: float,
    walls: np.ndarray,
    carrier_data,
    views: tuple,
    tol: float,
    info: dict,
    *,
    grid_size: int = 256,
) -> np.ndarray:
    """Trim floating vertices outside concept foreground and preserve/match side-view standoffs."""
    del part, tol
    usable = [v for v in views if v.projection is not None and v.foreground is not None]
    if not usable:
        return x

    e = edges(faces)
    cur = x.copy()
    base_cross = field.count(Mesh(cur, faces), e)
    base_inv = int(_inverted_faces(rest, cur, faces).sum())

    def apply_walls(cand: np.ndarray) -> np.ndarray:
        if not len(walls):
            return cand
        _, _, _, _, rep = carrier_data
        out = _restore_double_walls(cand, cand[rep], carrier_data)
        return _damp_inversions(cur, out, rest, faces)

    def accept_monotone(cand: np.ndarray) -> tuple[np.ndarray, bool]:
        for alpha in (1.0, 0.6, 0.3):
            trial = cand if alpha == 1.0 else _damp_inversions(cur, cur + alpha * (cand - cur), rest, faces)
            trial = apply_walls(trial)
            inv = int(_inverted_faces(rest, trial, faces).sum())
            if inv > base_inv:
                continue
            cross = field.count(Mesh(trial, faces), e)
            if cross <= base_cross:
                return trial, True
        return cur, False

    # 1. Silhouette-Excess Inward Pull: pull vertices projecting strictly outside concept foreground
    n = len(cur)
    sd_cur, n_body = field.ordered_sample(cur)
    pull_sum = np.zeros((n, 3), dtype=float)
    pull_w = np.zeros(n, dtype=float)
    standoff_keep = standoff_anchor_mask(ctx, cur, faces, tuple(usable), field, gap, grid_size=grid_size)

    for v in usable:
        fg_s = _downsample_mask(v.foreground, grid_size)
        nh, nw = fg_s.shape
        dist_out = distance_transform_edt(~fg_s).astype(float)
        gy, gx = np.gradient(dist_out)
        p_mat, px_per_m = _scaled_projection(v, (nh, nw))
        right_v = unit(p_mat[0, :3])
        down_v = unit(p_mat[1, :3])

        uv = cur @ p_mat[:, :3].T + p_mat[:, 3][None, :]
        ix = np.clip(np.rint(uv[:, 0]).astype(int), 0, nw - 1)
        iy = np.clip(np.rint(uv[:, 1]).astype(int), 0, nh - 1)
        in_img = (uv[:, 0] >= 0) & (uv[:, 0] <= nw - 1) & (uv[:, 1] >= 0) & (uv[:, 1] <= nh - 1)
        margin_px = max(2.5, 0.008 * max(nh, nw))
        d_px = dist_out[iy, ix]
        outside = in_img & (d_px > margin_px) & (sd_cur > 1.5 * gap)
        if not outside.any():
            continue
        idx = np.flatnonzero(outside)
        excess_m = np.minimum((d_px[idx] - margin_px) / px_per_m, 0.08 * ctx.scale)
        g2d = np.column_stack((-gx[iy[idx], ix[idx]], -gy[iy[idx], ix[idx]]))
        gn = np.linalg.norm(g2d, axis=1, keepdims=True)
        ok = gn[:, 0] > 1e-6
        if not ok.any():
            continue
        idx = idx[ok]
        excess_m = excess_m[ok]
        g2d = g2d[ok] / gn[ok]
        dir_3d = unit(g2d[:, 0:1] * right_v[None, :] + g2d[:, 1:2] * down_v[None, :])
        # Clamp inward component along body normal so we never push into the body
        inward_comp = np.einsum("ni,ni->n", dir_3d, -n_body[idx])
        max_in = np.maximum(0.0, sd_cur[idx] - 1.35 * gap)
        step = np.where(inward_comp > 0.15, np.minimum(excess_m, max_in / np.maximum(inward_comp, 0.15)), excess_m)
        pull_sum[idx] += dir_3d * step[:, None]
        pull_w[idx] += 1.0

    excess_pulled = 0
    if (pull_w > 0).any():
        target_pull = np.zeros_like(cur)
        active_p = pull_w > 0
        target_pull[active_p] = pull_sum[active_p] / pull_w[active_p, None]
        weights = np.where(active_p, 4.0, np.where(standoff_keep, 3.0, 0.0))
        cand = _solve_smooth_displacement(
            rest, cur, faces, target_pull, weights, smooth_weight=3.0, keep_weight=0.35, max_step_m=0.075 * ctx.scale
        )
        # Ensure we never create body penetration from silhouette pull
        sd_new = field.ordered_sample(cand)[0]
        bad = sd_new < gap
        if bad.any():
            cand[bad] = cur[bad]
        cur_next, ok = accept_monotone(cand)
        if ok:
            excess_pulled = int(active_p.sum())
            cur = cur_next
            base_cross = field.count(Mesh(cur, faces), e)

    # 2. L1-Sparse Side-View Standoff Release (delta(x) >= 0) for unexplained confirmed overhang
    side_views = [
        v
        for v in usable
        if v.base_foreground is not None
        and (
            v.name in ("left", "right")
            or (v.direction is not None and abs(float(v.direction @ ctx.forward)) < 0.35)
        )
    ]
    sd_cur, n_body = field.ordered_sample(cur)
    standoff_sum = np.zeros((n, 3), dtype=float)
    standoff_w = np.zeros(n, dtype=float)
    max_reach_m = 0.085 * ctx.scale

    for v in side_views:
        fg_s = _downsample_mask(v.foreground, grid_size)
        base_s = _downsample_mask(v.base_foreground, grid_size)
        nh, nw = fg_s.shape
        overhang = fg_s & ~binary_dilation(base_s, iterations=3)
        if v.mask is not None:
            m_s = _downsample_mask(v.mask, grid_size)
            part_overhang = overhang & binary_dilation(m_s, iterations=3)
        else:
            part_overhang = overhang
        if int(part_overhang.sum()) < 8:
            continue

        p_mat, px_per_m = _scaled_projection(v, (nh, nw))
        right_v = unit(p_mat[0, :3])
        down_v = unit(p_mat[1, :3])
        uv = cur @ p_mat[:, :3].T + p_mat[:, 3][None, :]
        ix = np.rint(uv[:, 0]).astype(int)
        iy = np.rint(uv[:, 1]).astype(int)
        in_img = (ix >= 0) & (ix < nw) & (iy >= 0) & (iy < nh)

        cur_im = Image.new("1", (nw, nh), 0)
        draw = ImageDraw.Draw(cur_im)
        tri_uv = uv[faces]
        step_f = max(1, len(tri_uv) // 4000)
        for tri in tri_uv[::step_f]:
            draw.polygon(
                [
                    (float(tri[0, 0]), float(tri[0, 1])),
                    (float(tri[1, 0]), float(tri[1, 1])),
                    (float(tri[2, 0]), float(tri[2, 1])),
                ],
                fill=1,
            )
        cur_mask = np.array(cur_im, dtype=bool)
        if in_img.any():
            cur_mask[iy[in_img], ix[in_img]] = True
        cur_mask = binary_dilation(cur_mask, iterations=1)
        missing = part_overhang & ~cur_mask
        if int(missing.sum()) < 8:
            continue

        # Candidate boundary vertices: near silhouette boundary of current part
        cur_eroded = ~binary_dilation(~cur_mask, iterations=2)
        cur_edge = cur_mask & ~cur_eroded
        cand_mask = np.zeros(n, dtype=bool)
        idx_in = np.flatnonzero(in_img)
        if not len(idx_in):
            continue
        cand_mask[idx_in] = cur_edge[iy[idx_in], ix[idx_in]]
        cand_ids = np.flatnonzero(cand_mask)
        if len(cand_ids) < 3:
            continue

        miss_rc = np.argwhere(missing)
        if len(miss_rc) > 1500:
            miss_rc = miss_rc[np.linspace(0, len(miss_rc) - 1, 1500, dtype=int)]
        miss_xy = miss_rc[:, ::-1].astype(float)
        # Group boundary vertices by unique 2D pixel so all depth-stacked vertices
        # projecting to the same side-view silhouette edge lift together cleanly.
        cand_px = np.column_stack((ix[cand_ids], iy[cand_ids]))
        uniq_px, inv_px = np.unique(cand_px, axis=0, return_inverse=True)
        tree = cKDTree(uniq_px.astype(float))
        max_px = max_reach_m * px_per_m
        dists, nn = tree.query(miss_xy, distance_upper_bound=max_px)
        ok_m = np.isfinite(dists) & (dists > 1.5)
        if not ok_m.any():
            continue

        px_buckets: dict[int, list[np.ndarray]] = {}
        for m_i in np.flatnonzero(ok_m):
            pid = int(nn[m_i])
            delta_px = miss_xy[m_i] - uniq_px[pid].astype(float)
            px_buckets.setdefault(pid, []).append(delta_px)

        px_disp3d: dict[int, np.ndarray] = {}
        for pid, vecs in px_buckets.items():
            if len(vecs) < 2:
                continue
            arr = np.asarray(vecs, dtype=float)
            lens = np.linalg.norm(arr, axis=1)
            q_idx = int(np.argsort(lens)[int(0.75 * (len(lens) - 1))])
            d2d_m = arr[q_idx] / px_per_m
            d3d = d2d_m[0] * right_v + d2d_m[1] * down_v
            mag = float(np.linalg.norm(d3d))
            if mag > max_reach_m:
                d3d *= max_reach_m / mag
            px_disp3d[pid] = d3d

        for k_i, vid in enumerate(cand_ids):
            d3d = px_disp3d.get(int(inv_px[k_i]))
            if d3d is None:
                continue
            # Strictly outward standoff (delta(x) >= 0) relative to body normal
            if float(np.dot(d3d, n_body[vid])) < 0.0:
                continue
            standoff_sum[vid] += d3d
            standoff_w[vid] += 1.0

    standoff_lifted = 0
    if (standoff_w > 0).any():
        target_st = np.zeros_like(cur)
        act_s = standoff_w > 0
        target_st[act_s] = standoff_sum[act_s] / standoff_w[act_s, None]
        # L1-sparse weights: strong outward pull on sparse overhang boundary, zero elsewhere
        weights = np.where(act_s, 3.5, 0.0)
        cand = _solve_smooth_displacement(
            rest, cur, faces, target_st, weights, smooth_weight=4.0, keep_weight=0.60, max_step_m=max_reach_m
        )
        cur_next, ok = accept_monotone(cand)
        if ok:
            standoff_lifted = int(act_s.sum())
            cur = cur_next

    info["visual_excess_pulled"] = excess_pulled
    info["visual_standoff_protected"] = int(standoff_keep.sum())
    info["visual_standoff_lifted"] = standoff_lifted
    return cur
