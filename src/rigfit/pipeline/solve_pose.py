"""V5 Stages 3 & 4:
- Stage 3: 3D Visual-Hull Back-Projection + Full Global nvdiffrast Orientation & Ray-Crossing Armhole Search
- Stage 4: Joint All-Part Z-Buffered Differentiable nvdiffrast 9-DoF + Exact Bidirectional GPU SDF Optimization

Zero species, region, mode, or heuristic assumptions — works purely from calibrated orthographic cameras,
pixel-exact Stage 2 masks + layer order, full PBR mesh textures, and exact GPU winding-number SDF/raycasting.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.ndimage import distance_transform_edt

try:
    import nvdiffrast.torch as dr
except ImportError:  # pragma: no cover - optional CUDA renderer
    dr = None

from rigfit.pipeline.calibrate import CalibratedConceptView, _sobel_mag
from rigfit.pipeline.common import (
    CARDINAL_VIEWS,
    GpuMesh,
    NvDiffRenderer,
    OrthoCamera,
    count_ray_edge_crossings,
    generate_24_cube_rotations,
    mirror_mesh_plane,
    transform_mesh_aniso,
    unit,
)
from rigfit.pipeline.grounding import GroundingResult, PartGrounding
from rigfit.pipeline.kinematics import (
    AugmentedLagrangianDuals,
    PartKinematicSpec,
    apply_typed_scale,
    build_part_kinematic_spec,
)
from rigfit.pipeline.pnp_init import propose_pnp_poses_dense_dino
from rigfit.pipeline.warp_bvh import WarpMeshBVH, warp_sdf


def _sobel_xy(img_nhwc: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Oriented Sobel (gx, gy) [N, H, W] for NHWC float tensor."""
    gray = (0.299 * img_nhwc[..., 0] + 0.587 * img_nhwc[..., 1] + 0.114 * img_nhwc[..., 2]).unsqueeze(1)
    kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], device=img_nhwc.device, dtype=img_nhwc.dtype).view(1, 1, 3, 3) / 4.0
    ky = kx.transpose(-1, -2)
    gx = F.conv2d(gray, kx, padding=1)[:, 0]
    gy = F.conv2d(gray, ky, padding=1)[:, 0]
    return gx, gy


@dataclass
class PartPose9DoF:
    name: str
    rot: np.ndarray            # (3, 3) float32
    scale: np.ndarray          # (3,) float32 (local X, Y, Z anisotropic scale)
    trans: np.ndarray          # (3,) float32 world translation of centered mesh
    mirror_pair: bool          # True -> emit both this mesh and sagittal mirror across mid_side
    flip_raw_x: bool = False   # True -> mirror raw local X before rot (e.g. R-boot mesh placed on L foot)
    stage3_score: float = 0.0
    stage4_iou: float = 0.0
    ray_crossings: int = 0
    kinematic_spec: PartKinematicSpec | None = None


def mirror_map_from_poses(poses: dict[str, PartPose9DoF]) -> dict[str, str]:
    """Build explicit {mirror_instance_name: source_part_name} metadata from Stage 4 poses."""
    return {f"{pname}_mirror": pname for pname, pose in poses.items() if pose.mirror_pair}


def _transitive_occluders(name: str, layer_edges: list[tuple[str, str]]) -> set[str]:
    """Return all part names layered OVER `name` (outer -> inner edges)."""
    occ: set[str] = set()
    frontier = [name]
    while frontier:
        cur = frontier.pop()
        for outer, inner in layer_edges:
            if inner == cur and outer not in occ and outer != name:
                occ.add(outer)
                frontier.append(outer)
    return occ


def _mirror_matrix_plane(side_axis: np.ndarray, mid_side: float, device: str = "cuda") -> tuple[torch.Tensor, torch.Tensor]:
    """Return (M_ref [3,3], b_ref [3]) such that x_mir = x @ M_ref^T + b_ref reflects across dot(x, s) = mid_side."""
    s = unit(side_axis).astype(np.float32)
    M = np.eye(3, dtype=np.float32) - 2.0 * np.outer(s, s)
    b = (2.0 * float(mid_side) * s).astype(np.float32)
    return torch.tensor(M, device=device, dtype=torch.float32), torch.tensor(b, device=device, dtype=torch.float32)


def _split_anatomical_left_masks(
    pg: PartGrounding,
    cal_views: dict[str, CalibratedConceptView],
    b_mid: np.ndarray,
    side_axis: np.ndarray,
) -> dict[str, np.ndarray]:
    """For instance_count == 2 parts, geometrically isolate the anatomical-LEFT (+side) instance per view."""
    out: dict[str, np.ndarray] = {}
    for vn, cv in cal_views.items():
        m = pg.masks_union[vn]
        h, w = m.shape
        if vn == "left":
            out[vn] = m.copy()
        elif vn == "right":
            out[vn] = np.zeros_like(m)
        else:
            # Project character midline b_mid to column u_mid
            u_mid = float(cv.cam.world_to_px(b_mid[None, :])[0, 0])
            cols = np.arange(w)[None, :]
            # Does +side point toward +u (right) or -u (left) in this view?
            if float(np.dot(cv.cam.right, side_axis)) > 0:
                out[vn] = m & (cols >= u_mid - 2.0)
            else:
                out[vn] = m & (cols <= u_mid + 2.0)
    return out


def _detect_tube_axis(gm: GpuMesh, device: str = "cuda") -> np.ndarray | None:
    """Detect if a mesh is a genuinely hollow tube/sleeve/cuirass via area-weighted face-normal covariance.
    For a cylinder/tube/greave/gauntlet/cuirass, face normals lie predominantly perpendicular to the tube axis,
    so the smallest normal-covariance eigenvalue lambda_0 is tiny relative to lambda_1 (lambda_0 < 0.175 and
    lambda_0 / lambda_1 < 0.42), AND the local center is hollow (signed distance > 0).
    """
    sd_ctr, _, _ = gm.bvh_local.query_sdf(torch.zeros((1, 3), device=device))
    if float(sd_ctr.item()) <= 0.0:
        return None
    v = gm.mesh.vertices.astype(np.float64)
    f = gm.mesh.faces.astype(np.int64)
    if len(f) < 16:
        return None
    v0, v1, v2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    cr = np.cross(v1 - v0, v2 - v0)
    areas = 0.5 * np.linalg.norm(cr, axis=1)
    valid = areas > 1e-12
    if int(valid.sum()) < 16:
        return None
    fn = cr[valid] / (2.0 * areas[valid, None])
    w = areas[valid] / float(areas[valid].sum())
    cov = (fn * w[:, None]).T @ fn
    eig, evec = np.linalg.eigh(cov)
    if float(eig[0]) < 0.175 and (float(eig[0]) / max(float(eig[1]), 1e-8)) < 0.42:
        return unit(evec[:, 0]).astype(np.float32)
    return None


def _local_base_limb_axis(
    base_verts_np: np.ndarray,
    center: np.ndarray,
    radius: float,
    base_norms_np: np.ndarray | None = None,
    base_bvh: WarpMeshBVH | None = None,
    lumen_rad: float | None = None,
    base_is_watertight: bool = True,
) -> np.ndarray | None:
    """Detect local cylindrical base-limb axis (forearm, shin, leg, torso, barrel) inside a sphere.

    Uses surface-normal covariance (e0 < 0.18, e1 > 0.18, e0/e1 < 0.45) when normals are supplied — works
    for muscular/thick limbs where position PCA is spherical while rejecting flat planes (e1 ~ 0) and spheres.
    When `base_bvh` is supplied, also verifies that base geometry actually occupies the tube's interior
    lumen core so transverse/external hollow parts (cannons, exhausts, scopes, floating rings) are never
    coaxially snapped onto an adjacent limb or torso.
    """
    d2 = ((base_verts_np - center[None, :]) ** 2).sum(axis=1)
    in_ball = d2 <= (radius * radius)
    if int(in_ball.sum()) < 40:
        return None
    if base_bvh is not None:
        r_probe = (
            min(0.45 * float(lumen_rad), 0.25 * float(radius))
            if lumen_rad is not None and float(lumen_rad) > 0.0
            else 0.18 * float(radius)
        )
        r_probe = max(r_probe, 1e-5)
        offs = np.array([-r_probe, 0.0, r_probe], dtype=np.float32)
        gx, gy, gz = np.meshgrid(offs, offs, offs, indexing="ij")
        probe = np.asarray(center, dtype=np.float32)[None, :] + np.stack(
            [gx.ravel(), gy.ravel(), gz.ravel()], axis=-1
        )
        probe_t = torch.from_numpy(probe).to(device=base_bvh.device, dtype=torch.float32)
        if base_is_watertight:
            sd_probe, _, _ = base_bvh.query_sdf(probe_t)
            if int((sd_probe < 0.0).sum().item()) < 2:
                return None
        else:
            d_probe, _, _ = base_bvh.query_unsigned(probe_t)
            if int((d_probe < 0.45 * r_probe).sum().item()) < 2:
                return None
    if base_norms_np is not None:
        n_loc = base_norms_np[in_ball]
        if len(n_loc) > 4000:
            n_loc = n_loc[:: max(1, len(n_loc) // 4000)]
        cov_n = (n_loc.T @ n_loc) / float(len(n_loc))
        eig_n, evec_n = np.linalg.eigh(cov_n)
        if float(eig_n[0]) < 0.18 and float(eig_n[1]) > 0.18 and (float(eig_n[0]) / max(float(eig_n[1]), 1e-8)) < 0.45:
            return unit(evec_n[:, 0]).astype(np.float32)
    pts = base_verts_np[in_ball]
    if len(pts) < 30:
        return None
    if len(pts) > 4000:
        pts = pts[:: max(1, len(pts) // 4000)]
    pts_c = pts - pts.mean(axis=0, keepdims=True)
    cov = (pts_c.T @ pts_c) / float(len(pts_c))
    eig, evec = np.linalg.eigh(cov)
    if float(eig[2]) / max(float(eig[1]), 1e-8) > 2.2:
        return unit(evec[:, 2]).astype(np.float32)
    return None


def _is_midline_centered_2d(
    masks_vis: dict[str, np.ndarray],
    cal_views: dict[str, CalibratedConceptView],
    b_mid: np.ndarray,
    is_sym_mesh: bool,
    mirror_pair: bool,
) -> bool:
    """True ONLY when a non-paired symmetric mesh is actually centered on the sagittal midline in front/back views."""
    if (not is_sym_mesh) or mirror_pair:
        return False
    fb_offsets: list[float] = []
    for vn in ("front", "back"):
        if vn not in masks_vis or vn not in cal_views:
            continue
        m = masks_vis[vn]
        if int(m.sum()) < 40:
            continue
        fg_xs = np.where(cal_views[vn].fg)[1]
        if len(fg_xs) < 16:
            continue
        fg_w = max(float(fg_xs.max() - fg_xs.min()), 20.0)
        u_mid = float(cal_views[vn].cam.world_to_px(b_mid[None, :])[0, 0])
        m_xs = np.where(m)[1]
        fb_offsets.append(abs(float(m_xs.mean()) - u_mid) / fg_w)
    if not fb_offsets:
        # Bilateral side-only symmetric part (visible on both left and right profiles
        # while occluded or edge-on in front/back views, e.g. connected running boards).
        l_px = int(masks_vis["left"].sum()) if "left" in masks_vis else 0
        r_px = int(masks_vis["right"].sum()) if "right" in masks_vis else 0
        if l_px >= 40 and r_px >= 40 and min(l_px, r_px) >= 0.35 * max(l_px, r_px):
            return True
        return False
    return min(fb_offsets) < 0.085


def _compute_visual_hull_bbox(
    masks_vis: dict[str, np.ndarray],
    masks_occ: dict[str, np.ndarray],
    cal_views: dict[str, CalibratedConceptView],
    base_bounds: tuple[np.ndarray, np.ndarray],
    masks_other: dict[str, np.ndarray] | None = None,
    view_weights: dict[str, float] | None = None,
    side_half_plane: tuple[np.ndarray, float] | None = None,
    grid_n: int = 96,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Back-project calibrated orthographic masks onto a 3D voxel grid -> (vis_min, vis_max, ext_min, ext_max).

    Uses dynamic 2D-mask-aware voxel bounds (so tall fins/plumes on flat bases are never clipped),
    base-occlusion-safe orthographic carving, k-of-N view consensus fallback, strict direct-observation
    gating (direct >= 1), anatomical half-space gating for mirror pairs, and base-surface depth-shell
    bounding for single-view parts (no perpendicular carving view).
    """
    bmin, bmax = base_bounds
    bext = bmax - bmin
    pad = np.maximum(0.55 * bext, 0.25)
    lo = (bmin - pad).astype(np.float32)
    hi = (bmax + pad).astype(np.float32)

    vw_map = view_weights or {}
    raw_active = [vn for vn in cal_views if int(masks_vis[vn].sum()) >= 25]
    rel_active = [vn for vn in raw_active if float(vw_map.get(vn, 1.0)) >= 0.5]
    use_active = set(rel_active if rel_active else raw_active)

    # Dynamically expand voxel grid only where an active 2D mask reaches beyond the default base pad
    # (e.g. tall dorsal tail fin on a flat starfighter, tall crown/plume, long antenna/weapon).
    margin_m = max(0.12 * float(np.max(bext)), 0.12)
    for vn in use_active:
        cv = cal_views[vn]
        ys_m, xs_m = np.nonzero(masks_vis[vn])
        if len(xs_m) == 0:
            continue
        half_s = 0.5 * float(cv.cam.img_size)
        ppm = max(float(cv.cam.px_per_m), 1e-4)
        u_lo, u_hi = (float(xs_m.min()) - half_s) / ppm, (float(xs_m.max()) - half_s) / ppm
        v_lo, v_hi = (half_s - float(ys_m.max())) / ppm, (half_s - float(ys_m.min())) / ppm
        for du in (u_lo, u_hi):
            for dv in (v_lo, v_hi):
                p_c = cv.cam.center_3d + du * cv.cam.right + dv * cv.cam.up
                lo = np.minimum(lo, (p_c - margin_m).astype(np.float32))
                hi = np.maximum(hi, (p_c + margin_m).astype(np.float32))

    xs = np.linspace(lo[0], hi[0], grid_n, dtype=np.float32)
    ys = np.linspace(lo[1], hi[1], grid_n, dtype=np.float32)
    zs = np.linspace(lo[2], hi[2], grid_n, dtype=np.float32)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    pts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=-1)  # (N^3, 3)

    pure_vis_votes = np.zeros(len(pts), dtype=np.int32)
    vis_votes = np.zeros(len(pts), dtype=np.int32)
    ext_votes = np.zeros(len(pts), dtype=np.int32)
    direct_vis = np.zeros(len(pts), dtype=np.int32)
    direct_ext = np.zeros(len(pts), dtype=np.int32)
    in_empty_ok = np.ones(len(pts), dtype=bool)
    base_gate = np.ones(len(pts), dtype=bool)
    if side_half_plane is not None:
        s_ax, s_mid = side_half_plane
        b_side_span = max(float(np.dot(bext, np.abs(s_ax))), 0.1)
        base_gate &= (pts @ s_ax - float(s_mid)) >= (-0.02 * b_side_span)
    n_vis_views = 0
    n_ext_views = 0
    single_view_depth_gate: np.ndarray | None = None

    for vn, cv in cal_views.items():
        mv = masks_vis[vn]
        mo = masks_occ[vn]
        m_oth = masks_other[vn] if masks_other is not None else mo
        area = int(mv.sum())
        S = cv.cam.img_size
        uv = cv.cam.world_to_px(pts)
        ui = np.rint(uv[:, 0]).astype(np.int32)
        vi = np.rint(uv[:, 1]).astype(np.int32)
        in_img = (ui >= 0) & (ui < S) & (vi >= 0) & (vi < S)
        ui_c = np.clip(ui, 0, S - 1)
        vi_c = np.clip(vi, 0, S - 1)

        b_dep = cv.base_depth.detach().cpu().numpy()  # clip depth in [-1, 1], 1e6 on bg
        z_vox = ((pts - cv.cam.center_3d[None, :]) @ cv.cam.ray) / cv.cam.effective_z_half
        occ_by_base = in_img & (b_dep[vi_c, ui_c] < 1e5) & (z_vox >= b_dep[vi_c, ui_c] - 0.015)

        if vn in use_active:
            n_vis_views += 1
            n_ext_views += 1
            k = np.ones((7, 7), np.uint8)
            mv_d = cv2.dilate(mv.astype(np.uint8), k) > 0
            mo_d = cv2.dilate((mv | mo).astype(np.uint8), k) > 0
            me_d = cv2.dilate((mv | mo | m_oth).astype(np.uint8), k) > 0
            in_mv = in_img & mv_d[vi_c, ui_c]
            pure_vis_votes += in_mv.astype(np.int32)
            # RC3: Only carve voxels NOT hidden behind bare base, while direct_vis strictly requires mv_d!
            vis_votes += (in_mv | (in_img & occ_by_base)).astype(np.int32)
            ext_votes += (in_img & (me_d[vi_c, ui_c] | occ_by_base)).astype(np.int32)
            direct_vis += in_mv.astype(np.int32)
            direct_ext += (in_img & mo_d[vi_c, ui_c]).astype(np.int32)

            # Single-view depth shell: when only 1 view sees this part (e.g. side-only rock sliders or
            # back-only pocket), there is no perpendicular view to carve along cam.ray, so bound depth
            # to a physical shell around the visible outer base surface at the part's mask pixels.
            if len(use_active) == 1:
                hit = mv & (b_dep < 1e5)
                if int(hit.sum()) < 20:
                    mv_near = cv2.dilate(mv.astype(np.uint8), np.ones((19, 19), np.uint8)) > 0
                    hit = mv_near & (b_dep < 1e5)
                if int(hit.sum()) >= 10:
                    z_surf_near = float(np.percentile(b_dep[hit], 10))
                    z_surf_far = float(np.percentile(b_dep[hit], 85))
                    b_diag_vh = max(float(np.linalg.norm(bext)), 1e-6)
                    b_ray_span = max(float(np.dot(bext, np.abs(cv.cam.ray))), 0.05 * b_diag_vh)
                    shell_pad = max(0.055 * b_ray_span, 0.04 * b_diag_vh) / cv.cam.effective_z_half
                    single_view_depth_gate = (z_vox >= (z_surf_near - 1.35 * shell_pad)) & (
                        z_vox <= (z_surf_far + 0.85 * shell_pad)
                    )
        elif area < 25:
            # Part is NOT visible in this view -> valid voxels must be occluded behind bare base or another part!
            occ_by_part = in_img & (mo | m_oth)[vi_c, ui_c]
            if int((occ_by_base | occ_by_part).sum()) > 50:
                in_empty_ok &= (occ_by_base | occ_by_part)

    if single_view_depth_gate is not None and int((base_gate & single_view_depth_gate & (direct_vis >= 1)).sum()) >= 4:
        base_gate &= single_view_depth_gate

    def _consensus_bounds(
        votes: np.ndarray,
        n_tot: int,
        direct: np.ndarray,
        use_empty: bool = True,
        prefer_min_direct: int = 1,
    ) -> tuple[np.ndarray, np.ndarray]:
        gate_e = (base_gate & in_empty_ok) if use_empty else base_gate
        if n_tot >= 1:
            # ALWAYS require direct >= 1 (or >= 2 when 3+ views exist) so body-interior occ_by_base voxels
            # outside the part's silhouette can NEVER hijack the bounding box!
            min_dir_tiers = [2, 1] if (n_tot >= 3 and prefer_min_direct >= 2) else [1]
            for req_k in range(n_tot, 0, -1):
                for req_d in min_dir_tiers:
                    if req_d > req_k:
                        continue
                    vm = (votes >= req_k) & gate_e & (direct >= req_d)
                    cnt = int(vm.sum())
                    if cnt >= 4:
                        p = pts[vm]
                        if cnt >= 48:
                            return np.percentile(p, 2, axis=0).astype(np.float32), np.percentile(p, 98, axis=0).astype(np.float32)
                        return p.min(0).astype(np.float32), p.max(0).astype(np.float32)
        if use_empty:
            return _consensus_bounds(votes, n_tot, direct, use_empty=False, prefer_min_direct=prefer_min_direct)
        ctr = 0.5 * (bmin + bmax)
        return (ctr - 0.2 * bext).astype(np.float32), (ctr + 0.2 * bext).astype(np.float32)

    # Prefer pure unoccluded intersection when all active views agree cleanly; otherwise fall back to base-occlusion-safe consensus!
    pure_mask = (pure_vis_votes >= n_vis_views) & base_gate & in_empty_ok
    if n_vis_views >= 2 and int(pure_mask.sum()) >= 8:
        p_pure = pts[pure_mask]
        vmin = np.percentile(p_pure, 2, axis=0).astype(np.float32) if len(p_pure) >= 48 else p_pure.min(0).astype(np.float32)
        vmax = np.percentile(p_pure, 98, axis=0).astype(np.float32) if len(p_pure) >= 48 else p_pure.max(0).astype(np.float32)
    else:
        vmin, vmax = _consensus_bounds(vis_votes, n_vis_views, direct_vis, use_empty=True, prefer_min_direct=2)
    emin, emax = _consensus_bounds(ext_votes, n_ext_views, direct_ext, use_empty=True, prefer_min_direct=2)
    emin = np.minimum(emin, vmin)
    emax = np.maximum(emax, vmax)
    return vmin, vmax, emin, emax


def _euler_small_np(rx_deg: float, ry_deg: float, rz_deg: float) -> np.ndarray:
    ax, ay, az = np.deg2rad([rx_deg, ry_deg, rz_deg])
    cx, sx = np.cos(ax), np.sin(ax)
    cy, sy = np.cos(ay), np.sin(ay)
    cz, sz = np.cos(az), np.sin(az)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float32)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float32)
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float32)
    return (Rz @ Ry @ Rx).astype(np.float32)


def _area_reliability_weights(masks_vis: dict[str, np.ndarray], vnames: list[str]) -> dict[str, float]:
    """Weight appearance/DINOv2 orientation voting by sqrt(visible_area / max_area) clamped to [0.25, 1.0].

    Prevents tiny edge-on slivers (e.g. a 1,200 px side profile of a rear spare mount or shield) from
    outvoting a crisp 22,000 px face-on view 2-to-1, while leaving 360-degree-visible parts (~1:1:1:1) unchanged.
    """
    areas = {vn: float(masks_vis[vn].sum()) if vn in masks_vis else 0.0 for vn in vnames}
    max_area = max(areas.values(), default=0.0)
    if max_area < 16.0:
        return {vn: 0.0 for vn in vnames}
    return {
        vn: (float(np.clip(np.sqrt(a / max_area), 0.25, 1.0)) if a >= 16.0 else 0.0)
        for vn, a in areas.items()
    }


def _is_already_paired_mesh(gm: GpuMesh) -> bool:
    """Detect a bilaterally symmetric mesh that ALREADY contains separated left & right lobes
    (e.g. dual shoulder pods, gauntlets, wings, eyeglasses) via an empty midplane gap along its symmetry axis."""
    best_ax = min(gm.sym_axes, key=lambda k: gm.sym_axes[k])
    if gm.sym_axes[best_ax] >= 0.035:
        return False
    u = gm.verts_proxy[:, best_ax].detach().cpu().numpy()
    span = float(u.max() - u.min())
    if span < 1e-4:
        return False
    mid_frac = float((np.abs(u) < 0.05 * span).mean())
    left_frac = float((u < -0.05 * span).mean())
    right_frac = float((u > 0.05 * span).mean())
    return (mid_frac < 0.005) and (left_frac > 0.20) and (right_frac > 0.20)


def _score_full_pair_stage3(
    pose: PartPose9DoF,
    gm: GpuMesh,
    pg: PartGrounding,
    cal_views: dict[str, CalibratedConceptView],
    grounding: GroundingResult,
    b_mid: np.ndarray,
    side_u: np.ndarray,
    ren: NvDiffRenderer,
    device: str = "cuda",
) -> float:
    """Evaluate a candidate Stage 3 pose (including its mirror partner if mirror_pair=True)
    against the FULL multi-view silhouette union to disambiguate single-half vs pre-connected bilateral pairs."""
    vnames = [vn for vn in CARDINAL_VIEWS if vn in cal_views]
    SWEEP_RES = 256
    cams_256 = [
        OrthoCamera(
            vn, cal_views[vn].cam.right, cal_views[vn].cam.up, cal_views[vn].cam.ray,
            cal_views[vn].cam.center_3d, cal_views[vn].cam.px_per_m * (SWEEP_RES / cal_views[vn].cam.img_size), SWEEP_RES
        )
        for vn in vnames
    ]
    occ_names = _transitive_occluders(pose.name, grounding.layer_edges)
    vw_map = getattr(pg, "view_weights", None) or {vn: 1.0 for vn in vnames}

    vp = gm.verts_proxy.clone()
    fp = gm.faces_proxy
    nrm = gm.norms_proxy.clone()
    if pose.flip_raw_x:
        vp[:, 0] = -vp[:, 0]
        nrm[:, 0] = -nrm[:, 0]
        fp = fp[:, [0, 2, 1]].contiguous()
    R_t = torch.tensor(pose.rot, device=device, dtype=torch.float32)
    s_t = torch.tensor(pose.scale, device=device, dtype=torch.float32)
    t_t = torch.tensor(pose.trans, device=device, dtype=torch.float32)
    v_w = (vp * s_t[None, :]) @ R_t.T + t_t[None, :]
    n_w = F.normalize((nrm / torch.clamp(s_t[None, :], min=1e-4)) @ R_t.T, dim=-1)
    _, alp, dep = ren.render_views_vcol(v_w, fp, gm.vcol_proxy, n_w, cams_256, resolution=SWEEP_RES, shade=False, antialias=False, bg_color=0.0)
    r_alp = alp[..., 0] > 0.5
    r_dep = dep[..., 0]

    if pose.mirror_pair:
        mid_side = float(np.dot(b_mid, side_u))
        M_t, m_off = _mirror_matrix_plane(side_u, mid_side, device=device)
        v_m = v_w @ M_t.T + m_off[None, :]
        n_m = n_w @ M_t.T
        f_m = fp[:, [0, 2, 1]].contiguous()
        _, alp_m, dep_m = ren.render_views_vcol(v_m, f_m, gm.vcol_proxy, n_m, cams_256, resolution=SWEEP_RES, shade=False, antialias=False, bg_color=0.0)
        m_a = alp_m[..., 0] > 0.5
        r_dep = torch.where(m_a & ((~r_alp) | (dep_m[..., 0] < r_dep)), dep_m[..., 0], r_dep)
        r_alp = r_alp | m_a

    iou_sum = 0.0
    w_act = 0.0
    leak_pen = 0.0
    for vi, vn in enumerate(vnames):
        cv = cal_views[vn]
        mv_np = cv2.resize(pg.masks_union[vn].astype(np.float32), (SWEEP_RES, SWEEP_RES), interpolation=cv2.INTER_NEAREST) > 0.5
        mo_full = np.zeros_like(cv.fg)
        for oname in occ_names:
            mo_full |= grounding.parts[oname].masks_union[vn]
        mo_np = cv2.resize(mo_full.astype(np.float32), (SWEEP_RES, SWEEP_RES), interpolation=cv2.INTER_NEAREST) > 0.5
        fg_np = cv2.resize(cv.fg.astype(np.float32), (SWEEP_RES, SWEEP_RES), interpolation=cv2.INTER_NEAREST) > 0.5
        mv = torch.tensor(mv_np, device=device, dtype=torch.bool)
        mo = torch.tensor(mo_np, device=device, dtype=torch.bool)
        mfg = torch.tensor(fg_np, device=device, dtype=torch.bool)
        bdep = F.interpolate(cv.base_depth.view(1, 1, cv.cam.img_size, cv.cam.img_size), size=(SWEEP_RES, SWEEP_RES), mode="nearest")[0, 0]
        sky_bad = r_alp[vi] & (~mfg)
        denom = float(r_alp[vi].sum().item()) + 40.0
        if int(mv.sum().item()) >= 12:
            vw_i = float(vw_map.get(vn, 1.0))
            w_act += vw_i
            m_allow = mv | mo
            pred = r_alp[vi] & (~mo)
            inter = float((pred & mv).sum().item())
            rec = inter / (float(mv.sum().item()) + 1.0)
            prec = float((pred & m_allow).sum().item()) / (float(pred.sum().item()) + 1.0)
            f1 = 2.0 * rec * prec / (rec + prec + 1e-6)
            raw_u = float(((r_alp[vi] & (~mo)) | mv).sum().item()) + 1.0
            iou_sum += vw_i * (0.65 * f1 + 0.35 * (float((r_alp[vi] & mv).sum().item()) / raw_u))
            leak_pen += 0.65 * float(sky_bad.sum().item()) / denom
        else:
            vis_front = r_alp[vi] & (r_dep <= bdep + 0.008) & (~mo)
            leak_pen += (float(vis_front.sum().item()) + 2.4 * float(sky_bad.sum().item())) / denom
    return (iou_sum / max(w_act, 1e-6)) - 0.55 * leak_pen


def _init_single_part_stage3(
    pname: str,
    gm: GpuMesh,
    pg: PartGrounding,
    base_gpu: GpuMesh,
    cal_views: dict[str, CalibratedConceptView],
    grounding: GroundingResult,
    up: np.ndarray,
    fwd: np.ndarray,
    ren: NvDiffRenderer,
    extractor=None,
    concept_dino_feats: torch.Tensor | None = None,
    override: dict | None = None,
    device: str = "cuda",
    force_mirror_pair: bool | None = None,
    traj_out: dict | None = None,
) -> PartPose9DoF:
    """Stage 3: Visual-hull 3D bbox + global SO(3) nvdiffrast + oriented-edge + DINOv2 + ray-crossing search."""
    vnames = [vn for vn in CARDINAL_VIEWS if vn in cal_views]
    up_u = unit(up).astype(np.float32)
    fwd_u = unit(fwd - up_u * float(np.dot(fwd, up_u))).astype(np.float32)
    side_u = unit(np.cross(up_u, fwd_u)).astype(np.float32)
    char_B = np.stack([side_u, fwd_u, up_u], axis=0)  # rows = (side, fwd, up)

    b_v = base_gpu.mesh.vertices.astype(np.float32)
    b_n = base_gpu.norms_full.detach().cpu().numpy().astype(np.float32)
    b_min, b_max = b_v.min(0), b_v.max(0)
    b_mid = 0.5 * (b_min + b_max)
    mid_side = float(np.dot(b_mid, side_u))

    already_paired = _is_already_paired_mesh(gm)
    if (
        force_mirror_pair is None
        and pg.instance_count == 2
        and (not already_paired)
        and min(gm.sym_axes.values()) < 0.045
    ):
        t_mir = {} if traj_out is not None else None
        t_cen = {} if traj_out is not None else None
        p_mir = _init_single_part_stage3(
            pname, gm, pg, base_gpu, cal_views, grounding, up, fwd, ren,
            extractor=extractor, concept_dino_feats=concept_dino_feats, override=override,
            device=device, force_mirror_pair=True, traj_out=t_mir,
        )
        p_cen = _init_single_part_stage3(
            pname, gm, pg, base_gpu, cal_views, grounding, up, fwd, ren,
            extractor=extractor, concept_dino_feats=concept_dino_feats, override=override,
            device=device, force_mirror_pair=False, traj_out=t_cen,
        )
        sc_mir = _score_full_pair_stage3(p_mir, gm, pg, cal_views, grounding, b_mid, side_u, ren, device=device)
        sc_cen = _score_full_pair_stage3(p_cen, gm, pg, cal_views, grounding, b_mid, side_u, ren, device=device)
        if sc_cen > sc_mir + 0.04 and sc_cen > 0.15:
            print(f"  [stage3] {pname}: connected bilateral pair detected (single={sc_cen:.3f} > mirrored={sc_mir:.3f}) -> mirror_pair=False")
            if traj_out is not None and t_cen is not None:
                traj_out.update(t_cen)
            return p_cen
        if traj_out is not None and t_mir is not None:
            traj_out.update(t_mir)
        return p_mir

    mirror_pair = ((pg.instance_count == 2) and (not already_paired)) if force_mirror_pair is None else bool(force_mirror_pair)
    occ_names = _transitive_occluders(pname, grounding.layer_edges)

    # Visible & occluder masks per view
    if mirror_pair:
        masks_vis = _split_anatomical_left_masks(pg, cal_views, b_mid, side_u)
    else:
        masks_vis = {vn: pg.masks_union[vn] for vn in vnames}

    masks_occ = {}
    masks_other = {}
    for vn in vnames:
        mo = np.zeros_like(cal_views[vn].fg)
        for oname in occ_names:
            mo |= grounding.parts[oname].masks_union[vn]
        m_oth = np.zeros_like(cal_views[vn].fg)
        for kname in grounding.part_order:
            if kname != pname:
                m_oth |= grounding.parts[kname].masks_union[vn]
        # In the opposite profile view of a mirror pair (where the excluded right-side twin sits
        # directly in front of the anatomical-left half), treat the twin as an occluder so neither
        # visual-hull carving nor empty-view leakage penalizes protruding left-side geometry.
        if mirror_pair and int(masks_vis[vn].sum()) < 25:
            twin_m = pg.masks_union[vn] & (~masks_vis[vn])
            mo |= twin_m
            m_oth |= twin_m
        masks_occ[vn] = mo
        masks_other[vn] = m_oth

    # 1. Exact 3D Visual Hull bounding boxes (visible, part-occluded, & base-occluded mounting extension)
    b_scale_s3 = max(float(base_gpu.extent), 1e-6)
    vw_map = getattr(pg, "view_weights", None) or {vn: 1.0 for vn in vnames}
    vmin, vmax, emin, emax = _compute_visual_hull_bbox(
        masks_vis,
        masks_occ,
        cal_views,
        (b_min, b_max),
        masks_other=masks_other,
        view_weights=vw_map,
        side_half_plane=(side_u, mid_side) if mirror_pair else None,
    )
    has_occ = (float(np.max(emax - vmax)) > 0.015 * b_scale_s3) or (
        float(np.max(vmin - emin)) > 0.015 * b_scale_s3
    )
    masks_base_occ = {}
    for vn in vnames:
        mv = masks_vis[vn]
        ys_m, xs_m = np.nonzero(mv)
        if len(ys_m) >= 16:
            vis_span = max(int(ys_m.max() - ys_m.min() + 1), int(xs_m.max() - xs_m.min() + 1))
            r_halo = min(24, max(8, int(round(0.16 * vis_span))))
            k_halo = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_halo + 1, 2 * r_halo + 1))
            halo = (
                (cv2.dilate(mv.astype(np.uint8), k_halo) > 0)
                & (cal_views[vn].base_depth.detach().cpu().numpy() < 50.0)
                & (~mv)
            )
            masks_base_occ[vn] = masks_occ[vn] | halo
        else:
            masks_base_occ[vn] = masks_occ[vn]
    _, _, b_emin, b_emax = _compute_visual_hull_bbox(
        masks_vis,
        masks_base_occ,
        cal_views,
        (b_min, b_max),
        masks_other=masks_other,
        view_weights=vw_map,
        side_half_plane=(side_u, mid_side) if mirror_pair else None,
    )
    has_base_occ = (float(np.max(b_emax - emax)) > 0.015 * b_scale_s3) or (
        float(np.max(emin - b_emin)) > 0.015 * b_scale_s3
    )

    # Prepare 256x256 GPU target tensors for fast global sweep
    SWEEP_RES = 256
    cams_256 = []
    t_vis_list, t_occ_list, t_fg_list, t_rgb_list, t_bdep_list, t_bg_list = [], [], [], [], [], []
    active_flags = []
    view_w_list = []
    for vn in vnames:
        cv = cal_views[vn]
        c_old = cv.cam
        cams_256.append(
            OrthoCamera(vn, c_old.right, c_old.up, c_old.ray, c_old.center_3d, c_old.px_per_m * (SWEEP_RES / c_old.img_size), SWEEP_RES)
        )
        mv = cv2.resize(masks_vis[vn].astype(np.float32), (SWEEP_RES, SWEEP_RES), interpolation=cv2.INTER_NEAREST) > 0.5
        mo = cv2.resize(masks_occ[vn].astype(np.float32), (SWEEP_RES, SWEEP_RES), interpolation=cv2.INTER_NEAREST) > 0.5
        mfg = cv2.resize(cv.fg.astype(np.float32), (SWEEP_RES, SWEEP_RES), interpolation=cv2.INTER_NEAREST) > 0.5
        rgb = cv2.resize(cv.rgb, (SWEEP_RES, SWEEP_RES), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        bdep = F.interpolate(cv.base_depth.view(1, 1, c_old.img_size, c_old.img_size), size=(SWEEP_RES, SWEEP_RES), mode="nearest")[0, 0]
        b_rgb_256 = cv2.resize(cv.base_rgb, (SWEEP_RES, SWEEP_RES), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        t_vis_list.append(torch.tensor(mv, device=device, dtype=torch.bool))
        t_occ_list.append(torch.tensor(mo, device=device, dtype=torch.bool))
        t_fg_list.append(torch.tensor(mfg, device=device, dtype=torch.bool))
        t_rgb_list.append(torch.tensor(rgb, device=device, dtype=torch.float32))
        t_bdep_list.append(bdep)
        t_bg_list.append(torch.tensor(b_rgb_256, device=device, dtype=torch.float32))
        active_flags.append(bool(mv.sum() >= 12))
        view_w_list.append(float(vw_map.get(vn, 1.0)))

    t_vis = torch.stack(t_vis_list, dim=0)    # (V, H, W) bool
    t_occ = torch.stack(t_occ_list, dim=0)    # (V, H, W) bool
    t_fg = torch.stack(t_fg_list, dim=0)      # (V, H, W) bool
    t_rgb = torch.stack(t_rgb_list, dim=0)    # (V, H, W, 3)
    t_gx, t_gy = _sobel_xy(t_rgb)             # (V, H, W) oriented edges!
    t_bdep = torch.stack(t_bdep_list, dim=0)  # (V, H, W)

    # Precompute high-contrast detail weights per view (buckles, gold stars, trim, buttons get up to 5x weight!)
    t_det_w_list = []
    for vi in range(len(vnames)):
        mv = t_vis[vi]
        if int(mv.sum().item()) >= 12:
            med_col = t_rgb[vi][mv].median(dim=0).values
            cdiff = (t_rgb[vi] - med_col[None, None, :]).norm(dim=-1)
            dw = (1.0 + 4.5 * cdiff).clamp(1.0, 5.0)
        else:
            dw = torch.ones((SWEEP_RES, SWEEP_RES), device=device)
        t_det_w_list.append(dw)
    t_det_w = torch.stack(t_det_w_list, dim=0)  # (V, H, W)

    # Candidate hull boxes: visible box + part-occluded H_ext + lightweight base-occluded mounting shifts
    box_cands: list[tuple[np.ndarray, np.ndarray]] = [(vmin, vmax)]
    if has_occ:
        for frac in (0.20, 0.50, 0.85, 1.0):
            b_lo = vmin * (1.0 - frac) + emin * frac
            b_hi = vmax * (1.0 - frac) + emax * frac
            box_cands.append((b_lo.astype(np.float32), b_hi.astype(np.float32)))
    if has_base_occ:
        for frac in (0.12, 0.22):
            b_lo = vmin * (1.0 - frac) + b_emin * frac
            b_hi = vmax * (1.0 - frac) + b_emax * frac
            box_cands.append((b_lo.astype(np.float32), b_hi.astype(np.float32)))

    vp_orig = gm.verts_proxy
    fp_orig = gm.faces_proxy
    nrm_orig = gm.norms_proxy
    vcol_p = gm.vcol_proxy
    # Universal chiral handedness verification: test both proper SO(3) (flip_x=False) and reflected (flip_x=True)
    # orientations on all parts; non-mirrored single parts apply a proper-rotation parsimony penalty (-0.08) so
    # symmetric and correctly-handed meshes always stay det=+1 while genuinely mirror-inverted generated parts recover.
    flip_opts = [False, True]
    area_w_map = _area_reliability_weights(masks_vis, vnames)

    sym_axes_valid = [ax for ax, v in gm.sym_axes.items() if v < 0.035]
    is_sym_mesh = (len(sym_axes_valid) > 0) and (not mirror_pair)
    # RC4: Only treat a symmetric count=1 part as midline-centered when its 2D masks are actually centered!
    is_midline_sym = _is_midline_centered_2d(masks_vis, cal_views, b_mid, is_sym_mesh, mirror_pair)

    # RC1: Universal hollow-tube axis detection (gauntlets, greaves, sleeves, cuirasses) + local base limb axis
    tube_axis_local = _detect_tube_axis(gm, device=device)
    limb_cell = max(0.02 * b_scale_s3, 1e-6)
    local_limb_cache: dict[tuple[int, int, int, int], np.ndarray | None] = {}

    def _get_local_limb(ctr_np: np.ndarray, rad: float, lumen_rad: float) -> np.ndarray | None:
        key = (
            int(round(ctr_np[0] / limb_cell)),
            int(round(ctr_np[1] / limb_cell)),
            int(round(ctr_np[2] / limb_cell)),
            int(round(lumen_rad / limb_cell)),
        )
        if key not in local_limb_cache:
            local_limb_cache[key] = _local_base_limb_axis(
                b_v,
                ctr_np,
                rad,
                base_norms_np=b_n,
                base_bvh=base_gpu.bvh_local,
                lumen_rad=lumen_rad,
                base_is_watertight=base_gpu.is_watertight,
            )
        return local_limb_cache[key]

    base_ea = base_gpu.sample_edges_a
    base_eb = base_gpu.sample_edges_b
    part_spts = gm.sample_pts[:1024]
    fx_diag_t = torch.tensor([-1.0, 1.0, 1.0], device=device, dtype=torch.float32)
    side_u_t = torch.tensor(side_u, device=device, dtype=torch.float32)
    mir_side_sign = 1.0 if float(np.dot(0.5 * (vmin + vmax), side_u)) >= mid_side else -1.0

    def _compute_pose_transform(
        R_np: np.ndarray,
        b_lo: np.ndarray,
        b_hi: np.ndarray,
        flip_x: bool,
        scale_mode: str = "mean2",
        direct_st: tuple[float, np.ndarray] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, np.ndarray, np.ndarray, float, torch.Tensor, torch.Tensor]:
        """Compute transformed proxy (v_w, n_w, s_vec, t_np, s_iso, R_t, t_t) with hard mirror half-space clamp."""
        vp = vp_orig.clone()
        nrm = nrm_orig.clone()
        if flip_x:
            vp[:, 0] = -vp[:, 0]
            nrm[:, 0] = -nrm[:, 0]

        R_t = torch.tensor(R_np, device=device, dtype=torch.float32)
        v_rot = vp @ R_t.T

        if direct_st is not None:
            s_iso = float(direct_st[0])
            t_np = np.asarray(direct_st[1], dtype=np.float32).copy()
            s_vec = np.array([s_iso, s_iso, s_iso], dtype=np.float32)
        else:
            r_min = v_rot.min(0).values.cpu().numpy()
            r_max = v_rot.max(0).values.cpu().numpy()
            r_ext = np.maximum(r_max - r_min, 1e-4)
            h_ext = np.maximum(b_hi - b_lo, 0.02)
            ratios = h_ext / r_ext
            use_ctr = scale_mode.endswith("_ctr")
            sm_base = scale_mode[:-4] if use_ctr else scale_mode
            if sm_base == "hi85":
                s_iso = float(np.clip(np.percentile(ratios, 85), 0.15 * np.min(ratios), 1.8 * np.median(ratios)))
            else:
                big2 = np.argsort(h_ext)[-2:]
                s_iso = float(np.clip(np.mean(ratios[big2]), 0.15 * np.min(ratios), 1.8 * np.median(ratios)))
            s_vec = np.array([s_iso, s_iso, s_iso], dtype=np.float32)
            r_ref = (v_rot.mean(0).cpu().numpy() if use_ctr else 0.5 * (r_min + r_max)) * s_iso
            t_np = (0.5 * (b_lo + b_hi) - r_ref).astype(np.float32)
            if is_midline_sym:
                t_np = t_np + (mid_side - float(np.dot(t_np, side_u))) * side_u * 0.5

        t_t = torch.tensor(t_np, device=device, dtype=torch.float32)
        v_w = v_rot * s_iso + t_t[None, :]
        # Phase 3 hard mirror-twin half-space clamp: prevents midline crossing & mirror-twin self-collision!
        if mirror_pair:
            s_proj = mir_side_sign * ((v_w * side_u_t[None, :]).sum(dim=-1) - mid_side)
            min_proj = float(s_proj.min().item())
            min_clear = 0.002 * b_scale_s3
            if min_proj < min_clear:
                shift = min(min_clear - min_proj, 0.15 * b_scale_s3)
                t_np = (t_np + (mir_side_sign * shift) * side_u).astype(np.float32)
                t_t = torch.tensor(t_np, device=device, dtype=torch.float32)
                v_w = v_rot * s_iso + t_t[None, :]

        n_w = nrm @ R_t.T
        return v_w, n_w, s_vec, t_np, s_iso, R_t, t_t

    def _geom_priors(
        R_np: np.ndarray,
        b_lo: np.ndarray,
        b_hi: np.ndarray,
        flip_x: bool,
        t_np: np.ndarray,
        v_w: torch.Tensor,
    ) -> float:
        sym_sc = 0.0
        if is_midline_sym:
            sym_sc = max(abs(float(np.dot(R_np[:, ax], side_u))) for ax in sym_axes_valid)
        tube_pen = 0.0
        if tube_axis_local is not None:
            h_ext = np.maximum(b_hi - b_lo, 0.01 * b_scale_s3)
            rad = max(0.60 * float(np.max(h_ext)), 0.08 * b_scale_s3)
            lumen_rad = 0.5 * float(np.min(h_ext))
            u_limb = _get_local_limb(t_np, rad, lumen_rad)
            if u_limb is not None:
                u_loc = tube_axis_local.copy()
                if flip_x:
                    u_loc[0] = -u_loc[0]
                u_w = R_np @ u_loc
                tube_pen = 0.42 * (1.0 - float(np.dot(u_w, u_limb)) ** 2)
        chiral_pen = 0.08 if (flip_x and not mirror_pair) else 0.0
        mir_pen = (
            _mirror_midline_crossing_penalty(v_w, side_u_t, mid_side, mir_side_sign, b_scale_s3)
            if mirror_pair
            else 0.0
        )
        return 0.14 * sym_sc - tube_pen - chiral_pen - mir_pen

    def _eval_candidates_batch(
        specs: list[tuple[np.ndarray, np.ndarray, np.ndarray, bool, str, tuple[float, np.ndarray] | None]],
        chunk_size: int = 24,
    ) -> list[tuple[float, np.ndarray, np.ndarray]]:
        """Vectorized batched GPU Pass-1/tilt scorer (~15x faster than sequential render_views_vcol calls)."""
        results: list[tuple[float, np.ndarray, np.ndarray] | None] = [None] * len(specs)
        w_act_sum = max(sum(view_w_list[vi] for vi in range(len(vnames)) if active_flags[vi]), 1e-6)
        V = len(vnames)
        for flip_val in (False, True):
            idxs = [i for i, sp in enumerate(specs) if sp[3] == flip_val]
            if not idxs:
                continue
            fp = fp_orig[:, [0, 2, 1]].contiguous() if flip_val else fp_orig
            for start in range(0, len(idxs), chunk_size):
                sub_idxs = idxs[start : start + chunk_size]
                P = len(sub_idxs)
                vw_list, nw_list, svec_list, tnp_list, prior_list = [], [], [], [], []
                for idx in sub_idxs:
                    R_np, b_lo, b_hi, fx, smode, dst = specs[idx]
                    v_w, n_w, s_vec, t_np, _, _, _ = _compute_pose_transform(R_np, b_lo, b_hi, fx, smode, dst)
                    vw_list.append(v_w)
                    nw_list.append(n_w)
                    svec_list.append(s_vec)
                    tnp_list.append(t_np)
                    prior_list.append(_geom_priors(R_np, b_lo, b_hi, fx, t_np, v_w))

                verts_b = torch.stack(vw_list, dim=0)
                norms_b = torch.stack(nw_list, dim=0)
                col, alp, dep = ren.render_poses_multiview_vcol(
                    verts_b, fp, vcol_p, norms_b, cams_256, resolution=SWEEP_RES, shade=True, bg_color=0.0
                )
                r_alp = alp > 0.5  # (P, V, H, W)
                vis_in_front = r_alp & (dep <= t_bdep[None] + 0.008)
                r_gx, r_gy = _sobel_xy(col.reshape(P * V, SWEEP_RES, SWEEP_RES, 3))
                r_gx = r_gx.view(P, V, SWEEP_RES, SWEEP_RES)
                r_gy = r_gy.view(P, V, SWEEP_RES, SWEEP_RES)

                iou_acc = torch.zeros(P, device=device, dtype=torch.float32)
                rgb_acc = torch.zeros(P, device=device, dtype=torch.float32)
                edge_acc = torch.zeros(P, device=device, dtype=torch.float32)
                occ_acc = torch.zeros(P, device=device, dtype=torch.float32)
                leak_acc = torch.zeros(P, device=device, dtype=torch.float32)

                for vi in range(V):
                    ra = r_alp[:, vi]  # (P, H, W)
                    if active_flags[vi]:
                        vw_i = view_w_list[vi]
                        mv = t_vis[vi].unsqueeze(0)        # (1, H, W)
                        mo = t_occ[vi].unsqueeze(0)
                        m_allow = mv | mo
                        pred = ra & (~mo)
                        inter_rec = (pred & mv).flatten(1).sum(dim=1).float()
                        mv_cnt = float(mv.sum().item()) + 1.0
                        rec = inter_rec / mv_cnt
                        prec = (pred & m_allow).flatten(1).sum(dim=1).float() / (pred.flatten(1).sum(dim=1).float() + 1.0)
                        f1 = 2.0 * rec * prec / (rec + prec + 1e-6)
                        raw_inter = (ra & mv).flatten(1).sum(dim=1).float()
                        raw_u = (pred | mv).flatten(1).sum(dim=1).float() + 1.0
                        v_iou = 0.65 * f1 + 0.35 * (raw_inter / raw_u)
                        iou_acc += vw_i * v_iou

                        occ_ov = (ra & mo).flatten(1).sum(dim=1).float()
                        occ_ratio = occ_ov / (inter_rec + 40.0)
                        occ_acc += vw_i * (occ_ratio - 0.85).clamp(0.0, 2.5)

                        fit_gate = 0.35 + 0.65 * v_iou
                        ov = pred & mv  # (P, H, W)
                        ov_cnt = ov.flatten(1).sum(dim=1)
                        ov_f = ov.float()
                        w_ov = t_det_w[vi].unsqueeze(0) * ov_f
                        l1_pix = (col[:, vi] - t_rgb[vi].unsqueeze(0)).abs().mean(dim=-1)
                        l1_w = (l1_pix * w_ov).flatten(1).sum(dim=1) / (w_ov.flatten(1).sum(dim=1) + 1e-5)
                        has_ov = (ov_cnt >= 20).float()
                        rgb_acc += vw_i * fit_gate * has_ov * (1.0 - 2.4 * l1_w).clamp(min=0.0)

                        gx1, gy1 = r_gx[:, vi] * ov_f, r_gy[:, vi] * ov_f
                        gx2, gy2 = t_gx[vi].unsqueeze(0) * ov_f, t_gy[vi].unsqueeze(0) * ov_f
                        dot = (gx1 * gx2 + gy1 * gy2).flatten(1).sum(dim=1)
                        n1 = torch.sqrt((gx1 * gx1 + gy1 * gy1).flatten(1).sum(dim=1) + 1e-6)
                        n2 = torch.sqrt((gx2 * gx2 + gy2 * gy2).flatten(1).sum(dim=1) + 1e-6)
                        edge_acc += vw_i * fit_gate * has_ov * (dot / (n1 * n2)).clamp(0.0, 1.0)
                    else:
                        bad = (vis_in_front[:, vi] & (~t_occ[vi].unsqueeze(0))).flatten(1).sum(dim=1).float()
                        sky_bad = (ra & (~t_fg[vi].unsqueeze(0))).flatten(1).sum(dim=1).float()
                        denom_vi = ra.flatten(1).sum(dim=1).float() + 40.0
                        leak_acc += (bad + 2.2 * sky_bad) / denom_vi

                sc_img = (
                    1.15 * (iou_acc / w_act_sum)
                    + 0.65 * (rgb_acc / w_act_sum)
                    + 0.25 * (edge_acc / w_act_sum)
                    - 0.50 * leak_acc
                    - 0.14 * (occ_acc / w_act_sum)
                ).detach().cpu().numpy()

                for j, idx in enumerate(sub_idxs):
                    results[idx] = (float(sc_img[j]) + prior_list[j], svec_list[j], tnp_list[j])
        return [r for r in results if r is not None]

    def _eval_candidate(
        R_np: np.ndarray,
        b_lo: np.ndarray,
        b_hi: np.ndarray,
        flip_x: bool,
        scale_mode: str = "mean2",
        with_crossings: bool = False,
        return_composite_512: bool = False,
        direct_st: tuple[float, np.ndarray] | None = None,
    ):
        v_w, n_w, s_vec, t_np, s_iso, R_t, t_t = _compute_pose_transform(
            R_np, b_lo, b_hi, flip_x, scale_mode=scale_mode, direct_st=direct_st
        )
        fp = fp_orig[:, [0, 2, 1]].contiguous() if flip_x else fp_orig

        if return_composite_512:
            cams_512 = [cal_views[vn].cam for vn in vnames]
            vf = gm.verts_full.clone()
            nf = gm.norms_full.clone()
            ff = gm.faces_full
            if flip_x:
                vf[:, 0] = -vf[:, 0]
                nf[:, 0] = -nf[:, 0]
                ff = gm.faces_full[:, [0, 2, 1]].contiguous()
            v_wf = (vf @ R_t.T) * s_iso + t_t[None, :]
            n_wf = nf @ R_t.T
            col5, alp5, dep5 = ren.render_views_textured(
                v_wf, ff, gm.uv_full, gm.tex_gpu, gm.vcol_full, n_wf, cams_512,
                resolution=cams_512[0].img_size, shade=True, antialias=False, bg_color=0.0,
            )
            return col5, alp5[..., 0] > 0.5, dep5[..., 0]

        col, alp, dep = ren.render_views_vcol(
            v_w, fp, vcol_p, n_w, cams_256, resolution=SWEEP_RES, shade=True, antialias=False, bg_color=0.0
        )
        r_alp = alp[..., 0] > 0.5
        r_dep = dep[..., 0]
        vis_in_front = r_alp & (r_dep <= t_bdep + 0.008)

        iou_sum = 0.0
        w_act_sum = 0.0
        leak_pen = 0.0
        occ_pen = 0.0
        rgb_sum = 0.0
        edge_sum = 0.0
        r_gx, r_gy = _sobel_xy(col)

        for vi in range(len(vnames)):
            if active_flags[vi]:
                vw_i = view_w_list[vi]
                w_act_sum += vw_i
                mv = t_vis[vi]
                m_allow = mv | t_occ[vi]
                pred = r_alp[vi] & (~t_occ[vi])
                inter_rec = float((pred & mv).sum().item())
                rec = inter_rec / (float(mv.sum().item()) + 1.0)
                prec_num = float((pred & m_allow).sum().item())
                prec = prec_num / (float(pred.sum().item()) + 1.0)
                f1 = 2.0 * rec * prec / (rec + prec + 1e-6)
                raw_inter = float((r_alp[vi] & mv).sum().item())
                raw_u = float(((r_alp[vi] & (~t_occ[vi])) | mv).sum().item()) + 1.0
                v_iou = 0.65 * f1 + 0.35 * (raw_inter / raw_u)
                iou_sum += vw_i * v_iou

                occ_ov = float((r_alp[vi] & t_occ[vi]).sum().item())
                occ_ratio = occ_ov / (inter_rec + 40.0)
                occ_pen += vw_i * min(max(0.0, occ_ratio - 0.85), 2.5)

                fit_gate = 0.35 + 0.65 * v_iou
                ov = pred & mv
                ov_cnt = int(ov.sum().item())
                if ov_cnt >= 20:
                    w_ov = t_det_w[vi][ov]
                    l1_pix = (col[vi][ov] - t_rgb[vi][ov]).abs().mean(dim=-1)
                    l1_w = float(((l1_pix * w_ov).sum() / (w_ov.sum() + 1e-5)).item())
                    rgb_sum += vw_i * fit_gate * max(0.0, 1.0 - 2.4 * l1_w)
                    gx1, gy1 = r_gx[vi][ov], r_gy[vi][ov]
                    gx2, gy2 = t_gx[vi][ov], t_gy[vi][ov]
                    dot = (gx1 * gx2 + gy1 * gy2).sum()
                    n1 = torch.sqrt((gx1 * gx1 + gy1 * gy1).sum() + 1e-6)
                    n2 = torch.sqrt((gx2 * gx2 + gy2 * gy2).sum() + 1e-6)
                    edge_sum += vw_i * fit_gate * float((dot / (n1 * n2)).clamp(0.0, 1.0).item())
            else:
                bad = vis_in_front[vi] & (~t_occ[vi])
                sky_bad = r_alp[vi] & (~t_fg[vi])
                denom_vi = float(r_alp[vi].sum().item()) + 40.0
                leak_pen += (float(bad.sum().item()) + 2.2 * float(sky_bad.sum().item())) / denom_vi

        iou_sc = iou_sum / max(w_act_sum, 1e-6)
        rgb_sc = rgb_sum / max(w_act_sum, 1e-6)
        edge_sc = edge_sum / max(w_act_sum, 1e-6)

        cross_cnt = 0
        col_pen = 0.0
        if with_crossings:
            ps = part_spts.clone()
            if flip_x:
                ps[:, 0] = -ps[:, 0]
            pw = (ps @ R_t.T) * s_iso + t_t[None, :]
            sd_pb, _, _ = base_gpu.bvh_local.query_sdf(pw)
            tol_bury = 0.010 * b_scale_s3
            bury_frac = float((sd_pb < -tol_bury).float().mean().item())
            bury_depth = float((F.relu(-sd_pb - tol_bury)).mean().item()) / max(b_scale_s3, 1e-4)
            col_pen += 0.55 * bury_frac + 1.8 * bury_depth
            s_t = torch.tensor(s_vec, device=device, dtype=torch.float32)
            R_eff = R_t * fx_diag_t[None, :] if flip_x else R_t
            cross_cnt = count_ray_edge_crossings(base_ea, base_eb, gm.bvh_local, R_eff, s_t, t_t)
            col_pen += 0.28 * min(cross_cnt / 300.0, 1.0)

        occ_sc = occ_pen / max(w_act_sum, 1e-6)
        prior_sc = _geom_priors(R_np, b_lo, b_hi, flip_x, t_np, v_w)
        score = 1.15 * iou_sc + 0.65 * rgb_sc + 0.25 * edge_sc - 0.50 * leak_pen - 0.14 * occ_sc - col_pen + prior_sc
        return score, s_vec, t_np, cross_cnt

    # Pass 1 (Phase 3): Dense 2D-3D DINOv2 Template Matching + Orthographic RANSAC PnP (continuous SO(3))
    # fused with Batched GPU 24-Cube Screening (~15x faster than sequential Pass 1!).
    ov = override or {}
    if "force_flip" in ov:
        flip_opts = [bool(ov["force_flip"])]
    excl_R = ov.get("exclude_R", None)
    rots_24 = generate_24_cube_rotations()
    box_scale_cands = [(vmin, vmax, "mean2"), (vmin, vmax, "hi85")] + [(lo, hi, "mean2") for lo, hi in box_cands[1:]]
    if has_occ:
        box_scale_cands.append((emin.astype(np.float32), emax.astype(np.float32), "hi85"))
    raw_mid_off = float(np.linalg.norm(vp_orig.mean(0).cpu().numpy())) / max(float(gm.extent), 1e-4)
    if raw_mid_off > 0.03:
        box_scale_cands.append((vmin, vmax, "mean2_ctr"))
        if has_base_occ:
            b_lo_c = (vmin * 0.70 + b_emin * 0.30).astype(np.float32)
            b_hi_c = (vmax * 0.70 + b_emax * 0.30).astype(np.float32)
            box_scale_cands.append((b_lo_c, b_hi_c, "mean2_ctr"))

    # Source A: Continuous-SO(3) PnP proposals from 18-view dense DINOv2 template matching
    pnp_props = propose_pnp_poses_dense_dino(
        gm, cal_views, masks_vis, vnames, active_flags, ren, extractor, vmin, vmax, flip_opts, device=device
    )

    # Assemble all Pass 1 candidates (PnP + 24-cube) and score in ONE batched GPU pass!
    batch_specs: list[tuple[np.ndarray, np.ndarray, np.ndarray, bool, str, tuple[float, np.ndarray] | None]] = []
    batch_groups: list[tuple[str, int, bool]] = []
    for pi, (R_p, s_p, t_p, fx_p, _) in enumerate(pnp_props):
        if excl_R is not None and float(np.trace(R_p.T @ excl_R)) > 2.15:
            continue
        grp = ("pnp", pi, fx_p)
        batch_specs.append((R_p, vmin, vmax, fx_p, "pnp_direct", (s_p, t_p)))
        batch_groups.append(grp)
        for b_lo, b_hi, smode in ((vmin, vmax, "mean2"), (vmin, vmax, "hi85")):
            batch_specs.append((R_p, b_lo, b_hi, fx_p, smode, None))
            batch_groups.append(grp)

    for flip_x in flip_opts:
        for ri, R0 in enumerate(rots_24):
            if excl_R is not None and float(np.trace(R0.T @ excl_R)) > 2.15:
                continue
            grp = ("cube", ri, flip_x)
            for b_lo, b_hi, smode in box_scale_cands:
                batch_specs.append((R0, b_lo, b_hi, flip_x, smode, None))
                batch_groups.append(grp)

    batch_res = _eval_candidates_batch(batch_specs, chunk_size=24)
    # Keep best (box, scale_mode) per rotation group!
    # Entry: (sc, R0, b_lo, b_hi, flip_x, smode, s_vec, t_np, direct_st, is_pnp)
    grp_best: dict[tuple[str, int, bool], tuple] = {}
    for spec, grp, (sc, s_vec, t_np) in zip(batch_specs, batch_groups, batch_res):
        R0, b_lo, b_hi, flip_x, smode, dst = spec
        cand = (sc, R0, b_lo, b_hi, flip_x, smode, s_vec, t_np, dst, grp[0] == "pnp")
        prev = grp_best.get(grp)
        if prev is None or sc > prev[0]:
            grp_best[grp] = cand

    rot_best = sorted(grp_best.values(), key=lambda x: -x[0])

    # Pass 1.5: Full-Resolution UV-Textured 512x512 Spatial RGB/Edge + Tight-Crop 518x518 DINOv2 Re-Ranking!
    # Guarantee top-4 distinct continuous-SO(3) PnP proposals compete alongside balanced proper/reflected cube pools!
    pnp_top = [item for item in rot_best if item[9]][:4]
    cube_only = [item for item in rot_best if not item[9]]
    if (not mirror_pair) and len(flip_opts) == 2:
        proper_cands = [item for item in cube_only if not item[4]][:10]
        refl_cands = [item for item in cube_only if item[4]][:6]
        raw_top = pnp_top + proper_cands + refl_cands
    else:
        raw_top = pnp_top + cube_only[:14]
    # Deduplicate near-identical rotations (< 10 deg) with same chirality
    top_k: list[tuple] = []
    for item in raw_top:
        if any(it[4] == item[4] and float(np.trace(it[1].T @ item[1])) > 2.97 for it in top_k):
            continue
        top_k.append(item)
    top_k = top_k[:20]
    dino_bonus: dict[int, float] = {i: 0.0 for i in range(len(top_k))}
    uv_app_bonus: dict[int, float] = {i: 0.0 for i in range(len(top_k))}
    crop_specs: list[tuple[int, int, int, int, int, torch.Tensor, float]] = []  # (vi, y0, y1, x0, x1, m37, weight)
    cf: torch.Tensor | None = None
    bdep_512_np = [cal_views[vn].base_depth.detach().cpu().numpy() for vn in vnames]

    # Precompute 512x512 GPU target tensors for high-res UV decal/trim alignment inside active views
    t_rgb_512 = torch.stack(
        [torch.tensor(cal_views[vn].rgb.astype(np.float32) / 255.0, device=device) for vn in vnames], dim=0
    )
    t_gx_512, t_gy_512 = _sobel_xy(t_rgb_512)
    t_vis_512 = torch.stack([torch.tensor(masks_vis[vn], device=device, dtype=torch.bool) for vn in vnames], dim=0)
    t_occ_512 = torch.stack([torch.tensor(masks_occ[vn], device=device, dtype=torch.bool) for vn in vnames], dim=0)
    t_det_w_512_list = []
    for vi in range(len(vnames)):
        mv5 = t_vis_512[vi]
        if int(mv5.sum().item()) >= 16:
            med5 = t_rgb_512[vi][mv5].median(dim=0).values
            cd5 = (t_rgb_512[vi] - med5[None, None, :]).norm(dim=-1)
            dw5 = (1.0 + 5.5 * cd5).clamp(1.0, 6.0)
        else:
            dw5 = torch.ones((t_rgb_512.shape[1], t_rgb_512.shape[2]), device=device)
        t_det_w_512_list.append(dw5)
    t_det_w_512 = torch.stack(t_det_w_512_list, dim=0)

    def _score_uv_appearance_512(col5: torch.Tensor, alp5: torch.Tensor) -> float:
        r_gx5, r_gy5 = _sobel_xy(col5)
        app_sum = 0.0
        w_sum = 0.0
        for vi in range(len(vnames)):
            if not active_flags[vi]:
                continue
            vw_i = view_w_list[vi] * area_w_map.get(vnames[vi], 1.0)
            mv5 = t_vis_512[vi]
            mv_cnt = float(mv5.sum().item())
            if mv_cnt < 16.0 or vw_i <= 0.0:
                continue
            w_sum += vw_i
            ov = alp5[vi] & mv5 & (~t_occ_512[vi])
            ov_cnt = int(ov.sum().item())
            if ov_cnt < 24:
                continue
            cov_gate = 0.35 + 0.65 * min(float(ov_cnt) / (mv_cnt + 1.0), 1.0)
            w_ov = t_det_w_512[vi][ov]
            l1_pix = (col5[vi][ov] - t_rgb_512[vi][ov]).abs().mean(dim=-1)
            l1_w = float(((l1_pix * w_ov).sum() / (w_ov.sum() + 1e-5)).item())
            rgb_hi = max(0.0, 1.0 - 2.3 * l1_w)
            gx1, gy1 = r_gx5[vi][ov], r_gy5[vi][ov]
            gx2, gy2 = t_gx_512[vi][ov], t_gy_512[vi][ov]
            dot = (w_ov * (gx1 * gx2 + gy1 * gy2)).sum()
            n1 = torch.sqrt((w_ov * (gx1 * gx1 + gy1 * gy1)).sum() + 1e-6)
            n2 = torch.sqrt((w_ov * (gx2 * gx2 + gy2 * gy2)).sum() + 1e-6)
            edge_hi = float((dot / (n1 * n2)).clamp(0.0, 1.0).item())
            app_sum += vw_i * cov_gate * (0.72 * rgb_hi + 0.28 * edge_hi)
        return 1.15 * (app_sum / max(w_sum, 1e-6))

    def _compose_dino_crop(vi: int, cy0: int, cy1: int, cx0: int, cx1: int, col5_np: np.ndarray, alp5_np: np.ndarray, dep5_np: np.ndarray) -> np.ndarray:
        vn = vnames[vi]
        mv_crop = masks_vis[vn][cy0:cy1, cx0:cx1]
        a_crop = alp5_np[vi, cy0:cy1, cx0:cx1]
        d_crop = dep5_np[vi, cy0:cy1, cx0:cx1]
        bd_crop = bdep_512_np[vi][cy0:cy1, cx0:cx1]
        # Inside mv: always keep rendered part (tolerates coarse Stage 3 scale); outside mv: respect base occlusion!
        vis_crop = a_crop & (mv_crop | (d_crop <= bd_crop + 0.008))
        return np.where(vis_crop[..., None], col5_np[vi, cy0:cy1, cx0:cx1], cal_views[vn].base_rgb[cy0:cy1, cx0:cx1])

    act_vis = [vi for vi in range(len(vnames)) if active_flags[vi]]
    c_crops_518: list[np.ndarray] = []
    if extractor is not None:
        for vi in act_vis:
            vn = vnames[vi]
            mv_full = masks_vis[vn]
            ys, xs = np.nonzero(mv_full)
            if len(ys) < 16:
                continue
            H, W = cal_views[vn].rgb.shape[:2]
            y0, y1, x0, x1 = int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())
            fill = float(mv_full.sum()) / float(max((y1 - y0 + 1) * (x1 - x0 + 1), 1))
            boxes: list[tuple[int, int, int, int, np.ndarray]] = []
            if fill < 0.45:
                n_cc, lbl, stats, _ = cv2.connectedComponentsWithStats(mv_full.astype(np.uint8), connectivity=8)
                comps = sorted(
                    [(int(stats[cid, cv2.CC_STAT_AREA]), cid) for cid in range(1, n_cc) if int(stats[cid, cv2.CC_STAT_AREA]) >= 40],
                    reverse=True,
                )[:2]
                if len(comps) >= 2:
                    for _, cid in comps:
                        cx, cy, cw, ch = (
                            int(stats[cid, cv2.CC_STAT_LEFT]),
                            int(stats[cid, cv2.CC_STAT_TOP]),
                            int(stats[cid, cv2.CC_STAT_WIDTH]),
                            int(stats[cid, cv2.CC_STAT_HEIGHT]),
                        )
                        pad = max(12, int(0.25 * max(cw, ch)))
                        boxes.append((max(0, cy - pad), min(H, cy + ch + pad), max(0, cx - pad), min(W, cx + cw + pad), lbl == cid))
            if not boxes:
                pad = max(16, int(0.22 * max(y1 - y0, x1 - x0)))
                boxes.append((max(0, y0 - pad), min(H, y1 + pad), max(0, x0 - pad), min(W, x1 + pad), mv_full))
            v_w = (view_w_list[vi] * area_w_map.get(vn, 1.0)) / float(len(boxes))
            for cy0, cy1, cx0, cx1, cmask in boxes:
                mc = cv2.resize(cmask[cy0:cy1, cx0:cx1].astype(np.float32), (37, 37), interpolation=cv2.INTER_AREA) > 0.20
                m37 = torch.tensor(mc, device=device, dtype=torch.bool)
                crop_specs.append((vi, cy0, cy1, cx0, cx1, m37, v_w))
                c_crops_518.append(cv2.resize(cal_views[vn].rgb[cy0:cy1, cx0:cx1], (518, 518), interpolation=cv2.INTER_LINEAR))

    imgs_518: list[np.ndarray] = []
    for idx_tk, (_, R0, b_lo, b_hi, flip_x, smode, _, _, dst, _) in enumerate(top_k):
        col5, alp5, dep5 = _eval_candidate(
            R0, b_lo, b_hi, flip_x, scale_mode=smode, return_composite_512=True, direct_st=dst
        )
        uv_app_bonus[idx_tk] = _score_uv_appearance_512(col5, alp5)
        if extractor is not None and crop_specs:
            col5_np = (col5.detach().cpu().numpy().clip(0.0, 1.0) * 255.0).astype(np.uint8)
            alp5_np = alp5.detach().cpu().numpy()
            dep5_np = dep5.detach().cpu().numpy()
            for vi, cy0, cy1, cx0, cx1, _, _ in crop_specs:
                comp = _compose_dino_crop(vi, cy0, cy1, cx0, cx1, col5_np, alp5_np, dep5_np)
                imgs_518.append(cv2.resize(comp, (518, 518), interpolation=cv2.INTER_LINEAR))

    if extractor is not None and crop_specs:
        cf = F.normalize(
            torch.tensor(extractor.extract(c_crops_518).transpose(0, 2, 3, 1), device=device, dtype=torch.float32),
            dim=-1,
        )
        feats = extractor.extract(imgs_518)
        feats_t = F.normalize(torch.tensor(feats.transpose(0, 2, 3, 1), device=device, dtype=torch.float32), dim=-1)
        n_val = len(crop_specs)
        w_tot = sum(cs[6] for cs in crop_specs if int(cs[5].sum().item()) >= 3)
        for idx in range(len(top_k)):
            sim_sum = 0.0
            for j, (_, _, _, _, _, m37, v_w) in enumerate(crop_specs):
                if int(m37.sum().item()) >= 3:
                    sim_sum += v_w * float((feats_t[idx * n_val + j][m37] * cf[j][m37]).sum(dim=-1).mean().item())
            dino_bonus[idx] = 1.65 * (sim_sum / max(w_tot, 1e-6))

    reranked = sorted(
        [(top_k[i][0] + dino_bonus[i] + uv_app_bonus[i], dino_bonus[i] + uv_app_bonus[i], top_k[i]) for i in range(len(top_k))],
        key=lambda x: -x[0],
    )
    seen_top = [(db, item) for _, db, item in reranked[:6]]

    # Pass 2: Collision-aware (box, scale_mode) re-selection + Batched Fine 3D Tilt Sweep!
    C_inv = char_B.T
    perturb_angles = [(0, 0, 0)]
    for p in (-36, -24, -12, 12, 24, 36):
        perturb_angles.append((p, 0, 0))
    if is_midline_sym:
        for y in (-10, 10):
            perturb_angles.append((0, 0, y))
        for r in (-8, 8):
            perturb_angles.append((0, r, 0))
    else:
        for y in (-20, -10, 10, 20):
            perturb_angles.append((0, 0, y))
        for r in (-15, 15):
            perturb_angles.append((0, r, 0))
        for p in (-20, 20):
            for y in (-15, 15):
                perturb_angles.append((p, 0, y))

    # Finalists: (sc_geom, R_cand, b_lo, b_hi, flip_x, smode, s_vec, t_np, cc, reuse_p15_db, orig_db, dst)
    finalists: list[tuple] = []
    for db, (_, R0, b_lo, b_hi, flip_x, smode, _, _, dst, _) in seen_top:
        b_lo_use, b_hi_use, smode_use, dst_use = b_lo, b_hi, smode, dst
        if excl_R is None or float(np.trace(R0.T @ excl_R)) <= 1.85:
            sc0, s0, t0, cc0 = _eval_candidate(
                R0, b_lo, b_hi, flip_x, scale_mode=smode, with_crossings=True, direct_st=dst
            )
            finalists.append((sc0, R0, b_lo, b_hi, flip_x, smode, s0, t0, cc0, True, db, dst))
            best_box0 = (sc0, b_lo, b_hi, smode, s0, t0, cc0, dst)
            for c_lo, c_hi, c_sm in box_scale_cands:
                if dst is None and c_sm == smode and np.allclose(c_lo, b_lo, atol=1e-4) and np.allclose(c_hi, b_hi, atol=1e-4):
                    continue
                sc_c, s_c, t_c, cc_c = _eval_candidate(R0, c_lo, c_hi, flip_x, scale_mode=c_sm, with_crossings=True)
                if sc_c > best_box0[0]:
                    best_box0 = (sc_c, c_lo, c_hi, c_sm, s_c, t_c, cc_c, None)
            if best_box0[0] > sc0 + 1e-4:
                _, b_lo_use, b_hi_use, smode_use, s_b, t_b, cc_b, dst_use = best_box0
                finalists.append((best_box0[0], R0, b_lo_use, b_hi_use, flip_x, smode_use, s_b, t_b, cc_b, False, db, dst_use))

        # Batch-screen all fine tilt perturbations in ONE GPU call, then verify top-3 with exact crossings!
        tilt_specs: list[tuple] = []
        tilt_meta: list[tuple[np.ndarray, float]] = []
        sm_tilt = "mean2" if smode_use == "pnp_direct" else smode_use
        for rx, ry, rz in perturb_angles[1:]:
            dR_char = _euler_small_np(rx, ry, rz)
            R_cand = (C_inv @ dR_char @ char_B @ R0).astype(np.float32)
            if excl_R is not None and float(np.trace(R_cand.T @ excl_R)) > 1.85:
                continue
            ang_pen = 0.04 * (abs(rx) / 36.0) + 0.04 * (abs(ry) / 36.0) + 0.05 * (abs(rz) / 36.0)
            tilt_specs.append((R_cand, b_lo_use, b_hi_use, flip_x, sm_tilt, None))
            tilt_meta.append((R_cand, ang_pen))
        if tilt_specs:
            tilt_res = _eval_candidates_batch(tilt_specs, chunk_size=24)
            ranked_tilts = sorted(
                [(tilt_res[ti][0] - tilt_meta[ti][1], ti) for ti in range(len(tilt_specs))],
                key=lambda x: -x[0],
            )[:3]
            best_tilt = None
            for _, ti in ranked_tilts:
                R_cand, ang_pen = tilt_meta[ti]
                sc, s_vec, t_np, cc = _eval_candidate(
                    R_cand, b_lo_use, b_hi_use, flip_x, scale_mode=sm_tilt, with_crossings=True
                )
                sc -= ang_pen
                if best_tilt is None or sc > best_tilt[0]:
                    best_tilt = (sc, R_cand, b_lo_use, b_hi_use, flip_x, sm_tilt, s_vec, t_np, cc, False, db, None)
            if best_tilt is not None:
                finalists.append(best_tilt)

    # Re-evaluate true 512x512 UV appearance + 518x518 tight-crop DINOv2 on all tilted finalists in one fast GPU batch!
    fin_dino = [f[10] for f in finalists]
    tilt_idxs = [i for i, f in enumerate(finalists) if not f[9]]
    if tilt_idxs:
        t_imgs: list[np.ndarray] = []
        tilt_uv_bonuses: list[float] = []
        for fi in tilt_idxs:
            _, R_c, b_lo, b_hi, flip_x, smode, _, _, _, _, _, dst_f = finalists[fi]
            col5, alp5, dep5 = _eval_candidate(
                R_c, b_lo, b_hi, flip_x, scale_mode=smode, return_composite_512=True, direct_st=dst_f
            )
            tilt_uv_bonuses.append(_score_uv_appearance_512(col5, alp5))
            if extractor is not None and crop_specs and cf is not None:
                col5_np = (col5.detach().cpu().numpy().clip(0.0, 1.0) * 255.0).astype(np.uint8)
                alp5_np = alp5.detach().cpu().numpy()
                dep5_np = dep5.detach().cpu().numpy()
                for vi, cy0, cy1, cx0, cx1, _, _ in crop_specs:
                    comp = _compose_dino_crop(vi, cy0, cy1, cx0, cx1, col5_np, alp5_np, dep5_np)
                    t_imgs.append(cv2.resize(comp, (518, 518), interpolation=cv2.INTER_LINEAR))
        if extractor is not None and crop_specs and cf is not None:
            t_feats = F.normalize(
                torch.tensor(extractor.extract(t_imgs).transpose(0, 2, 3, 1), device=device, dtype=torch.float32),
                dim=-1,
            )
            n_val = len(crop_specs)
            w_tot = sum(cs[6] for cs in crop_specs if int(cs[5].sum().item()) >= 3)
            for ti, fi in enumerate(tilt_idxs):
                sim_sum = 0.0
                for j, (_, _, _, _, _, m37, v_w) in enumerate(crop_specs):
                    if int(m37.sum().item()) >= 3:
                        sim_sum += v_w * float((t_feats[ti * n_val + j][m37] * cf[j][m37]).sum(dim=-1).mean().item())
                fin_dino[fi] = 1.65 * (sim_sum / max(w_tot, 1e-6)) + tilt_uv_bonuses[ti]
        else:
            for ti, fi in enumerate(tilt_idxs):
                fin_dino[fi] = tilt_uv_bonuses[ti]

    best_fi = max(range(len(finalists)), key=lambda i: finalists[i][0] + fin_dino[i])
    bf = finalists[best_fi]
    fine_best = (bf[0] + fin_dino[best_fi], bf[1], bf[6], bf[7], bf[4], bf[8])

    if traj_out is not None:
        cands_rec = []
        # Record diverse evaluated orientations from worst->best top candidates ending at winner
        pool_rec = list(reversed(reranked[:8]))
        for tot_sc, _db, itm in pool_rec:
            cands_rec.append({
                "rot": np.asarray(itm[1], dtype=np.float32).copy(),
                "scale": np.asarray(itm[6], dtype=np.float32).copy(),
                "trans": np.asarray(itm[7], dtype=np.float32).copy(),
                "flip_raw_x": bool(itm[4]),
                "score": float(tot_sc),
                "is_pnp": bool(itm[9]),
            })
        cands_rec.append({
            "rot": np.asarray(fine_best[1], dtype=np.float32).copy(),
            "scale": np.asarray(fine_best[2], dtype=np.float32).copy(),
            "trans": np.asarray(fine_best[3], dtype=np.float32).copy(),
            "flip_raw_x": bool(fine_best[4]),
            "score": float(fine_best[0]),
            "is_pnp": False,
        })
        traj_out["hull_box"] = [vmin.astype(np.float32).copy(), vmax.astype(np.float32).copy()]
        traj_out["mirror_pair"] = bool(mirror_pair)
        traj_out["candidates"] = cands_rec

    return PartPose9DoF(
        name=pname,
        rot=fine_best[1],
        scale=fine_best[2],
        trans=fine_best[3],
        mirror_pair=mirror_pair,
        flip_raw_x=fine_best[4],
        stage3_score=float(fine_best[0]),
        ray_crossings=int(fine_best[5]),
    )


def _rodrigues_delta(aa: torch.Tensor, max_rad: float = 0.65) -> torch.Tensor:
    """Smoothly bounded SO(3) Rodrigues matrix exp([aa_eff]_x) with ||aa_eff|| <= max_rad (~37 deg)."""
    angle = torch.linalg.norm(aa) + 1e-8
    eff_angle = max_rad * torch.tanh(angle / max_rad)
    axis = aa / angle
    x, y, z = axis[0], axis[1], axis[2]
    zero = torch.zeros((), device=aa.device, dtype=aa.dtype)
    K = torch.stack([
        torch.stack([zero, -z, y]),
        torch.stack([z, zero, -x]),
        torch.stack([-y, x, zero]),
    ])
    eye3 = torch.eye(3, device=aa.device, dtype=aa.dtype)
    return eye3 + torch.sin(eff_angle) * K + (1.0 - torch.cos(eff_angle)) * (K @ K)


def _mirror_midline_crossing_penalty(
    v_w: torch.Tensor,
    side_u_t: torch.Tensor,
    mid_side: float,
    side_sign: float,
    b_scale: float,
) -> float:
    """Penalize a mirror-pair candidate whose vertices cross the sagittal symmetry plane into its twin."""
    mid_clear = side_sign * ((v_w @ side_u_t) - mid_side)
    tol = 0.003 * max(b_scale, 1e-4)
    cross_frac = float((mid_clear < -tol).float().mean().item())
    cross_max = float(F.relu(-mid_clear - tol).max().item()) / max(b_scale, 1e-4)
    return 1.80 * cross_frac + 7.0 * cross_max


def _compute_mesh_rigidity_score(gm: GpuMesh) -> float:
    """Pure-geometry welded-topology multi-depth volumetric solidity score in [0, 1].

    Separates thin/open cloth shells (~0.0) from solid hardware AND thin tubular rigid frames
    (bullbars, halos, crowns, rollcages ~0.7-1.0) using welded manifold boundary-edge fraction
    on the intact mesh + inward SDF probing at 1.2%, 2.0%, 3.5%, and 8.0% of part diagonal.
    """
    vf_np = np.asarray(gm.mesh.vertices, dtype=np.float64)
    ff_np = np.asarray(gm.mesh.faces, dtype=np.int32)
    if len(vf_np) < 8 or len(ff_np) < 4:
        return 0.0
    _, inv = np.unique(np.round(vf_np, 5), axis=0, return_inverse=True)
    fw = inv[ff_np]
    valid = (fw[:, 0] != fw[:, 1]) & (fw[:, 1] != fw[:, 2]) & (fw[:, 2] != fw[:, 0])
    fw = fw[valid]
    if len(fw) < 4:
        return 0.0
    edges = np.sort(np.concatenate([fw[:, [0, 1]], fw[:, [1, 2]], fw[:, [2, 0]]], axis=0), axis=1)
    _, e_cnt = np.unique(edges, axis=0, return_counts=True)
    open_frac = float((e_cnt == 1).sum()) / float(max(len(e_cnt), 1))
    if open_frac > 0.025:
        return 0.0
    vp = gm.verts_proxy
    vn = gm.norms_proxy
    part_ext = float(np.linalg.norm(vf_np.max(0) - vf_np.min(0))) + 1e-6
    with torch.no_grad():
        sd12, _, _ = gm.bvh_local.query_sdf(vp - (0.012 * part_ext) * vn)
        sd20, _, _ = gm.bvh_local.query_sdf(vp - (0.020 * part_ext) * vn)
        sd35, _, _ = gm.bvh_local.query_sdf(vp - (0.035 * part_ext) * vn)
        sd80, _, _ = gm.bvh_local.query_sdf(vp - (0.080 * part_ext) * vn)
        s12 = float((sd12 < -0.001 * part_ext).float().mean().item())
        s20 = float((sd20 < -0.0015 * part_ext).float().mean().item())
        s35 = float((sd35 < -0.002 * part_ext).float().mean().item())
        s80 = float((sd80 < -0.002 * part_ext).float().mean().item())
    solid_bulk = max(0.45 * s35 + 0.55 * s80, 0.82 * s35, 0.72 * s20)
    rig_bulk = float(np.clip((solid_bulk - 0.31) / 0.28, 0.0, 1.0))
    # Thin solid tubes/rings (e.g. metal bullbars, floating halos) are solid at 1.2% depth
    # (s12 >= 0.50) even when rays exit the opposite side of the thin cross-section by 3.5-8%.
    # Hollow cloth/fleece shells stay <= 0.45 at 1.2% depth and are unaffected.
    rig_tube = float(np.clip((s12 - 0.47) / 0.18, 0.0, 1.0)) if (s12 - s80) >= 0.35 else 0.0
    return max(rig_bulk, rig_tube)


def _rigid_stage4_bounds(
    rig: float,
    mirror_pair: bool = False,
    hollow_straddle: bool = False,
) -> tuple[float, float, float, float]:
    """Map volumetric solidity rig in [0, 1] to smooth Stage 4 (max_rad, aniso_lim, w_rot, aniso_mult).

    - Bilateral mirror-pair parts keep strict rigid scale-proportion bounds while retaining angular
      headroom (~26 deg) to unwind Stage 3's coarse +-20 deg discrete yaw/roll sweep onto the limb.
    - Single-piece hollow straddling frames (large open central cavity, e.g. paired running boards,
      arches, roll bars) keep strict rigid rotation locks while allowing enough axis-scale headroom
      to span the 3D base chassis width without over-expanding along observed silhouette axes.
    """
    r = float(np.clip(rig, 0.0, 1.0))
    if hollow_straddle:
        aniso_lim = 0.28
        aniso_mult = 1.0 + 0.50 * r
    else:
        aniso_lim = 0.21 - 0.135 * r
        aniso_mult = 1.0 + 4.50 * r
    if mirror_pair:
        max_rad = max(0.65 - 0.20 * r, 0.45)
        w_rot = 0.12 + 0.14 * r
    else:
        max_rad = 0.65 - 0.38 * r
        w_rot = 0.25 + 5.00 * r
    return max_rad, aniso_lim, w_rot, aniso_mult


def solve_poses_stages3_4(
    base_gpu: GpuMesh,
    parts_gpu: dict[str, GpuMesh],
    cal_views: dict[str, CalibratedConceptView],
    grounding: GroundingResult,
    up: np.ndarray,
    fwd: np.ndarray,
    ren: NvDiffRenderer,
    extractor=None,
    n_steps: int = 280,
    repair_overrides: dict[str, dict] | None = None,
    save_proof: str | Path | None = None,
    device: str = "cuda",
    trajectory: dict | None = None,
) -> dict[str, PartPose9DoF]:
    """Run Stage 3 (Visual Hull + Global Orientation + DINOv2) followed by Stage 4 (Joint Z-Buffered 9-DoF + Bidirectional SDF)."""
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
    t0 = time.perf_counter()
    vnames = [vn for vn in CARDINAL_VIEWS if vn in cal_views]
    part_order = grounding.part_order
    K = len(part_order)

    up_u = unit(up).astype(np.float32)
    fwd_u = unit(fwd - up_u * float(np.dot(fwd, up_u))).astype(np.float32)
    side_u = unit(np.cross(up_u, fwd_u)).astype(np.float32)
    b_v = base_gpu.mesh.vertices.astype(np.float32)
    b_mid = 0.5 * (b_v.min(0) + b_v.max(0))
    mid_side = float(np.dot(b_mid, side_u))
    M_mir, b_mir = _mirror_matrix_plane(side_u, mid_side, device=device)

    # Precompute concept DINOv2 37x37 features once for Stage 3 semantic orientation re-ranking
    concept_dino_feats = None
    if extractor is not None:
        c_518 = [cv2.resize(cal_views[vn].rgb, (518, 518), interpolation=cv2.INTER_LINEAR) for vn in vnames]
        cf = extractor.extract(c_518)  # (V, 768, 37, 37)
        concept_dino_feats = F.normalize(
            torch.tensor(cf.transpose(0, 2, 3, 1), device=device, dtype=torch.float32), dim=-1
        )

    # ==================== STAGE 3: GLOBAL INITIALIZATION ====================
    ov_map = repair_overrides or {}
    poses: dict[str, PartPose9DoF] = {}
    if trajectory is not None:
        trajectory["part_order"] = list(part_order)
        trajectory["side_u"] = side_u.astype(np.float32).copy()
        trajectory["mid_side"] = float(mid_side)
        trajectory["stage3"] = {}
        trajectory["stage4_steps"] = []
    for pname in part_order:
        t_part = {} if trajectory is not None else None
        poses[pname] = _init_single_part_stage3(
            pname, parts_gpu[pname], grounding.parts[pname], base_gpu, cal_views, grounding, up, fwd, ren,
            extractor=extractor, concept_dino_feats=concept_dino_feats, override=ov_map.get(pname),
            device=device, traj_out=t_part,
        )
        p = poses[pname]
        if trajectory is not None and t_part is not None:
            t_part["winner"] = {
                "rot": p.rot.astype(np.float32).copy(),
                "scale": p.scale.astype(np.float32).copy(),
                "trans": p.trans.astype(np.float32).copy(),
                "flip_raw_x": bool(p.flip_raw_x),
                "mirror_pair": bool(p.mirror_pair),
                "score": float(p.stage3_score),
            }
            trajectory["stage3"][pname] = t_part
        print(
            f"  [Stage 3] {pname:18s}: score={p.stage3_score:+.3f} scale={p.scale[0]:.3f} "
            f"t={np.round(p.trans,3).tolist()} mir={p.mirror_pair} flip={p.flip_raw_x} cross={p.ray_crossings}",
            flush=True,
        )
    print(f"  [Stage 3] Done in {time.perf_counter() - t0:.2f}s", flush=True)

    # ==================== STAGE 4: JOINT Z-BUFFERED DIFFERENTIABLE 9-DoF ====================
    t1 = time.perf_counter()
    RES = cal_views[vnames[0]].cam.img_size  # 512
    cams = [cal_views[vn].cam for vn in vnames]
    V = len(vnames)

    # Build target tensors:
    # - target_onehot: (V, H, W, K+1) where ch 0 = BASE, ch 1..K = PART_1..K, bg = all zeros!
    # - target_fg: (V, H, W, 1)
    # - target_rgb: (V, H, W, 3)
    # - target_edge: (V, H, W, 1)
    # - per_part_dt: (K, V, H, W) signed distance transform (+ outside, - inside) masked out under occluders!
    onehot_np = np.zeros((V, RES, RES, K + 1), dtype=np.float32)
    for vi, vn in enumerate(vnames):
        lm = grounding.label_maps[vn]
        onehot_np[vi, ..., 0] = (lm == 0).astype(np.float32)
        for ki in range(K):
            onehot_np[vi, ..., ki + 1] = (lm == (ki + 1)).astype(np.float32)
    target_onehot = torch.tensor(onehot_np, device=device, dtype=torch.float32)
    target_fg = torch.stack([cal_views[vn].fg_t for vn in vnames], dim=0).unsqueeze(-1)
    target_rgb = torch.stack([cal_views[vn].rgb_t for vn in vnames], dim=0)
    target_edge = _sobel_mag(target_rgb)

    # Precompute per-part distance transform (outside mask, masked out where upper occluder sits!)
    # Also detect genuinely floating / detached accessories (e.g. halos, drones) whose 2D masks have a clear
    # air gap from the bare base silhouette in ALL views so loss_seat never pulls them down onto the body!
    part_dt_list = []
    part_vis_mask_list = []
    part_allow_mask_list = []
    part_has_view = []
    part_touches_base = []
    rev_occ_by_part_view: dict[tuple[str, str], set[str]] = {}
    for o_n, i_n, vn in getattr(grounding, "interlock_reversals", []):
        rev_occ_by_part_view.setdefault((o_n, vn), set()).add(i_n)
    k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
    k_ring = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    base_dil = {vn: cv2.dilate(cal_views[vn].base_alpha.astype(np.uint8), k_dil) > 0 for vn in vnames}
    for ki, pname in enumerate(part_order):
        occ_names = _transitive_occluders(pname, grounding.layer_edges)
        dt_v, mv_v, ma_v, hv_v = [], [], [], []
        touch_px = 0
        fg_border_hit = 0
        fg_border_tot = 0
        for vi, vn in enumerate(vnames):
            mv = grounding.parts[pname].masks_union[vn]
            mo = np.zeros_like(mv)
            for oname in occ_names | rev_occ_by_part_view.get((pname, vn), set()):
                if oname in grounding.parts:
                    mo |= grounding.parts[oname].masks_union[vn]
            has_v = int(mv.sum()) >= 20
            hv_v.append(has_v)
            if has_v:
                touch_px += int((mv & base_dil[vn]).sum())
                mv_ring = (cv2.dilate(mv.astype(np.uint8), k_ring) > 0) & (~mv)
                fg_border_tot += int(mv_ring.sum())
                fg_border_hit += int((mv_ring & (cal_views[vn].fg & (~mv))).sum())
                d_out = distance_transform_edt(~(mv | mo)).astype(np.float32) / float(RES)
            else:
                # Smooth inward-pulling DT outside the allowed occluder/base silhouette so empty-view parts
                # (e.g. side-only rock sliders) can never protrude into empty sky in front/back views.
                allow_empty = mo | cal_views[vn].base_alpha
                d_out = distance_transform_edt(~allow_empty).astype(np.float32) / float(RES)
            dt_v.append(d_out)
            mv_v.append(mv.astype(np.float32))
            ma_v.append((mv | mo).astype(np.float32))
        part_dt_list.append(torch.tensor(np.stack(dt_v), device=device, dtype=torch.float32))
        part_vis_mask_list.append(torch.tensor(np.stack(mv_v), device=device, dtype=torch.float32))
        part_allow_mask_list.append(torch.tensor(np.stack(ma_v), device=device, dtype=torch.float32))
        part_has_view.append(hv_v)
        fg_contact_ratio = float(fg_border_hit) / float(max(fg_border_tot, 1))
        part_touches_base.append((touch_px >= 20) or (fg_contact_ratio >= 0.15))

    # Precompute shaded RGB attributes for base (proxy ~12k tris) + parts (proxy ~12k tris for fast 280 iters!)
    # Base class attr: [RGB(3), onehot(K+1)] where onehot[0]=1
    b_vp = base_gpu.verts_proxy
    b_fp = base_gpu.faces_proxy
    b_oh = torch.zeros((b_vp.shape[0], K + 1), device=device, dtype=torch.float32)
    b_oh[:, 0] = 1.0
    b_nrm = base_gpu.norms_proxy

    # Precompute view-dependent light directions
    ldirs = []
    for cam in cams:
        r_t = torch.tensor(cam.ray, device=device, dtype=torch.float32)
        u_t = torch.tensor(cam.up, device=device, dtype=torch.float32)
        ldirs.append(F.normalize(-r_t * 0.85 + u_t * 0.50, dim=0))
    ldirs_t = torch.stack(ldirs, dim=0)  # (V, 3)

    # Learnable 9-DoF parameters per part
    r6_params: list[torch.Tensor] = []
    logs_params: list[torch.Tensor] = []
    trans_params: list[torch.Tensor] = []
    r6_init_list: list[torch.Tensor] = []
    part_vp_list: list[torch.Tensor] = []
    part_fp_list: list[torch.Tensor] = []
    part_nrm_list: list[torch.Tensor] = []
    part_vcol_list: list[torch.Tensor] = []
    part_oh_list: list[torch.Tensor] = []
    part_is_hollow: list[bool] = []
    part_is_sym: list[bool] = []
    part_sym_axis_list: list[torch.Tensor] = []
    part_spts_list: list[torch.Tensor] = []
    part_snrm_list: list[torch.Tensor] = []
    part_view_w_list: list[list[float]] = []
    part_axis_aniso_w: list[torch.Tensor] = []
    part_tube_local_list: list[torch.Tensor | None] = []
    part_kin_specs: list[PartKinematicSpec] = []
    mir_side_sign_list: list[float] = []

    for ki, pname in enumerate(part_order):
        gm = parts_gpu[pname]
        p = poses[pname]
        pg = grounding.parts[pname]
        vp = gm.verts_proxy.clone()
        fp = gm.faces_proxy
        nrm = gm.norms_proxy.clone()
        if p.flip_raw_x:
            vp[:, 0] = -vp[:, 0]
            nrm[:, 0] = -nrm[:, 0]
            fp = fp[:, [0, 2, 1]].contiguous()
        n_samp = min(2048, vp.shape[0])
        s_idx = torch.linspace(0, vp.shape[0] - 1, n_samp, device=device).long()
        spts = vp[s_idx].contiguous()
        snrm = F.normalize(nrm[s_idx], dim=-1).contiguous()

        part_vp_list.append(vp)
        part_fp_list.append(fp)
        part_nrm_list.append(nrm)
        part_vcol_list.append(gm.vcol_proxy)
        part_spts_list.append(spts)
        part_snrm_list.append(snrm)

        oh = torch.zeros((vp.shape[0], K + 1), device=device, dtype=torch.float32)
        oh[:, ki + 1] = 1.0
        part_oh_list.append(oh)

        # Check hollow cavity vs solid volume at local origin + pure-geometry volumetric rigidity
        sd_ctr, _, _ = gm.bvh_local.query_sdf(torch.zeros((1, 3), device=device))
        sd_ctr_f = float(sd_ctr.item())
        part_ext_k = float(np.linalg.norm(gm.mesh.vertices.max(0) - gm.mesh.vertices.min(0))) + 1e-6
        R0_t = torch.tensor(p.rot, device=device, dtype=torch.float32)
        s0_t = torch.tensor(p.scale, device=device, dtype=torch.float32)
        t0_t = torch.tensor(p.trans, device=device, dtype=torch.float32)
        v_w_init = (vp * s0_t[None, :]) @ R0_t.T + t0_t[None, :]
        sd_b_init, _, _ = base_gpu.bvh_local.query_sdf(v_w_init)
        frac_in_base = float((sd_b_init < 0.0).float().mean().item())
        hollow_straddle_k = (
            (sd_ctr_f > 0.12 * part_ext_k)
            and (not p.mirror_pair)
            and part_touches_base[ki]
            and (frac_in_base > 0.05)
        )
        part_is_hollow.append(sd_ctr_f > 0.0)
        rig_k = _compute_mesh_rigidity_score(gm)
        spec_k = build_part_kinematic_spec(
            kinematic_class=getattr(pg, "kinematic_class", "rigid"),
            attachment_mode=getattr(pg, "attachment_mode", "surface_contact"),
            rig_geom=rig_k,
            mirror_pair=p.mirror_pair,
            hollow_straddle=hollow_straddle_k,
        )
        part_kin_specs.append(spec_k)
        mir_side_sign_list.append(1.0 if float(np.dot(p.trans, side_u)) >= mid_side else -1.0)

        # RC4: Only enforce midline sagittal centering when 2D front/back masks are actually centered!
        sym_valid = [ax for ax, v in gm.sym_axes.items() if v < 0.035]
        masks_vis_k = {vn: pg.masks_union[vn] for vn in vnames}
        is_mid_k = _is_midline_centered_2d(masks_vis_k, cal_views, b_mid, len(sym_valid) > 0, p.mirror_pair)
        if is_mid_k:
            best_sym_ax = max(sym_valid, key=lambda ax: abs(float(np.dot(p.rot[:, ax], side_u))))
            aligned_sym = abs(float(np.dot(p.rot[:, best_sym_ax], side_u))) > 0.70
        else:
            best_sym_ax = 0
            aligned_sym = False
        part_is_sym.append(aligned_sym)
        e_sym = torch.zeros(3, device=device, dtype=torch.float32)
        e_sym[best_sym_ax] = 1.0
        part_sym_axis_list.append(e_sym)

        # Per-view reliability weights + RC5 per-axis silhouette observation evidence!
        vw_k_map = getattr(pg, "view_weights", None) or {vn: 1.0 for vn in vnames}
        vw_k = [float(vw_k_map.get(vn, 1.0)) for vn in vnames]
        part_view_w_list.append(vw_k)

        # Measure how well each local axis a in {0,1,2} is observed perpendicular to reliable active views:
        # e.g. dorsal_fin's thin side axis is perpendicular only to front/back (tiny area), so obs_a is low
        # and its scale is pulled strongly toward raw Tripo proportions instead of inflating into a 1m slab!
        areas_v = [float(pg.masks_union[vn].sum()) * vw_k[vi] for vi, vn in enumerate(vnames)]
        max_area_v = max(max(areas_v), 1.0)
        obs_axes = np.zeros(3, dtype=np.float32)
        for ax in range(3):
            ax_w = unit(p.rot[:, ax])
            ev_sum = 0.0
            ev_max = 0.0
            for vi, vn in enumerate(vnames):
                if areas_v[vi] >= 25.0:
                    sin_ang = float(np.sqrt(max(0.0, 1.0 - float(np.dot(ax_w, cams[vi].ray)) ** 2)))
                    a_norm = float(np.sqrt(areas_v[vi] / max_area_v))
                    ev_val = vw_k[vi] * a_norm * sin_ang
                    ev_sum += ev_val
                    ev_max = max(ev_max, ev_val)
            obs_axes[ax] = float(np.clip(0.55 * ev_max + 0.45 * min(ev_sum / 1.5, 1.0), 0.0, 1.0))
        aniso_w = (0.55 + 0.65 * (1.0 - obs_axes)) if hollow_straddle_k else (0.55 + 2.20 * (1.0 - obs_axes))
        part_axis_aniso_w.append(torch.tensor(aniso_w, device=device, dtype=torch.float32))

        t_loc = _detect_tube_axis(gm, device=device)
        if t_loc is not None:
            if p.flip_raw_x:
                t_loc = t_loc.copy()
                t_loc[0] = -t_loc[0]
            part_tube_local_list.append(torch.tensor(t_loc, device=device, dtype=torch.float32))
        else:
            part_tube_local_list.append(None)

        # Bounded axis-angle delta around Stage 3's globally optimal R0 (allows smooth +-37 deg tilt, zero 90-180 flips!)
        aa = torch.zeros(3, device=device, dtype=torch.float32, requires_grad=True)
        ls = torch.log(torch.tensor(p.scale, device=device, dtype=torch.float32)).clone().detach().requires_grad_(True)
        tr = torch.tensor(p.trans, device=device, dtype=torch.float32).clone().detach().requires_grad_(True)
        r6_params.append(aa)
        r6_init_list.append(R0_t.detach())
        logs_params.append(ls)
        trans_params.append(tr)

    side_t = torch.tensor(side_u, device=device, dtype=torch.float32)
    base_spts = base_gpu.sample_pts[:3072]

    # Map layer_edges to index pairs (outer_ki, inner_ki) & exact interlock reversal views
    name_to_ki = {n: i for i, n in enumerate(part_order)}
    layer_idx_edges = [(name_to_ki[o], name_to_ki[i]) for o, i in grounding.layer_edges if o in name_to_ki and i in name_to_ki]
    vname_to_vi = {vn: vi for vi, vn in enumerate(vnames)}
    interlock_rev_views: dict[tuple[int, int], set[int]] = {}
    for o_n, i_n, vn in getattr(grounding, "interlock_reversals", []):
        if o_n in name_to_ki and i_n in name_to_ki and vn in vname_to_vi:
            interlock_rev_views.setdefault((name_to_ki[o_n], name_to_ki[i_n]), set()).add(vname_to_vi[vn])

    opt = torch.optim.Adam(
        [
            {"params": trans_params, "lr": 0.010},
            {"params": logs_params, "lr": 0.014},
            {"params": r6_params, "lr": 0.015},
        ]
    )
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lr_lambda=lambda s: float(0.05 + 0.95 * 0.5 * (1.0 + np.cos(np.pi * s / max(n_steps, 1))))
    )
    is_base_layer = [all(o != ki for o, _ in layer_idx_edges) for ki in range(K)]

    # Precompute whole-character foreground mask + outside DT (exact & never occluded: blocks ejection into empty space!)
    fg_256_list, fg_dt_256_list = [], []
    for vn in vnames:
        fg_256 = cv2.resize(cal_views[vn].fg.astype(np.float32), (256, 256), interpolation=cv2.INTER_NEAREST) > 0.5
        fg_256_list.append(torch.tensor(fg_256.astype(np.float32), device=device, dtype=torch.float32))
        dt_fg = cv2.distanceTransform((~fg_256).astype(np.uint8), cv2.DIST_L2, 5).astype(np.float32) / 256.0
        fg_dt_256_list.append(torch.tensor(dt_fg, device=device, dtype=torch.float32))
    target_fg_256 = torch.stack(fg_256_list, dim=0)      # (V, 256, 256)
    target_fg_dt_256 = torch.stack(fg_dt_256_list, dim=0)  # (V, 256, 256)

    # Precompute view-facing rays & projection vectors for per-view concept visibility gating of interlocking layers!
    cam_rays_t = torch.stack(
        [torch.tensor(-cam.ray, device=device, dtype=torch.float32) for cam in cams], dim=0
    )  # (V, 3) points FROM scene TOWARD camera
    cam_r_t = torch.stack([torch.tensor(cam.right, device=device, dtype=torch.float32) * float(cam.px_per_m) for cam in cams], dim=0)
    cam_u_t = torch.stack([-torch.tensor(cam.up, device=device, dtype=torch.float32) * float(cam.px_per_m) for cam in cams], dim=0)
    cam_c_t = torch.stack([torch.tensor(cam.center_3d, device=device, dtype=torch.float32) for cam in cams], dim=0)
    cam_bu_t = 0.5 * float(RES) - (cam_c_t * cam_r_t).sum(dim=-1)
    cam_bv_t = 0.5 * float(RES) - (cam_c_t * cam_u_t).sum(dim=-1)

    # Pre-build base clip coords once (base is static!) + 256x256 bare base Z-buffer for exact limb-occlusion gating
    b_clips = torch.stack([cam.world_to_clip(b_vp) for cam in cams], dim=0).contiguous()  # (V, Vb, 4)
    with torch.no_grad():
        rb_256, _ = dr.rasterize(ren.ctx, b_clips, b_fp, resolution=[256, 256])
        base_z_256 = rb_256[..., 2]                # (V, 256, 256), smaller = closer to camera
        base_a_256 = (rb_256[..., 3] > 0).float()  # (V, 256, 256)
        target_base_256 = F.interpolate(
            target_onehot[..., 0].unsqueeze(1), size=(256, 256), mode="nearest"
        )[:, 0]                                    # (V, 256, 256)
    b_rgb_views = []
    for vi in range(V):
        ndotl = (b_nrm @ ldirs_t[vi]).abs().unsqueeze(-1)
        b_rgb_views.append((base_gpu.vcol_proxy * (0.58 + 0.42 * ndotl)).clamp(0.0, 1.0))
    b_attr_views = torch.stack(
        [torch.cat([b_rgb_views[vi], b_oh], dim=-1) for vi in range(V)], dim=0
    ).contiguous()  # (V, Vb, C_ATTR)

    fx_diag_s4 = torch.tensor([-1.0, 1.0, 1.0], device=device, dtype=torch.float32)
    layer_pair_idx_set = {(o, i) for o, i in layer_idx_edges} | {(i, o) for o, i in layer_idx_edges}
    b_n_s4 = base_gpu.norms_full.detach().cpu().numpy().astype(np.float32)
    b_scale_s4 = max(float(base_gpu.extent), 1e-6)
    z_half_s4_v = torch.tensor(
        [c.effective_z_half for c in cams], device=device, dtype=torch.float32
    ).view(V, 1, 1)
    part_limb_target: list[torch.Tensor | None] = []
    for ki, pname in enumerate(part_order):
        if part_tube_local_list[ki] is not None:
            p = poses[pname]
            ext_vec_k = (parts_gpu[pname].mesh.vertices.max(0) - parts_gpu[pname].mesh.vertices.min(0)) * p.scale
            ext_k = float(np.max(ext_vec_k))
            lumen_k = 0.5 * float(np.min(ext_vec_k))
            u_l = _local_base_limb_axis(
                b_v,
                p.trans,
                max(0.60 * ext_k, 0.08 * b_scale_s4),
                base_norms_np=b_n_s4,
                base_bvh=base_gpu.bvh_local,
                lumen_rad=lumen_k,
                base_is_watertight=base_gpu.is_watertight,
            )
            part_limb_target.append(torch.tensor(u_l, device=device, dtype=torch.float32) if u_l is not None else None)
        else:
            part_limb_target.append(None)

    # Phase 4: Augmented Lagrangian dual controller (updates every 24 even steps)
    al_duals = AugmentedLagrangianDuals(K, len(layer_idx_edges), device=device)
    # Standard non-convex best-iterate checkpoint per part (guards against late-step Adam divergence)
    best_iter: list[dict | None] = [None] * K
    last_pen_rms: list[float] = [0.0] * K
    last_even_step = (n_steps - 1) if ((n_steps - 1) % 2 == 0) else max(0, n_steps - 2)

    for step in range(n_steps):
        opt.zero_grad()

        # 1. Transform all K parts (+ mirrored pairs!) into world space with typed Sim(3)/aniso bounds
        R_list, s_list, t_list = [], [], []
        all_clips = [b_clips]
        all_attrs = [b_attr_views]
        all_faces = [b_fp]
        v_offset = b_vp.shape[0]
        part_world_clips = []  # for per-part DT silhouette pull

        for ki, pname in enumerate(part_order):
            spec_k = part_kin_specs[ki]
            R_k = _rodrigues_delta(r6_params[ki], max_rad=spec_k.max_rot_rad) @ r6_init_list[ki]
            s_k = apply_typed_scale(logs_params[ki], spec_k)
            t_k = trans_params[ki]
            R_list.append(R_k)
            s_list.append(s_k)
            t_list.append(t_k)

            v_w = (part_vp_list[ki] * s_k[None, :]) @ R_k.T + t_k[None, :]
            n_w = F.normalize((part_nrm_list[ki] / s_k[None, :]) @ R_k.T, dim=-1)
            clips_k = torch.stack([cam.world_to_clip(v_w) for cam in cams], dim=0)
            attrs_k = torch.stack(
                [
                    torch.cat(
                        [
                            (part_vcol_list[ki] * (0.58 + 0.42 * (n_w @ ldirs_t[vi]).abs().unsqueeze(-1))).clamp(0.0, 1.0),
                            part_oh_list[ki],
                        ],
                        dim=-1,
                    )
                    for vi in range(V)
                ],
                dim=0,
            )

            all_clips.append(clips_k)
            all_attrs.append(attrs_k)
            all_faces.append(part_fp_list[ki] + v_offset)
            v_offset += v_w.shape[0]

            if poses[pname].mirror_pair:
                v_m = v_w @ M_mir.T + b_mir[None, :]
                n_m = n_w @ M_mir.T
                clips_m = torch.stack([cam.world_to_clip(v_m) for cam in cams], dim=0)
                attrs_m = torch.stack(
                    [
                        torch.cat(
                            [
                                (part_vcol_list[ki] * (0.58 + 0.42 * (n_m @ ldirs_t[vi]).abs().unsqueeze(-1))).clamp(0.0, 1.0),
                                part_oh_list[ki],
                            ],
                            dim=-1,
                        )
                        for vi in range(V)
                    ],
                    dim=0,
                )
                f_m = part_fp_list[ki][:, [0, 2, 1]]
                all_clips.append(clips_m)
                all_attrs.append(attrs_m)
                all_faces.append(f_m + v_offset)
                v_offset += v_m.shape[0]
                # Store combined pair clips/faces for per-part DT loss
                pair_clips = torch.cat([clips_k, clips_m], dim=1).contiguous()
                pair_faces = torch.cat([part_fp_list[ki], f_m + v_w.shape[0]], dim=0).contiguous()
                part_world_clips.append((pair_clips, pair_faces))
            else:
                part_world_clips.append((clips_k.contiguous(), part_fp_list[ki]))

        # 2. SINGLE-PASS JOINT Z-BUFFERED RASTERIZATION OF BASE + ALL K PARTS AT 512x512!!
        cat_clips = torch.cat(all_clips, dim=1).contiguous()
        cat_attrs = torch.cat(all_attrs, dim=1).contiguous()
        cat_faces = torch.cat(all_faces, dim=0).contiguous()

        rast, _ = dr.rasterize(ren.ctx, cat_clips, cat_faces, resolution=[RES, RES])
        alp = (rast[..., 3:4] > 0).float()
        out, _ = dr.interpolate(cat_attrs, rast, cat_faces)
        out = out * alp
        out = dr.antialias(out, rast, cat_clips, cat_faces)
        alp = dr.antialias(alp, rast, cat_clips, cat_faces)

        pred_rgb = out[..., :3]
        pred_cls = out[..., 3:]  # (V, H, W, K+1)

        # Loss A: Per-View Balanced + Reliability & IRLS-Robust Joint Z-Buffered Multi-Class Segmentation
        loss_l1_seg = (pred_cls - target_onehot).abs().mean() * 4.0
        dice_losses = []
        rob_view_w: dict[int, list[float]] = {}
        for c in range(K + 1):
            v_dices = []
            v_ws = []
            for vi in range(V):
                pc = pred_cls[vi, ..., c]
                tc = target_onehot[vi, ..., c]
                if float(tc.sum().item()) >= 20.0:
                    inter = (pc * tc).sum()
                    denom = pc.sum() + tc.sum() + 1.0
                    d_val = 1.0 - (2.0 * inter + 1.0) / denom
                    base_w = part_view_w_list[c - 1][vi] if c >= 1 else 1.0
                    v_dices.append(d_val)
                    v_ws.append((vi, base_w))
            if v_dices:
                # RC5: After step 60, for multi-view parts (>=3 active views), apply gentle Cauchy IRLS robust weight
                # so a single artist-inconsistent turnaround view (e.g. side-swept front tail) cannot tear the 3D pose!
                w_eff_list = []
                if c >= 1 and step >= 60 and len(v_dices) >= 3:
                    d_vals_np = [float(x.detach().item()) for x in v_dices]
                    med_d = float(np.median(d_vals_np))
                    for (vi, bw), dv in zip(v_ws, d_vals_np):
                        exc = max(0.0, dv - max(med_d + 0.12, 0.25))
                        rw = bw / (1.0 + (exc / 0.22) ** 2)
                        w_eff_list.append(rw)
                else:
                    w_eff_list = [bw for _, bw in v_ws]
                if c >= 1:
                    rv = [part_view_w_list[c - 1][vi] for vi in range(V)]
                    for (vi, _), rw in zip(v_ws, w_eff_list):
                        rv[vi] = rw
                    rob_view_w[c - 1] = rv
                w_tot = sum(w_eff_list) + 1e-6
                dice_losses.append(sum(rw * dl for rw, dl in zip(w_eff_list, v_dices)) / w_tot)
        loss_dice = torch.stack(dice_losses).mean()
        # Whole-silhouette FG loss
        loss_fg = (alp - target_fg).abs().mean() * 1.5
        loss_joint_seg = 2.6 * loss_dice + 1.2 * loss_l1_seg + 0.5 * loss_fg

        # Precompute detached winning joint depth at 256x256 for Differentiable Z-Visibility Loss!
        with torch.no_grad():
            z_win_512 = rast[..., 2]  # (V, 512, 512), smaller = closer to camera
            v_win_512 = (rast[..., 3] > 0).float()
            z_win_256 = F.interpolate(z_win_512.unsqueeze(1), size=(256, 256), mode="nearest")[:, 0]
            v_win_256 = F.interpolate(v_win_512.unsqueeze(1), size=(256, 256), mode="nearest")[:, 0]

        # Loss B: Symmetric Per-Part Occlusion-Safe Silhouette + Distance-Transform Pull + Differentiable Z-Visibility (256x256)
        loss_dt = torch.tensor(0.0, device=device)
        if step % 2 == 0:
            for ki in range(K):
                pk_clips, pk_faces = part_world_clips[ki]
                rk, _ = dr.rasterize(ren.ctx, pk_clips, pk_faces, resolution=[256, 256])
                ak = (rk[..., 3:4] > 0).float()
                ak = dr.antialias(ak, rk, pk_clips, pk_faces)[..., 0]  # (V, 256, 256)
                z_k_256, _ = dr.interpolate(pk_clips[..., 2:3].contiguous(), rk, pk_faces)
                z_k_256 = z_k_256[..., 0]
                dt_256 = F.interpolate(part_dt_list[ki].unsqueeze(1), size=(256, 256), mode="bilinear", align_corners=False)[:, 0]
                mv_256 = F.interpolate(part_vis_mask_list[ki].unsqueeze(1), size=(256, 256), mode="bilinear", align_corners=False)[:, 0]
                ma_256 = F.interpolate(part_allow_mask_list[ki].unsqueeze(1), size=(256, 256), mode="bilinear", align_corners=False)[:, 0]
                vw_k = rob_view_w.get(ki, part_view_w_list[ki])
                vw_t = torch.tensor(vw_k, device=device, dtype=torch.float32).view(V, 1, 1)
                # Exact Base-Limb Occlusion Discount (tightened to 0.35 floor so hidden parts cannot grow for free!)
                z_back_tol = (0.008 * b_scale_s4) / z_half_s4_v
                z_front_tol = (0.012 * b_scale_s4) / z_half_s4_v
                occ_by_base_limb = (
                    (z_k_256.detach() > (base_z_256 + z_back_tol))
                    & (base_a_256 > 0.5)
                    & (target_base_256 > 0.5)
                )
                w_out_vis = torch.where(occ_by_base_limb, torch.full_like(ak, 0.35), torch.ones_like(ak))
                # 1) Per-view normalized outside-allowed DT pull (so edge-on protrusions in perpendicular
                #    views are never diluted by a broad silhouette in another view!)
                l_out_map = ak * vw_t * w_out_vis * (1.0 - ma_256) * (0.20 + 8.5 * dt_256)
                l_out = (l_out_map.sum(dim=(1, 2)) / (ak.sum(dim=(1, 2)) + 30.0)).mean()
                # 1b) Visible bare-base preservation: never let a front-facing part cover pixels where the
                #     concept unmistakably shows bare base (eyes/face under a helmet/hood, carved frame sides!)
                in_front_of_base = (z_k_256.detach() <= (base_z_256 + z_front_tol)) | (base_a_256 < 0.5)
                base_cov_map = ak * vw_t * (1.0 - ma_256) * target_base_256 * in_front_of_base.float() * (0.65 + 14.0 * dt_256)
                l_base_cov = (base_cov_map.sum(dim=(1, 2)) / (ak.sum(dim=(1, 2)) + 30.0)).mean()
                # 2) Per-view whole-character empty-background barrier (always active: even thin edge-on
                #    parts can never be pushed out into empty sky by SDF collision in any view!)
                bg_map = ak * (1.0 - target_fg_256) * (0.55 + 22.0 * target_fg_dt_256)
                bg_spill = (bg_map.sum(dim=(1, 2)) / (ak.sum(dim=(1, 2)) + 25.0)).mean() + 0.65 * bg_map.sum() / (float(V) * 600.0)
                # 3) Per-view balanced unoccluded Soft-Dice (weighted by view reliability & robust IRLS!)
                occ_only = (ma_256 - mv_256).clamp(0.0, 1.0)
                w_unocc = 1.0 - occ_only
                p_u = ak * w_unocc
                t_u = mv_256 * w_unocc
                vd_in = []
                vd_w = []
                for vi in range(V):
                    if float(t_u[vi].sum().item()) >= 8.0:
                        vd_in.append(1.0 - (2.0 * (p_u[vi] * t_u[vi]).sum() + 1.0) / (p_u[vi].sum() + t_u[vi].sum() + 1.0))
                        vd_w.append(vw_k[vi])
                l_in_dice = (sum(w * d for w, d in zip(vd_w, vd_in)) / (sum(vd_w) + 1e-6)) if vd_in else torch.tensor(0.0, device=device)
                # 4) Disconnected-Island 2D Target Recall Chamfer (only on reliable non-outlier views!)
                l_recall_terms = []
                nv_pk = pk_clips.shape[1]
                v_stride = max(1, nv_pk // 512)
                for vi in range(V):
                    if vw_k[vi] < 0.55:
                        continue
                    t_sum_vi = float(mv_256[vi].sum().item())
                    if t_sum_vi < 40.0:
                        continue
                    with torch.no_grad():
                        uncov = (mv_256[vi] > 0.5) & (ak[vi].detach() < 0.25)
                        u_cnt = int(uncov.sum().item())
                    frac_u = float(u_cnt) / max(t_sum_vi, 1.0)
                    if u_cnt >= 32 and frac_u >= 0.08:
                        with torch.no_grad():
                            uy, ux = torch.nonzero(uncov, as_tuple=True)
                            if u_cnt > 192:
                                pick = torch.linspace(0, u_cnt - 1, 192, device=device).long()
                                uy, ux = uy[pick], ux[pick]
                            t_ndc = torch.stack(
                                [(ux.float() + 0.5) / 128.0 - 1.0, (uy.float() + 0.5) / 128.0 - 1.0], dim=-1
                            )
                        v_ndc = pk_clips[vi, ::v_stride, :2]
                        d_min = torch.cdist(t_ndc, v_ndc).min(dim=1).values
                        l_recall_terms.append(vw_k[vi] * frac_u * (d_min.mean() + 2.5 * (d_min * d_min).mean()))
                l_recall = torch.stack(l_recall_terms).mean() if l_recall_terms else torch.tensor(0.0, device=device)
                # 5) Scale-Normalized Differentiable Z-Visibility Loss
                is_occl = (z_k_256.detach() > (z_win_256 + 1e-4)).float()
                vis_cov = (rk[..., 3] > 0).float() * (mv_256 > 0.5).float() * v_win_256 * vw_t
                z_behind_m = (
                    F.relu((z_k_256 - z_win_256) * z_half_s4_v + 0.002 * b_scale_s4)
                    / max(0.5 * b_scale_s4, 1e-4)
                ) * vis_cov * is_occl
                l_zvis = (3.5 * z_behind_m + 45.0 * (z_behind_m * z_behind_m)).sum() / (vis_cov.sum() + 20.0)
                loss_dt = loss_dt + 1.15 * l_out + 0.85 * l_base_cov + 3.6 * bg_spill + 1.15 * l_in_dice + 0.75 * l_recall + l_zvis
            loss_dt = loss_dt / max(K, 1)

        # Loss C: Photometric RGB + Sobel Edge Alignment on wearable pixels!
        wear_mask = (target_onehot[..., 1:].sum(dim=-1, keepdim=True) > 0.5).float()
        wm_sum = wear_mask.sum() + 1.0
        loss_rgb = ((pred_rgb - target_rgb).abs() * wear_mask).sum() / (wm_sum * 3.0)
        pred_edge = _sobel_mag(pred_rgb)
        loss_edge = ((pred_edge - target_edge).abs() * wear_mask).sum() / wm_sum
        loss_photo = 0.60 * loss_rgb + 0.35 * loss_edge

        # Term 3 (L_al): Augmented Lagrangian on Geometric Non-Penetration, Layer Order, Mirror Half-Space
        # + Typed Inner-Lining Seating (STRICTLY disabled for detached_floating & socket_cantilever parts!)
        loss_al_geom = torch.tensor(0.0, device=device)
        loss_seat = torch.tensor(0.0, device=device)
        c_pen_mean_log: torch.Tensor | None = None
        c_layer_mean_log: torch.Tensor | None = None
        c_mid_mean_log: torch.Tensor | None = None
        b_scale_f = float(base_gpu.extent)
        rho_step = al_duals.rho_at(step, n_steps)

        if step % 2 == 0:
            pw_cache: list[torch.Tensor] = []
            nw_cache: list[torch.Tensor] = []
            c_pen_rms_list: list[torch.Tensor] = []
            c_pen_mean_list: list[torch.Tensor] = []
            n_lay_slots = max(len(layer_idx_edges) + 1, 1)
            c_lay_rms_list = [torch.tensor(0.0, device=device) for _ in range(n_lay_slots)]
            c_lay_mean_list = [torch.tensor(0.0, device=device) for _ in range(n_lay_slots)]
            c_mid_rms_list = [torch.tensor(0.0, device=device) for _ in range(max(K, 1))]
            c_mid_mean_list = [torch.tensor(0.0, device=device) for _ in range(max(K, 1))]

            for ki, pname in enumerate(part_order):
                spec_k = part_kin_specs[ki]
                R_k, s_k, t_k = R_list[ki], s_list[ki], t_list[ki]
                pw = (part_spts_list[ki] * s_k[None, :]) @ R_k.T + t_k[None, :]
                nw = F.normalize((part_snrm_list[ki] / torch.clamp(s_k[None, :], min=1e-4)) @ R_k.T, dim=-1)
                pw_cache.append(pw)
                nw_cache.append(nw)

                # 1. Unit-Free Normal-aware Forward (Part -> Base) penetration residual
                sd_pb = warp_sdf(pw, base_gpu.bvh_local)
                with torch.no_grad():
                    _, _, nb_pb = base_gpu.bvh_local.query_sdf(pw)
                    ndot_pb = (nw * nb_pb).sum(dim=-1)
                    is_inner = (-ndot_pb).clamp(0.0, 1.0)
                    if part_is_hollow[ki]:
                        tol_pb = (0.0012 + 0.0055 * is_inner) * b_scale_f
                        w_face = 1.0 - 0.30 * is_inner
                    else:
                        tol_pb = (0.0012 + 0.012 * is_inner) * b_scale_f
                        w_face = 1.0 - 0.80 * is_inner
                pen_pb_n = F.relu(-sd_pb - tol_pb) / max(b_scale_f, 1e-4)
                c_pb_sq = (w_face * (pen_pb_n ** 2)).mean()
                c_pb_mn = (w_face * pen_pb_n).mean()

                # 2. Backward (Base -> Part — armhole/cavity threader) penetration residual
                if part_is_hollow[ki]:
                    inv_s = 1.0 / torch.clamp(s_k, min=1e-4)
                    R_eff_k = R_k * fx_diag_s4[None, :] if poses[pname].flip_raw_x else R_k
                    b_loc = ((base_spts - t_k[None, :]) @ R_eff_k) * inv_s[None, :]
                    sd_bp = warp_sdf(b_loc, parts_gpu[pname].bvh_local)
                    sd_bp_n = (sd_bp * s_k.mean()) / max(b_scale_f, 1e-4)
                    pen_bp_n = F.relu(-sd_bp_n - 0.0045)
                    c_bp_sq = (pen_bp_n ** 2).mean()
                    c_bp_mn = pen_bp_n.mean()
                    c_pen_rms_list.append(torch.sqrt(c_pb_sq + c_bp_sq + 1e-12))
                    c_pen_mean_list.append(c_pb_mn + c_bp_mn)
                else:
                    c_pen_rms_list.append(torch.sqrt(c_pb_sq + 1e-12))
                    c_pen_mean_list.append(c_pb_mn)

                # 1b. Typed Base-Layer Inner-Lining Seating:
                #     STRICTLY skipped for detached_floating & socket_cantilever (halos, whale tails, boosters,
                #     spare mounts, fins)! Applies gentle normalized contact only on surface_contact/enclosing_wrap.
                if spec_k.allow_lining_seating and is_base_layer[ki] and part_touches_base[ki]:
                    with torch.no_grad():
                        q05_all = float(torch.quantile(sd_pb.detach(), 0.05).item())
                        lining_m = (ndot_pb < -0.35) & (sd_pb.detach() > -0.005 * b_scale_f) & (sd_pb.detach() < 0.085 * b_scale_f)
                        use_seat = False
                        use_float_fallback = False
                        contact_m = lining_m
                        if int(lining_m.sum().item()) >= 20:
                            sd_l = sd_pb.detach()[lining_m]
                            q35_l = float(torch.quantile(sd_l, 0.35).item())
                            if q05_all > (0.0042 * b_scale_f) or q35_l > (0.0062 * b_scale_f):
                                q55 = float(torch.quantile(sd_l, 0.55).item())
                                contact_m = lining_m & (sd_pb.detach() <= q55)
                                use_seat = int(contact_m.sum().item()) >= 16
                        if (not use_seat) and q05_all > (0.0065 * b_scale_f):
                            q10_all = float(torch.quantile(sd_pb.detach(), 0.10).item())
                            contact_m = sd_pb.detach() <= q10_all
                            use_seat = int(contact_m.sum().item()) >= 12
                            use_float_fallback = use_seat
                    if use_seat:
                        if use_float_fallback:
                            gap_seat = F.relu(sd_pb[contact_m] - 0.0020 * b_scale_f) / b_scale_f
                            loss_seat = loss_seat + (18.0 * gap_seat + 420.0 * (gap_seat * gap_seat)).mean()
                        else:
                            gap_seat = F.relu(sd_pb[contact_m] - 0.0025 * b_scale_f) / b_scale_f
                            loss_seat = loss_seat + (14.0 * gap_seat + 360.0 * (gap_seat * gap_seat)).mean()

            # 3. View-Conditioned Bidirectional Layer Clearance residuals
            if layer_idx_edges:
                near_rad = 0.060 * b_scale_f
                gap_rad = 0.006 * b_scale_f
                for ei, (o_ki, i_ki) in enumerate(layer_idx_edges):
                    R_i, s_i, t_i = R_list[i_ki], s_list[i_ki], t_list[i_ki]
                    pw_o = pw_cache[o_ki][:1024]
                    nw_o = nw_cache[o_ki][:1024]
                    pw_i = pw_cache[i_ki][:1024]
                    rev_vis = interlock_rev_views.get((o_ki, i_ki), set())

                    with torch.no_grad():
                        _, _, nb_o_all = base_gpu.bvh_local.query_sdf(pw_o)
                        in_rev_all = torch.zeros(pw_o.shape[0], device=device, dtype=torch.bool)
                        if rev_vis:
                            align_all = nb_o_all @ cam_rays_t.T
                            for rvi in rev_vis:
                                px_u = torch.clamp((pw_o @ cam_r_t[rvi] + cam_bu_t[rvi]).long(), 0, RES - 1)
                                px_v = torch.clamp((pw_o @ cam_u_t[rvi] + cam_bv_t[rvi]).long(), 0, RES - 1)
                                inner_wins = target_onehot[rvi, px_v, px_u, i_ki + 1] > 0.5
                                in_rev_all |= (align_all[:, rvi] > 0.25) & inner_wins

                    inv_si = 1.0 / torch.clamp(s_i, min=1e-4)
                    R_eff_i = R_i * fx_diag_s4[None, :] if poses[part_order[i_ki]].flip_raw_x else R_i
                    o_in_i = ((pw_o - t_i[None, :]) @ R_eff_i) * inv_si[None, :]
                    sd_oi_n = (warp_sdf(o_in_i, parts_gpu[part_order[i_ki]].bvh_local) * s_i.mean()) / max(b_scale_f, 1e-4)
                    w_non_rev = (~in_rev_all).float()
                    pen_oi = w_non_rev * F.relu(-sd_oi_n - 0.0065)
                    e_sq = 0.55 * (pen_oi ** 2).mean()
                    e_mn = 0.55 * pen_oi.mean()

                    # Concentric radial layer ordering applies ONLY to concentric inner layers
                    # (`enclosing_wrap` / `surface_contact`), NEVER to protruding `socket_cantilever`
                    # or `detached_floating` appendages (tails, wings, boosters, halos) that naturally
                    # extend outward past an enclosing outer shell.
                    enforce_concentric = part_kin_specs[i_ki].attachment_mode in ("enclosing_wrap", "surface_contact")
                    with torch.no_grad():
                        dmat = torch.cdist(pw_o, pw_i)
                        min_d, nn_i = dmat.min(dim=1)
                        disp_oi = pw_i[nn_i] - pw_o
                        rad_comp = (disp_oi * nb_o_all).sum(dim=-1, keepdim=True) * nb_o_all
                        tang_d = torch.linalg.norm(disp_oi - rad_comp, dim=-1)
                        near_oi = (min_d < near_rad) & (tang_d < 0.025 * b_scale_f)
                    if enforce_concentric and bool(near_oi.any().item()):
                        pw_o_n = pw_o[near_oi]
                        pw_i_n = pw_i[nn_i[near_oi]]
                        with torch.no_grad():
                            is_outer_o = (nw_o[near_oi] * nb_o_all[near_oi]).sum(dim=-1) > -0.15
                            in_rev = in_rev_all[near_oi]
                            enforce_o = is_outer_o & (~in_rev)
                            enforce_rev = is_outer_o & in_rev
                        if bool(enforce_o.any().item()):
                            sd_bo = warp_sdf(pw_o_n[enforce_o], base_gpu.bvh_local)
                            sd_bi = warp_sdf(pw_i_n[enforce_o], base_gpu.bvh_local).clamp(min=0.0)
                            rad_viol = F.relu((sd_bi + gap_rad) - sd_bo) / max(b_scale_f, 1e-4)
                            e_sq = e_sq + 0.70 * (rad_viol ** 2).mean()
                            e_mn = e_mn + 0.70 * rad_viol.mean()
                        if bool(enforce_rev.any().item()):
                            sd_bo_r = warp_sdf(pw_o_n[enforce_rev], base_gpu.bvh_local).clamp(min=0.0)
                            sd_bi_r = warp_sdf(pw_i_n[enforce_rev], base_gpu.bvh_local)
                            rev_viol = F.relu((sd_bo_r + gap_rad) - sd_bi_r) / max(b_scale_f, 1e-4)
                            e_sq = e_sq + 0.70 * (rev_viol ** 2).mean()
                            e_mn = e_mn + 0.70 * rev_viol.mean()
                    c_lay_rms_list[ei] = torch.sqrt(e_sq + 1e-12)
                    c_lay_mean_list[ei] = e_mn

            # 4. Sibling Part-to-Part Non-Penetration residual (stored in final layer AL slot)
            sib_sq = torch.tensor(0.0, device=device)
            sib_mn = torch.tensor(0.0, device=device)
            n_sib_active = 0
            for i_s in range(K):
                mn_i = pw_cache[i_s].detach().min(0).values
                mx_i = pw_cache[i_s].detach().max(0).values
                for j_s in range(i_s + 1, K):
                    if (i_s, j_s) in layer_pair_idx_set:
                        continue
                    mn_j = pw_cache[j_s].detach().min(0).values
                    mx_j = pw_cache[j_s].detach().max(0).values
                    if not bool(((mx_i + 0.015 * b_scale_f >= mn_j) & (mx_j + 0.015 * b_scale_f >= mn_i)).all().item()):
                        continue
                    n_sib_active += 1
                    R_j, s_j, t_j = R_list[j_s], s_list[j_s], t_list[j_s]
                    R_i, s_i, t_i = R_list[i_s], s_list[i_s], t_list[i_s]
                    R_eff_j = R_j * fx_diag_s4[None, :] if poses[part_order[j_s]].flip_raw_x else R_j
                    R_eff_i = R_i * fx_diag_s4[None, :] if poses[part_order[i_s]].flip_raw_x else R_i
                    pi_in_j = ((pw_cache[i_s][:768] - t_j[None, :]) @ R_eff_j) / torch.clamp(s_j[None, :], min=1e-4)
                    pj_in_i = ((pw_cache[j_s][:768] - t_i[None, :]) @ R_eff_i) / torch.clamp(s_i[None, :], min=1e-4)
                    sd_ij_n = (warp_sdf(pi_in_j, parts_gpu[part_order[j_s]].bvh_local) * s_j.mean()) / max(b_scale_f, 1e-4)
                    sd_ji_n = (warp_sdf(pj_in_i, parts_gpu[part_order[i_s]].bvh_local) * s_i.mean()) / max(b_scale_f, 1e-4)
                    p_ij = F.relu(-sd_ij_n - 0.004)
                    p_ji = F.relu(-sd_ji_n - 0.004)
                    sib_sq = sib_sq + 0.75 * ((p_ij ** 2).mean() + (p_ji ** 2).mean())
                    sib_mn = sib_mn + 0.75 * (p_ij.mean() + p_ji.mean())
            if n_sib_active > 0:
                c_lay_rms_list[-1] = torch.sqrt(sib_sq / float(n_sib_active) + 1e-12)
                c_lay_mean_list[-1] = sib_mn / float(n_sib_active)

            # 5. Universal Mirror-Pair Sagittal Non-Crossing & Mirror-Twin SDF Self-Collision residuals
            for ki_m, pname_m in enumerate(part_order):
                if not poses[pname_m].mirror_pair:
                    continue
                mid_clear = mir_side_sign_list[ki_m] * ((pw_cache[ki_m] @ side_t) - mid_side)
                mid_viol = F.relu(0.0025 * b_scale_f - mid_clear) / max(b_scale_f, 1e-4)
                m_sq = (mid_viol ** 2).mean()
                m_mn = mid_viol.mean()
                if float(mid_clear.detach().min().item()) < 0.015 * b_scale_f:
                    R_m, s_m, t_m = R_list[ki_m], s_list[ki_m], t_list[ki_m]
                    pw_twin = pw_cache[ki_m][:768] @ M_mir.T + b_mir[None, :]
                    R_eff_m = R_m * fx_diag_s4[None, :] if poses[pname_m].flip_raw_x else R_m
                    ptwin_in_k = ((pw_twin - t_m[None, :]) @ R_eff_m) / torch.clamp(s_m[None, :], min=1e-4)
                    sd_mm_n = (warp_sdf(ptwin_in_k, parts_gpu[pname_m].bvh_local) * s_m.mean()) / max(b_scale_f, 1e-4)
                    p_mm = F.relu(-sd_mm_n - 0.003)
                    m_sq = m_sq + 0.85 * (p_mm ** 2).mean()
                    m_mn = m_mn + 0.85 * p_mm.mean()
                c_mid_rms_list[ki_m] = torch.sqrt(m_sq + 1e-12)
                c_mid_mean_list[ki_m] = m_mn

            c_pen_rms = torch.stack(c_pen_rms_list) if c_pen_rms_list else torch.zeros(1, device=device)
            c_pen_mean_log = torch.stack(c_pen_mean_list) if c_pen_mean_list else torch.zeros(1, device=device)
            c_lay_rms = torch.stack(c_lay_rms_list)
            c_layer_mean_log = torch.stack(c_lay_mean_list)
            c_mid_rms = torch.stack(c_mid_rms_list)
            c_mid_mean_log = torch.stack(c_mid_mean_list)

            lay_active = torch.zeros(n_lay_slots, device=device, dtype=torch.float32)
            for ei in range(len(layer_idx_edges)):
                lay_active[ei] = 1.0
            if n_sib_active > 0:
                lay_active[-1] = 1.0
            mid_active = torch.tensor(
                [1.0 if poses[pn].mirror_pair else 0.0 for pn in part_order] or [0.0],
                device=device,
                dtype=torch.float32,
            )

            loss_al_geom = (
                al_duals.penalty(c_pen_rms, c_pen_mean_log, al_duals.lam_pen, rho_step)
                + al_duals.penalty(c_lay_rms, c_layer_mean_log, al_duals.lam_layer, rho_step * 0.85, active_mask=lay_active)
                + al_duals.penalty(c_mid_rms, c_mid_mean_log, al_duals.lam_mid, rho_step * 1.40, active_mask=mid_active)
            )
            loss_seat = loss_seat / max(K, 1)

            # Track per-part best observed iterate (exact joint IoU - normalized base penetration)
            with torch.no_grad():
                for ki in range(K):
                    last_pen_rms[ki] = float(c_pen_rms_list[ki].detach().item())
                if step == 0 or (step % 10 == 0) or step == last_even_step:
                    for ki in range(K):
                        p_cls_k = pred_cls[..., ki + 1] > 0.5
                        t_cls_k = target_onehot[..., ki + 1] > 0.5
                        iou_k = float((p_cls_k & t_cls_k).sum().item()) / (
                            float((p_cls_k | t_cls_k).sum().item()) + 1e-6
                        )
                        pen_k = last_pen_rms[ki]
                        val_k = iou_k - 1.5 * pen_k
                        prev_b = best_iter[ki]
                        if prev_b is None or val_k > prev_b["val"]:
                            best_iter[ki] = {
                                "step": step,
                                "R": R_list[ki].detach().clone(),
                                "s": s_list[ki].detach().clone(),
                                "t": t_list[ki].detach().clone(),
                                "iou": iou_k,
                                "pen": pen_k,
                                "val": val_k,
                            }

        # Term 4 (L_kin): Typed Kinematic Prior (rotation trust region, symmetry, tube axis, draped anisotropy)
        loss_kin = torch.tensor(0.0, device=device)
        for ki in range(K):
            spec_k = part_kin_specs[ki]
            if not spec_k.is_isotropic_sim3 and spec_k.aniso_prior_w > 0.0:
                ls_k = logs_params[ki]
                loss_kin = loss_kin + spec_k.aniso_prior_w * (part_axis_aniso_w[ki] * ((ls_k - ls_k.mean()) ** 2)).mean()
            if part_is_sym[ki]:
                sag_err = (trans_params[ki] @ side_t) - mid_side
                loss_kin = loss_kin + 12.0 * (sag_err ** 2)
                sym_ax_world = R_list[ki] @ part_sym_axis_list[ki]
                loss_kin = loss_kin + 0.85 * (1.0 - (sym_ax_world @ side_t) ** 2)
            if part_tube_local_list[ki] is not None and part_limb_target[ki] is not None:
                u_tw = R_list[ki] @ part_tube_local_list[ki]
                loss_kin = loss_kin + 0.35 * (1.0 - (u_tw @ part_limb_target[ki]) ** 2)
            R_k = R_list[ki]
            rot_dev = ((R_k - r6_init_list[ki]) ** 2).mean()
            loss_kin = loss_kin + spec_k.w_rot_prior * rot_dev

        # Clean 4-Term Normalized Stage 4 Objective: L_sil + L_photo + L_al + L_kin
        loss_sil = loss_joint_seg + 0.90 * loss_dt
        loss_al = loss_al_geom + loss_seat
        loss = loss_sil + loss_photo + loss_al + loss_kin
        if trajectory is not None:
            with torch.no_grad():
                step_ious: dict[str, float] = {}
                step_poses: dict[str, dict] = {}
                for ki_t, pn_t in enumerate(part_order):
                    pc_t = pred_cls[..., ki_t + 1] > 0.5
                    tc_t = target_onehot[..., ki_t + 1] > 0.5
                    step_ious[pn_t] = float((pc_t & tc_t).sum().item()) / (
                        float((pc_t | tc_t).sum().item()) + 1e-6
                    )
                    step_poses[pn_t] = {
                        "rot": R_list[ki_t].detach().cpu().numpy().astype(np.float32),
                        "scale": s_list[ki_t].detach().cpu().numpy().astype(np.float32),
                        "trans": t_list[ki_t].detach().cpu().numpy().astype(np.float32),
                    }
                trajectory["stage4_steps"].append({
                    "step": int(step),
                    "loss_total": float(loss.detach().item()),
                    "loss_sil": float(loss_sil.detach().item()),
                    "loss_photo": float(loss_photo.detach().item()),
                    "loss_al": float(loss_al.detach().item()),
                    "mean_iou": float(np.mean(list(step_ious.values()))) if step_ious else 0.0,
                    "per_part_iou": step_ious,
                    "poses": step_poses,
                })
        loss.backward()
        opt.step()
        sched.step()
        if c_pen_mean_log is not None and c_layer_mean_log is not None and c_mid_mean_log is not None:
            al_duals.maybe_update(step, n_steps, c_pen_mean_log, c_layer_mean_log, c_mid_mean_log)

    # Extract final refined typed poses (with best-iterate collapse guard) + exact joint IoU & ray-crossings!
    with torch.no_grad():
        final_R: list[torch.Tensor] = []
        final_s: list[torch.Tensor] = []
        final_t: list[torch.Tensor] = []
        any_restored = False
        for ki, pname in enumerate(part_order):
            spec_k = part_kin_specs[ki]
            R_k = _rodrigues_delta(r6_params[ki], max_rad=spec_k.max_rot_rad) @ r6_init_list[ki]
            s_k = apply_typed_scale(logs_params[ki], spec_k)
            t_k = trans_params[ki]

            p_cls = pred_cls[..., ki + 1] > 0.5
            t_cls = target_onehot[..., ki + 1] > 0.5
            iou_f = float((p_cls & t_cls).sum().item()) / (float((p_cls | t_cls).sum().item()) + 1e-6)
            val_f = iou_f - 1.5 * last_pen_rms[ki]
            b_rec = best_iter[ki]
            if b_rec is not None and (
                (iou_f < 0.78 * b_rec["iou"] and (b_rec["iou"] - iou_f) > 0.06)
                or (val_f < b_rec["val"] - 0.08)
            ):
                R_k, s_k, t_k = b_rec["R"], b_rec["s"], b_rec["t"]
                any_restored = True
                print(
                    f"  [Stage 4 Guard] Restored best iterate (step {b_rec['step']}) for '{pname}': "
                    f"IoU {iou_f:.3f} -> {b_rec['iou']:.3f} (val {val_f:.3f} -> {b_rec['val']:.3f})",
                    flush=True,
                )
            final_R.append(R_k)
            final_s.append(s_k)
            final_t.append(t_k)

        if any_restored:
            chk_clips = [b_clips]
            chk_attrs = [b_attr_views]
            chk_faces = [b_fp]
            v_off_c = b_vp.shape[0]
            for ki, pname in enumerate(part_order):
                R_k, s_k, t_k = final_R[ki], final_s[ki], final_t[ki]
                v_w = (part_vp_list[ki] * s_k[None, :]) @ R_k.T + t_k[None, :]
                n_w = F.normalize((part_nrm_list[ki] / s_k[None, :]) @ R_k.T, dim=-1)
                clips_k = torch.stack([cam.world_to_clip(v_w) for cam in cams], dim=0)
                attrs_k = torch.stack(
                    [
                        torch.cat(
                            [
                                (part_vcol_list[ki] * (0.58 + 0.42 * (n_w @ ldirs_t[vi]).abs().unsqueeze(-1))).clamp(0.0, 1.0),
                                part_oh_list[ki],
                            ],
                            dim=-1,
                        )
                        for vi in range(V)
                    ],
                    dim=0,
                )
                chk_clips.append(clips_k)
                chk_attrs.append(attrs_k)
                chk_faces.append(part_fp_list[ki] + v_off_c)
                v_off_c += v_w.shape[0]
                if poses[pname].mirror_pair:
                    v_m = v_w @ M_mir.T + b_mir[None, :]
                    n_m = n_w @ M_mir.T
                    clips_m = torch.stack([cam.world_to_clip(v_m) for cam in cams], dim=0)
                    attrs_m = torch.stack(
                        [
                            torch.cat(
                                [
                                    (part_vcol_list[ki] * (0.58 + 0.42 * (n_m @ ldirs_t[vi]).abs().unsqueeze(-1))).clamp(0.0, 1.0),
                                    part_oh_list[ki],
                                ],
                                dim=-1,
                            )
                            for vi in range(V)
                        ],
                        dim=0,
                    )
                    f_m = part_fp_list[ki][:, [0, 2, 1]]
                    chk_clips.append(clips_m)
                    chk_attrs.append(attrs_m)
                    chk_faces.append(f_m + v_off_c)
                    v_off_c += v_m.shape[0]
            c_clips = torch.cat(chk_clips, dim=1).contiguous()
            c_attrs = torch.cat(chk_attrs, dim=1).contiguous()
            c_faces = torch.cat(chk_faces, dim=0).contiguous()
            c_rast, _ = dr.rasterize(ren.ctx, c_clips, c_faces, resolution=[RES, RES])
            c_alp = (c_rast[..., 3:4] > 0).float()
            c_out, _ = dr.interpolate(c_attrs, c_rast, c_faces)
            c_out = dr.antialias(c_out * c_alp, c_rast, c_clips, c_faces)
            pred_cls = c_out[..., 3:]

        for ki, pname in enumerate(part_order):
            spec_k = part_kin_specs[ki]
            R_k, s_k, t_k = final_R[ki], final_s[ki], final_t[ki]

            p_cls = pred_cls[..., ki + 1] > 0.5
            t_cls = target_onehot[..., ki + 1] > 0.5
            inter = float((p_cls & t_cls).sum().item())
            union = float((p_cls | t_cls).sum().item()) + 1e-6
            iou = inter / union

            R_eff_k = R_k * fx_diag_s4[None, :] if poses[pname].flip_raw_x else R_k
            cc = count_ray_edge_crossings(
                base_gpu.sample_edges_a, base_gpu.sample_edges_b, parts_gpu[pname].bvh_local, R_eff_k, s_k, t_k
            )
            poses[pname] = PartPose9DoF(
                name=pname,
                rot=R_k.cpu().numpy().astype(np.float32),
                scale=s_k.cpu().numpy().astype(np.float32),
                trans=t_k.cpu().numpy().astype(np.float32),
                mirror_pair=poses[pname].mirror_pair,
                flip_raw_x=poses[pname].flip_raw_x,
                stage3_score=poses[pname].stage3_score,
                stage4_iou=iou,
                ray_crossings=cc,
                kinematic_spec=spec_k,
            )
            print(
                f"  [Stage 4] {pname:18s}: joint_IoU={iou:.3f}  [{spec_k.kinematic_class[:5]}/{spec_k.attachment_mode[:6]}]  "
                f"scale={np.round(poses[pname].scale,3).tolist()}  t={np.round(poses[pname].trans,3).tolist()}  ray_cross={cc}",
                flush=True,
            )

    print(f"  [Stage 4] Joint 9-DoF ({n_steps} steps @ {RES}x{RES}) done in {time.perf_counter() - t1:.2f}s", flush=True)

    if save_proof is not None:
        _save_stage4_proof(base_gpu, parts_gpu, poses, cal_views, side_u, mid_side, ren, Path(save_proof))

    return poses


def build_posed_meshes(
    parts_gpu: dict[str, GpuMesh],
    poses: dict[str, PartPose9DoF],
    side_axis: np.ndarray,
    mid_side: float,
) -> list[tuple[str, object]]:
    """Apply Stage 4 9-DoF transforms (and sagittal mirror for pairs) to FULL-RESOLUTION input meshes."""
    from dataclasses import replace

    out = []
    for pname, pose in poses.items():
        gm = parts_gpu[pname]
        m = gm.mesh
        mid = gm.mid.astype(np.float64)
        if pose.flip_raw_x:
            v = m.vertices.copy()
            v[:, 0] = 2.0 * mid[0] - v[:, 0]
            f = m.faces[:, [0, 2, 1]].copy()
            attrs = dict(m.attributes)
            if "NORMAL" in attrs:
                n = attrs["NORMAL"].copy()
                n[:, 0] = -n[:, 0]
                attrs["NORMAL"] = unit(n)
            if "TANGENT" in attrs:
                t = attrs["TANGENT"].copy()
                t[:, 0] = -t[:, 0]
                t[:, 3] = -t[:, 3]
                attrs["TANGENT"] = t
            m = replace(m, vertices=v, faces=f, attributes=attrs)
        m_placed = transform_mesh_aniso(
            m, pose.rot.astype(np.float64), pose.scale.astype(np.float64), mid, pose.trans.astype(np.float64)
        )
        m_placed = replace(m_placed, name=pname)
        out.append((pname, m_placed))
        if pose.mirror_pair:
            m_mir = mirror_mesh_plane(m_placed, side_axis, mid_side)
            m_mir = replace(m_mir, name=f"{pname}_mirror")
            out.append((f"{pname}_mirror", m_mir))
    return out


_PART_COLORS = [
    (0.90, 0.30, 0.30),
    (0.18, 0.76, 0.56),
    (0.95, 0.76, 0.25),
    (0.95, 0.50, 0.20),
    (0.60, 0.38, 0.94),
    (0.30, 0.65, 0.96),
]


def _save_stage4_proof(
    base_gpu: GpuMesh,
    parts_gpu: dict[str, GpuMesh],
    poses: dict[str, PartPose9DoF],
    cal_views: dict[str, CalibratedConceptView],
    side_axis: np.ndarray,
    mid_side: float,
    ren: NvDiffRenderer,
    out_path: Path,
) -> None:
    """Save crisp 3-row proof: Concept Art vs Stage 4 Full-Res Textured vs Stage 4 By-Part."""
    vnames = [vn for vn in CARDINAL_VIEWS if vn in cal_views]
    cams = [cal_views[vn].cam for vn in vnames]
    RES = cams[0].img_size
    device = base_gpu.verts_full.device
    M_mir, b_mir = _mirror_matrix_plane(side_axis, mid_side, device=str(device))

    ldirs = []
    for cam in cams:
        r_t = torch.tensor(cam.ray, device=device, dtype=torch.float32)
        u_t = torch.tensor(cam.up, device=device, dtype=torch.float32)
        ldirs.append(F.normalize(-r_t * 0.85 + u_t * 0.50, dim=0))

    v_list = [base_gpu.verts_full]
    f_list = [base_gpu.faces_full]
    n_list = [base_gpu.norms_full]
    vc_tex_list = [base_gpu.vcol_full]
    vc_cls_list = [torch.full_like(base_gpu.vcol_full, 0.76)]

    for ki, (pname, pose) in enumerate(poses.items()):
        gm = parts_gpu[pname]
        vp = gm.verts_full.clone()
        fp = gm.faces_full
        nrm = gm.norms_full.clone()
        if pose.flip_raw_x:
            vp[:, 0] = -vp[:, 0]
            nrm[:, 0] = -nrm[:, 0]
            fp = fp[:, [0, 2, 1]].contiguous()
        R_k = torch.tensor(pose.rot, device=device, dtype=torch.float32)
        s_k = torch.tensor(pose.scale, device=device, dtype=torch.float32)
        t_k = torch.tensor(pose.trans, device=device, dtype=torch.float32)
        vw = (vp * s_k[None, :]) @ R_k.T + t_k[None, :]
        nw = F.normalize((nrm / s_k[None, :]) @ R_k.T, dim=-1)
        pcol = torch.tensor(_PART_COLORS[ki % len(_PART_COLORS)], device=device, dtype=torch.float32).view(1, 3).expand_as(gm.vcol_full)

        v_list.append(vw)
        f_list.append(fp)
        n_list.append(nw)
        vc_tex_list.append(gm.vcol_full)
        vc_cls_list.append(pcol)

        if pose.mirror_pair:
            vm = vw @ M_mir.T + b_mir[None, :]
            nm = nw @ M_mir.T
            v_list.append(vm)
            f_list.append(fp[:, [0, 2, 1]].contiguous())
            n_list.append(nm)
            vc_tex_list.append(gm.vcol_full)
            vc_cls_list.append(pcol)

    v_cat = torch.cat(v_list, dim=0)
    n_cat = torch.cat(n_list, dim=0)
    t_cat = torch.cat(vc_tex_list, dim=0)
    c_cat = torch.cat(vc_cls_list, dim=0)
    f_parts, off = [], 0
    for vi_m, fi_m in zip(v_list, f_list):
        f_parts.append(fi_m + off)
        off += vi_m.shape[0]
    f_cat = torch.cat(f_parts, dim=0).contiguous()

    tex_tiles, cls_tiles, con_tiles = [], [], []
    with torch.no_grad():
        for vi, cam in enumerate(cams):
            clip = cam.world_to_clip(v_cat).unsqueeze(0).contiguous()
            ndotl = (n_cat @ ldirs[vi]).abs().unsqueeze(-1)
            sh = 0.56 + 0.44 * ndotl
            attr = torch.cat([(t_cat * sh).clamp(0, 1), (c_cat * sh).clamp(0, 1)], dim=-1).unsqueeze(0).contiguous()
            rast, _ = dr.rasterize(ren.ctx, clip, f_cat, resolution=[RES, RES])
            alp = (rast[..., 3:4] > 0).float()
            out, _ = dr.interpolate(attr, rast, f_cat)
            bg = 0.50
            tex_im = dr.antialias(out[..., :3] * alp + bg * (1.0 - alp), rast, clip, f_cat)[0]
            cls_im = dr.antialias(out[..., 3:] * alp + bg * (1.0 - alp), rast, clip, f_cat)[0]
            tex_tiles.append((tex_im.cpu().numpy() * 255).clip(0, 255).astype(np.uint8))
            cls_tiles.append((cls_im.cpu().numpy() * 255).clip(0, 255).astype(np.uint8))
            con_tiles.append(cal_views[vnames[vi]].rgb)

    plate = np.concatenate(
        [np.concatenate(con_tiles, axis=1), np.concatenate(tex_tiles, axis=1), np.concatenate(cls_tiles, axis=1)],
        axis=0,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(plate).save(out_path)
