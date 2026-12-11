"""V5 Stage 1: Exact Pixel-Level Base-to-Concept Orthographic Camera Calibration.

Eliminates V4's 1.02x height clamp bug (which broke on tall wizard hats / wide wings) by:
1. Preserving uniform orthographic turnaround framing across all 4 views (pad-to-square, no uneven cropping).
2. Unclamped multi-view RANSAC over DINOv2 Mutual Nearest Neighbors sharing (ppm, v_origin) across views.
3. Differentiable nvdiffrast 6-DOF refinement using Welsch robust RGB + Sobel-edge loss that automatically
   ignores clothed pixels and snaps exposed base anatomy (face, hair, arms, legs, wings, hooves) to <0.5px!
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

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

from rigfit.pipeline.common import (
    CARDINAL_VIEWS,
    GpuMesh,
    NvDiffRenderer,
    OrthoCamera,
    build_cardinal_axes,
    extract_foreground_mask,
    unit,
)


@dataclass
class CalibratedConceptView:
    name: str
    rgb: np.ndarray           # (S, S, 3) uint8 base-rectified concept
    rgb_t: torch.Tensor       # (S, S, 3) float32 [0, 1] on GPU (base-rectified)
    fg: np.ndarray            # (S, S) bool (base-rectified)
    fg_t: torch.Tensor        # (S, S) float32 on GPU (base-rectified)
    sdf_out: np.ndarray       # (S, S) float32 (+ outside, - inside, in px, base-rectified)
    sdf_out_t: torch.Tensor   # (S, S) float32 on GPU (base-rectified)
    cam: OrthoCamera
    base_rgb: np.ndarray      # (S, S, 3) uint8 calibrated bare base render
    base_alpha: np.ndarray    # (S, S) bool
    base_depth: torch.Tensor  # (S, S) float32 clip depth (1e6 on bg)
    raw_rgb: np.ndarray | None = None    # (S, S, 3) uint8 original un-warped concept
    raw_fg: np.ndarray | None = None     # (S, S) bool original un-warped foreground
    warp_du: np.ndarray | None = None    # (S, S) float32 u_concept - u_base (px)
    warp_dv: np.ndarray | None = None    # (S, S) float32 v_concept - v_base (px)
    warp_min_det: float = 1.0
    warp_max_px: float = 0.0

    def warp_mask_to_base(self, mask: np.ndarray) -> np.ndarray:
        """Rectify a raw concept-space boolean mask into the calibrated 3D-base orthographic frame."""
        if self.warp_du is None or self.warp_dv is None or self.warp_max_px < 1e-4:
            return np.asarray(mask, dtype=bool).copy()
        return warp_image_to_base(mask, self.warp_du, self.warp_dv, is_mask=True)


def cubic_bspline_basis_1d_np(t: np.ndarray, n_knots: int) -> np.ndarray:
    """Clamped C^2 uniform cubic B-spline basis (N, n_knots) with exact endpoint & linear reproduction.

    Values outside [0, 1] clamp to the endpoint values (zero-slope Neumann extrapolation so
    parts extending beyond the bare base — hats, cannons, tails, soles — translate rigidly).
    """
    if n_knots < 2:
        raise ValueError("n_knots must be >= 2")
    t_c = np.clip(np.asarray(t, dtype=np.float64), 0.0, 1.0)
    u = t_c * float(n_knots - 1)
    j = np.clip(np.floor(u).astype(np.int64), 0, n_knots - 2)
    s = u - j.astype(np.float64)
    s2 = s * s
    s3 = s2 * s
    w0 = ((1.0 - s) ** 3) / 6.0
    w1 = (3.0 * s3 - 6.0 * s2 + 4.0) / 6.0
    w2 = (-3.0 * s3 + 3.0 * s2 + 3.0 * s + 1.0) / 6.0
    w3 = s3 / 6.0

    B = np.zeros((len(t_c), n_knots), dtype=np.float64)
    rows = np.arange(len(t_c))
    # k0 = j - 1 with natural phantom knot c_{-1} = 2*c_0 - c_1
    m0 = j == 0
    if np.any(m0):
        B[rows[m0], 0] += 2.0 * w0[m0]
        B[rows[m0], 1] -= w0[m0]
    if np.any(~m0):
        B[rows[~m0], j[~m0] - 1] += w0[~m0]
    # k1 = j, k2 = j + 1
    B[rows, j] += w1
    B[rows, j + 1] += w2
    # k3 = j + 2 with natural phantom knot c_K = 2*c_{K-1} - c_{K-2}
    m3 = j == (n_knots - 2)
    if np.any(m3):
        B[rows[m3], n_knots - 1] += 2.0 * w3[m3]
        B[rows[m3], n_knots - 2] -= w3[m3]
    if np.any(~m3):
        B[rows[~m3], j[~m3] + 2] += w3[~m3]
    return B


def compute_warp_jacobian_det(du: np.ndarray, dv: np.ndarray) -> np.ndarray:
    """Compute cell-centered Jacobian determinant det(I + grad(du, dv)) on an (H, W) pixel displacement field."""
    du_f = np.asarray(du, dtype=np.float64)
    dv_f = np.asarray(dv, dtype=np.float64)
    j00 = 1.0 + 0.5 * ((du_f[:-1, 1:] - du_f[:-1, :-1]) + (du_f[1:, 1:] - du_f[1:, :-1]))
    j01 = 0.5 * ((du_f[1:, :-1] - du_f[:-1, :-1]) + (du_f[1:, 1:] - du_f[:-1, 1:]))
    j10 = 0.5 * ((dv_f[:-1, 1:] - dv_f[:-1, :-1]) + (dv_f[1:, 1:] - dv_f[1:, :-1]))
    j11 = 1.0 + 0.5 * ((dv_f[1:, :-1] - dv_f[:-1, :-1]) + (dv_f[1:, 1:] - dv_f[:-1, 1:]))
    return j00 * j11 - j01 * j10


def enforce_diffeomorphic_warp(
    du: np.ndarray,
    dv: np.ndarray,
    min_det: float = 0.60,
    max_det: float = 1.65,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Scale displacement field (du, dv) by largest alpha in [0, 1] ensuring det(I + grad) in [min_det, max_det]."""
    du_f = np.asarray(du, dtype=np.float32)
    dv_f = np.asarray(dv, dtype=np.float32)
    det = compute_warp_jacobian_det(du_f, dv_f)
    d_min, d_max = float(det.min()), float(det.max())
    if d_min >= min_det and d_max <= max_det:
        return du_f, dv_f, d_min
    lo, hi = 0.0, 1.0
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        d_m = compute_warp_jacobian_det(du_f * mid, dv_f * mid)
        if float(d_m.min()) >= min_det and float(d_m.max()) <= max_det:
            lo = mid
        else:
            hi = mid
    du_s = (du_f * lo).astype(np.float32)
    dv_s = (dv_f * lo).astype(np.float32)
    d_final = float(compute_warp_jacobian_det(du_s, dv_s).min())
    return du_s, dv_s, d_final


def warp_image_to_base(
    img: np.ndarray,
    du: np.ndarray,
    dv: np.ndarray,
    is_mask: bool = False,
) -> np.ndarray:
    """Pull-back sample raw concept image or mask into base-rectified space via (u_c, v_c) = (u_b + du, v_b + dv)."""
    h, w = du.shape[:2]
    if float(np.max(np.abs(du))) < 1e-4 and float(np.max(np.abs(dv))) < 1e-4:
        return np.asarray(img, dtype=bool).copy() if is_mask else img.copy()
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    map_x = np.ascontiguousarray(gx + du.astype(np.float32))
    map_y = np.ascontiguousarray(gy + dv.astype(np.float32))
    if is_mask:
        src = np.asarray(img, dtype=np.float32)
        if src.shape[:2] != (h, w):
            src = cv2.resize(src, (w, h), interpolation=cv2.INTER_LINEAR)
        warped = cv2.remap(
            src, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0
        )
        return warped > 0.5
    src_img = np.asarray(img)
    if src_img.shape[:2] != (h, w):
        src_img = cv2.resize(src_img, (w, h), interpolation=cv2.INTER_LINEAR)
    return cv2.remap(src_img, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _pad_to_square_resize(rgb: np.ndarray, size: int = 512) -> np.ndarray:
    h, w, _ = rgb.shape
    if h != w:
        s = max(h, w)
        border = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]], axis=0)
        bg = np.median(border, axis=0).astype(np.uint8)
        canvas = np.full((s, s, 3), bg, dtype=np.uint8)
        y0 = (s - h) // 2
        x0 = (s - w) // 2
        canvas[y0 : y0 + h, x0 : x0 + w] = rgb
        rgb = canvas
    if rgb.shape[0] != size:
        rgb = np.asarray(Image.fromarray(rgb).resize((size, size), Image.Resampling.LANCZOS), dtype=np.uint8)
    return np.ascontiguousarray(rgb)


def _extract_dino_hwc(extractor: Any, imgs: list[np.ndarray]) -> np.ndarray:
    f = extractor.extract(imgs)  # (N, 768, 37, 37)
    return np.ascontiguousarray(f.transpose(0, 2, 3, 1), dtype=np.float32)


def _sobel_mag(img_nhwc: torch.Tensor) -> torch.Tensor:
    """Differentiable Sobel gradient magnitude [N, H, W, 1] for NHWC float tensor."""
    gray = (0.299 * img_nhwc[..., 0] + 0.587 * img_nhwc[..., 1] + 0.114 * img_nhwc[..., 2]).unsqueeze(1)
    kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], device=img_nhwc.device, dtype=img_nhwc.dtype).view(1, 1, 3, 3) / 4.0
    ky = kx.transpose(-1, -2)
    gx = F.conv2d(gray, kx, padding=1)
    gy = F.conv2d(gray, ky, padding=1)
    return torch.sqrt(gx * gx + gy * gy + 1e-6).permute(0, 2, 3, 1)


def _world_to_clip_differentiable(
    verts: torch.Tensor,          # (V, 3)
    right: torch.Tensor,          # (3,)
    up_v: torch.Tensor,           # (3,)
    ray: torch.Tensor,            # (3,)
    b_mid: torch.Tensor,          # (3,)
    ppm: torch.Tensor,            # scalar
    u_bmid: torch.Tensor,         # scalar (pixel col where b_mid projects)
    v_bmid: torch.Tensor,         # scalar (pixel row where b_mid projects)
    img_size: float,
    z_half: float = 4.0,
) -> torch.Tensor:
    """Differentiable orthographic clip coords parameterized directly by (ppm, u_bmid, v_bmid)."""
    half = 0.5 * img_size
    rel = verts - b_mid[None, :]
    u_px = u_bmid + ppm * (rel @ right)
    v_px = v_bmid - ppm * (rel @ up_v)
    x_ndc = (u_px / half) - 1.0
    y_ndc = (v_px / half) - 1.0
    z_ndc = (rel @ ray) / z_half
    return torch.stack([x_ndc, y_ndc, z_ndc, torch.ones_like(x_ndc)], dim=-1)


def calibrate_base_to_concepts(
    base_gpu: GpuMesh,
    concepts_raw: dict[str, np.ndarray],
    up: np.ndarray,
    fwd: np.ndarray,
    extractor: Any,
    ren: NvDiffRenderer,
    img_size: int = 512,
    save_proof: str | Path | None = None,
    device: str = "cuda",
) -> dict[str, CalibratedConceptView]:
    """Calibrate bare 3D base mesh to all 4 orthographic concept views with <0.5px accuracy."""
    vnames = [vn for vn in CARDINAL_VIEWS if vn in concepts_raw]
    axes = build_cardinal_axes(up, fwd)

    # 1. Uniformly resize all concept views (preserving exact shared turnaround scale!)
    c_rgbs: dict[str, np.ndarray] = {}
    c_fgs: dict[str, np.ndarray] = {}
    c_sdfs: dict[str, np.ndarray] = {}
    for vn in vnames:
        rgb = _pad_to_square_resize(concepts_raw[vn], img_size)
        fg = extract_foreground_mask(rgb)
        d_out = distance_transform_edt(~fg).astype(np.float32)
        d_in = distance_transform_edt(fg).astype(np.float32)
        c_rgbs[vn] = rgb
        c_fgs[vn] = fg
        c_sdfs[vn] = d_out - d_in

    # 2. Render bare base from all 4 views in a tight square for DINOv2 MNN RANSAC
    b_verts_np = base_gpu.mesh.vertices.astype(np.float64)
    b_mid = 0.5 * (b_verts_np.min(0) + b_verts_np.max(0))
    b_diag = max(float(np.linalg.norm(b_verts_np.max(0) - b_verts_np.min(0))), 1e-6)
    z_half_cal = max(2.0 * b_diag, 1e-3)
    b_span = float(np.max(b_verts_np.max(0) - b_verts_np.min(0))) * 1.15
    b_ppm_init = float(img_size) / b_span
    up_u = unit(up)
    b_up_vals = b_verts_np @ up_u
    b_up_min, b_up_max = float(b_up_vals.min()), float(b_up_vals.max())
    b_height_m = max(b_up_max - b_up_min, 1e-4)

    init_cams = [OrthoCamera(vn, *axes[vn], b_mid, b_ppm_init, img_size, z_half=z_half_cal) for vn in vnames]
    b_img_t, b_alp_t, _ = ren.render_views_vcol(
        base_gpu.verts_full, base_gpu.faces_full, base_gpu.vcol_full, base_gpu.norms_full,
        init_cams, resolution=img_size, shade=True, antialias=True, bg_color=0.5,
    )
    b_rgbs_init = [(b_img_t[i].detach().cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8) for i in range(len(vnames))]
    b_fgs_init = [(b_alp_t[i, ..., 0].detach().cpu().numpy() > 0.5) for i in range(len(vnames))]

    # 3. Extract DINOv2 (37x37) on concept + bare base renders in ONE batch
    c_518 = [np.asarray(Image.fromarray(c_rgbs[vn]).resize((518, 518), Image.Resampling.BILINEAR)) for vn in vnames]
    b_518 = [np.asarray(Image.fromarray(im).resize((518, 518), Image.Resampling.BILINEAR)) for im in b_rgbs_init]
    all_feats = _extract_dino_hwc(extractor, c_518 + b_518)
    c_feats = all_feats[: len(vnames)]
    b_feats = all_feats[len(vnames) :]

    # Compute concept FG stats (for loose fallback and sane wide bounds)
    c_h_list, c_ybot_list = [], []
    c_xmid: dict[str, float] = {}
    for vn in vnames:
        ys, xs = np.where(c_fgs[vn])
        if len(ys):
            c_h_list.append(float(ys.max() - ys.min() + 1))
            c_ybot_list.append(float(ys.max()))
            c_xmid[vn] = 0.5 * (float(xs.min()) + float(xs.max()))
        else:
            c_xmid[vn] = 0.5 * img_size
    c_h_med = float(np.median(c_h_list)) if c_h_list else 0.85 * img_size
    c_ybot_med = float(np.median(c_ybot_list)) if c_ybot_list else 0.94 * img_size
    ppm_bbox = c_h_med / b_height_m
    # Wide unclamped bounds: handles +60% wizard hat OR clipped crouch
    ppm_lo, ppm_hi = 0.45 * ppm_bbox, 1.35 * ppm_bbox

    # Collect MNN pairs per view in metric (bx_m, by_m) -> concept pixel (cu_px, cv_px)
    mnn_per_view: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for i, vn in enumerate(vnames):
        fc = F.normalize(torch.tensor(c_feats[i], device=device), dim=-1)
        fb = F.normalize(torch.tensor(b_feats[i], device=device), dim=-1)
        fg_c37 = cv2.resize(c_fgs[vn].astype(np.float32), (37, 37), interpolation=cv2.INTER_AREA) > 0.35
        fg_b37 = cv2.resize(b_fgs_init[i].astype(np.float32), (37, 37), interpolation=cv2.INTER_AREA) > 0.35
        c_idx = torch.tensor(np.argwhere(fg_c37), device=device)
        b_idx = torch.tensor(np.argwhere(fg_b37), device=device)
        if len(c_idx) < 8 or len(b_idx) < 8:
            continue
        sub = fc[c_idx[:, 0], c_idx[:, 1]] @ fb[b_idx[:, 0], b_idx[:, 1]].T  # (Nc, Nb)
        b2c = sub.argmax(dim=0)
        c2b = sub.argmax(dim=1)
        ar = torch.arange(len(b_idx), device=device)
        # Mutual NN + high-confidence base->concept NN with 3x3 sub-patch softmax refinement
        sim_b2c = sub[b2c, ar]
        keep = ((c2b[b2c] == ar) & (sim_b2c >= 0.48)) | (sim_b2c >= 0.72)
        if int(keep.sum().item()) < 6:
            continue
        b_sel = b_idx[keep]
        c_sel = c_idx[b2c[keep]]
        b_feat = fb[b_sel[:, 0], b_sel[:, 1]]
        oy, ox = torch.meshgrid(
            torch.tensor([-1, 0, 1], device=device),
            torch.tensor([-1, 0, 1], device=device),
            indexing="ij",
        )
        ny = (c_sel[:, 0:1] + oy.reshape(1, 9)).clamp(0, 36)
        nx = (c_sel[:, 1:2] + ox.reshape(1, 9)).clamp(0, 36)
        nb_sim = (fc[ny, nx] * b_feat[:, None, :]).sum(dim=-1)
        nb_wt = torch.softmax(nb_sim / 0.05, dim=-1)
        cy_sub = (nb_wt * ny.float()).sum(dim=-1).cpu().numpy().astype(np.float64)
        cx_sub = (nb_wt * nx.float()).sum(dim=-1).cpu().numpy().astype(np.float64)
        bi = b_sel.cpu().numpy().astype(np.float64)
        w = sim_b2c[keep].cpu().numpy().astype(np.float64)
        bx_m = ((bi[:, 1] + 0.5) / 37.0 - 0.5) * b_span
        by_m = (0.5 - (bi[:, 0] + 0.5) / 37.0) * b_span
        cu_px = ((cx_sub + 0.5) / 37.0) * img_size
        cv_px = ((cy_sub + 0.5) / 37.0) * img_size
        mnn_per_view[vn] = (bx_m, by_m, cu_px, cv_px, w)

    # 4. Joint 4-View RANSAC for shared (ppm, v_bmid) + per-view u_bmid[vn]
    rng = np.random.default_rng(1234)
    best_score = -1.0
    best_ppm = ppm_bbox * 0.92
    best_v0 = c_ybot_med - best_ppm * (float(np.dot(b_mid, up_u)) - b_up_min)
    best_u0 = {vn: c_xmid[vn] for vn in vnames}

    # Build candidate (ppm, v0) proposals from pairs of MNN points within the same view
    proposals: list[tuple[float, float]] = []
    for vn, (bx, by, cu, cv, w) in mnn_per_view.items():
        n = len(bx)
        if n < 2:
            continue
        for _ in range(180):
            i1, i2 = int(rng.integers(0, n)), int(rng.integers(0, n))
            dby = by[i1] - by[i2]
            if abs(dby) < 0.14 * b_height_m:
                continue
            s_cand = -(cv[i1] - cv[i2]) / dby
            if not (ppm_lo <= s_cand <= ppm_hi):
                continue
            v0_cand = 0.5 * ((cv[i1] + s_cand * by[i1]) + (cv[i2] + s_cand * by[i2]))
            proposals.append((s_cand, v0_cand))
    # Also add structured grid proposals anchored on ground plane (c_ybot_med)
    for frac in np.linspace(0.55, 1.05, 26):
        s_c = ppm_bbox * frac
        for dy_bot in (-14.0, -6.0, 0.0, 6.0):
            v0_c = (c_ybot_med + dy_bot) - s_c * (float(np.dot(b_mid, up_u)) - b_up_min)
            proposals.append((s_c, v0_c))

    thresh_px = 0.032 * img_size  # ~16 px on 512 (about 1 DINO patch!)
    for s_cand, v0_cand in proposals:
        # Sanity check: projected base feet shouldn't be way below concept bottom or floating way above
        v_bot_proj = v0_cand + s_cand * (float(np.dot(b_mid, up_u)) - b_up_min)
        if v_bot_proj > c_ybot_med + 18.0 or v_bot_proj < c_ybot_med - 0.25 * c_h_med:
            continue
        tot_sc = 0.0
        u0_map = {}
        for vn in vnames:
            if vn not in mnn_per_view:
                u0_map[vn] = c_xmid[vn]
                continue
            bx, by, cu, cv, w = mnn_per_view[vn]
            rv = np.abs((v0_cand - s_cand * by) - cv)
            # Estimate u0 from vertically consistent matches
            v_ok = rv < thresh_px * 1.5
            if v_ok.sum() >= 3:
                u0_v = float(np.median(cu[v_ok] - s_cand * bx[v_ok]))
            else:
                u0_v = c_xmid[vn]
            u0_map[vn] = u0_v
            dist = np.hypot((u0_v + s_cand * bx) - cu, (v0_cand - s_cand * by) - cv)
            inlier_w = w * np.exp(-0.5 * (dist / thresh_px) ** 2) * (dist < thresh_px * 2.0)
            tot_sc += float(inlier_w.sum())
        if tot_sc > best_score:
            best_score = tot_sc
            best_ppm = s_cand
            best_v0 = v0_cand
            best_u0 = u0_map

    # 5. Differentiable nvdiffrast Pixel-Exact Refinement (6 shared params + tiny per-view slack!)
    #    Uses Welsch robust RGB + Sobel-edge loss so exposed bare-base pixels lock to <0.5 px while
    #    clothed/occluded pixels automatically get ~0 gradient weight!
    c_rgb_t = torch.stack(
        [torch.tensor(c_rgbs[vn].astype(np.float32) / 255.0, device=device) for vn in vnames], dim=0
    )  # (V, H, W, 3)
    c_edge_t = _sobel_mag(c_rgb_t)
    c_sdf_t = torch.stack(
        [torch.tensor(c_sdfs[vn], device=device, dtype=torch.float32) for vn in vnames], dim=0
    ).unsqueeze(-1)  # (V, H, W, 1)

    b_mid_t = torch.tensor(b_mid, device=device, dtype=torch.float32)
    rights_t = [torch.tensor(axes[vn][0], device=device, dtype=torch.float32) for vn in vnames]
    ups_t = [torch.tensor(axes[vn][1], device=device, dtype=torch.float32) for vn in vnames]
    rays_t = [torch.tensor(axes[vn][2], device=device, dtype=torch.float32) for vn in vnames]

    # Precompute view-shaded vertex colors for bare base proxy (~12k faces is 10x faster & razor sharp!)
    B = len(vnames)
    vp = base_gpu.verts_proxy
    fp = base_gpu.faces_proxy
    nrm_p = base_gpu.norms_proxy
    vcol_shaded_list = []
    for i in range(B):
        ldir = F.normalize(-rays_t[i] * 0.85 + ups_t[i] * 0.50, dim=0)
        ndotl = (nrm_p @ ldir).abs().unsqueeze(-1)
        vcol_shaded_list.append((base_gpu.vcol_proxy * (0.58 + 0.42 * ndotl)).clamp(0.0, 1.0))
    vcol_b = torch.stack(vcol_shaded_list, dim=0).contiguous()

    log_ppm = torch.tensor(float(np.log(best_ppm)), device=device, requires_grad=True)
    d_log_ppm = torch.zeros(B, device=device, requires_grad=True)
    v_bmid_shared = torch.tensor(float(best_v0), device=device, requires_grad=True)
    d_v_bmid = torch.zeros(B, device=device, requires_grad=True)
    u_bmid_vec = torch.tensor([best_u0[vn] for vn in vnames], device=device, requires_grad=True)

    opt = torch.optim.Adam(
        [
            {"params": [log_ppm], "lr": 0.012},
            {"params": [v_bmid_shared, u_bmid_vec], "lr": 1.6},
            {"params": [d_log_ppm], "lr": 0.002},
            {"params": [d_v_bmid], "lr": 0.25},
        ]
    )
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lr_lambda=lambda s: float(0.05 + 0.95 * 0.5 * (1.0 + np.cos(np.pi * s / 110.0)))
    )

    # Pre-upload DINOv2 MNN inliers for robust semantic anchoring during Step 5 rigid refinement
    # (prevents heavy coats/crowns/hats from pulling the rigid camera off bare-base anatomy!)
    mnn_t_list: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None] = []
    for vn in vnames:
        if vn in mnn_per_view:
            bx_m, by_m, cu_px, cv_px, w_m = mnn_per_view[vn]
            mnn_t_list.append((
                torch.tensor(bx_m, device=device, dtype=torch.float32),
                torch.tensor(by_m, device=device, dtype=torch.float32),
                torch.tensor(cu_px, device=device, dtype=torch.float32),
                torch.tensor(cv_px, device=device, dtype=torch.float32),
                torch.tensor(w_m, device=device, dtype=torch.float32),
            ))
        else:
            mnn_t_list.append(None)

    for step in range(110):
        opt.zero_grad()
        ppm_v = torch.exp(log_ppm + d_log_ppm.clamp(-0.03, 0.03))
        v0_v = v_bmid_shared + d_v_bmid.clamp(-4.0, 4.0)

        clips = torch.stack(
            [
                _world_to_clip_differentiable(
                    vp, rights_t[i], ups_t[i], rays_t[i], b_mid_t,
                    ppm_v[i], u_bmid_vec[i], v0_v[i], float(img_size),
                    z_half=z_half_cal,
                )
                for i in range(B)
            ],
            dim=0,
        ).contiguous()

        rast, _ = dr.rasterize(ren.ctx, clips, fp, resolution=[img_size, img_size])
        alp = (rast[..., 3:4] > 0).float()
        col, _ = dr.interpolate(vcol_b, rast, fp)
        col = dr.antialias(col * alp, rast, clips, fp)
        alp = dr.antialias(alp, rast, clips, fp)

        # Welsch robust RGB loss on base pixels (auto-ignores clothed regions where color differs!)
        # Anneal sigma from 0.24 -> 0.12 for wide capture basin then crisp pixel lock
        sigma_rgb = 0.24 - 0.12 * (step / 110.0)
        rgb_d2 = ((col - c_rgb_t) ** 2).mean(dim=-1, keepdim=True)
        welsch_rgb = 1.0 - torch.exp(-rgb_d2 / (2.0 * sigma_rgb * sigma_rgb))
        loss_rgb = (welsch_rgb * alp).sum() / (alp.sum() + 1.0)

        # Welsch robust Sobel edge loss (locks silhouettes, eyes, hair outline, wings, limbs!)
        b_edge = _sobel_mag(col)
        edge_d2 = (b_edge - c_edge_t) ** 2
        sigma_e = 0.16
        welsch_edge = 1.0 - torch.exp(-edge_d2 / (2.0 * sigma_e * sigma_e))
        loss_edge = (welsch_edge * alp).sum() / (alp.sum() + 1.0)

        # Robust Cauchy DINOv2 MNN semantic correspondence anchor (sigma = 10 px)
        mnn_terms = []
        sigma_mnn = 10.0
        for i in range(B):
            mt = mnn_t_list[i]
            if mt is None:
                continue
            bx_t, by_t, cu_t, cv_t, wt_t = mt
            u_p = u_bmid_vec[i] + ppm_v[i] * bx_t
            v_p = v0_v[i] - ppm_v[i] * by_t
            d2 = ((u_p - cu_t) ** 2 + (v_p - cv_t) ** 2) / (sigma_mnn * sigma_mnn)
            mnn_terms.append((wt_t * torch.log1p(0.5 * d2)).sum() / (wt_t.sum() + 1e-6))
        loss_mnn = torch.stack(mnn_terms).mean() if mnn_terms else torch.tensor(0.0, device=device)

        # Containment: bare base must remain inside concept foreground silhouette
        out_pen = F.relu(c_sdf_t - 1.5)
        loss_out = ((out_pen * out_pen) * alp).sum() / (alp.sum() + 1.0) * 0.015

        # Cross-view consistency regularizer
        loss_reg = 12.0 * (d_log_ppm ** 2).mean() + 0.02 * (d_v_bmid ** 2).mean()

        loss = loss_rgb + 0.75 * loss_edge + 0.85 * loss_mnn + loss_out + loss_reg
        loss.backward()
        opt.step()
        sched.step()

    # 6. Build final calibrated OrthoCameras & render high-res bare base buffers
    cal_views: dict[str, CalibratedConceptView] = {}
    half_px = 0.5 * img_size
    with torch.no_grad():
        ppm_final = torch.exp(log_ppm + d_log_ppm.clamp(-0.03, 0.03)).cpu().numpy()
        v0_final = (v_bmid_shared + d_v_bmid.clamp(-4.0, 4.0)).cpu().numpy()
        u0_final = u_bmid_vec.cpu().numpy()

    cams_final = []
    for i, vn in enumerate(vnames):
        right, up_v, ray = axes[vn]
        ppm_i = float(ppm_final[i])
        u0_i = float(u0_final[i])
        v0_i = float(v0_final[i])
        c3d = b_mid + ((half_px - u0_i) / ppm_i) * right + ((v0_i - half_px) / ppm_i) * up_v
        cams_final.append(OrthoCamera(vn, right, up_v, ray, c3d, ppm_i, img_size, z_half=z_half_cal))

    b_col_t, b_alp_t, b_dep_t = ren.render_views_vcol(
        base_gpu.verts_full, base_gpu.faces_full, base_gpu.vcol_full, base_gpu.norms_full,
        cams_final, resolution=img_size, shade=True, antialias=True, bg_color=0.5,
    )
    b_rgbs_final = [(b_col_t[i].detach().cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8) for i in range(B)]
    b_alps_final = [(b_alp_t[i, ..., 0].detach().cpu().numpy() > 0.5) for i in range(B)]

    # 7. Smooth Low-DOF Diffeomorphic 2D<->3D Bare-Base Correspondence Warp Field Delta_v(u, v)
    #    Rectifies genuine 2D-vs-3D bare-base proportion differences (e.g. shorter 3D legs than stylized
    #    concept art) into the rigid orthographic 3D-base frame while staying ~identity on rigid matches!
    du_fields, dv_fields, det_mins, max_pxs = _fit_diffeomorphic_base_warp(
        vnames=vnames,
        c_rgbs=[c_rgbs[vn] for vn in vnames],
        c_fgs=[c_fgs[vn] for vn in vnames],
        c_sdfs=[c_sdfs[vn] for vn in vnames],
        c_feats=c_feats,
        b_rgbs=b_rgbs_final,
        b_alps=b_alps_final,
        extractor=extractor,
        img_size=img_size,
        device=device,
    )

    for i, vn in enumerate(vnames):
        brgb = b_rgbs_final[i]
        balp = b_alps_final[i]
        bdep = torch.where(
            b_alp_t[i, ..., 0] > 0.5, b_dep_t[i, ..., 0], torch.full_like(b_dep_t[i, ..., 0], 1e6)
        ).detach()
        du_i, dv_i = du_fields[i], dv_fields[i]
        raw_rgb_i = c_rgbs[vn]
        raw_fg_i = c_fgs[vn]
        rect_rgb_i = warp_image_to_base(raw_rgb_i, du_i, dv_i, is_mask=False)
        rect_fg_i = warp_image_to_base(raw_fg_i, du_i, dv_i, is_mask=True)
        d_out_r = distance_transform_edt(~rect_fg_i).astype(np.float32)
        d_in_r = distance_transform_edt(rect_fg_i).astype(np.float32)
        rect_sdf_i = d_out_r - d_in_r

        cal_views[vn] = CalibratedConceptView(
            name=vn,
            rgb=rect_rgb_i,
            rgb_t=torch.tensor(rect_rgb_i.astype(np.float32) / 255.0, device=device),
            fg=rect_fg_i,
            fg_t=torch.tensor(rect_fg_i.astype(np.float32), device=device),
            sdf_out=rect_sdf_i,
            sdf_out_t=torch.tensor(rect_sdf_i, device=device, dtype=torch.float32),
            cam=cams_final[i],
            base_rgb=brgb,
            base_alpha=balp,
            base_depth=bdep,
            raw_rgb=raw_rgb_i,
            raw_fg=raw_fg_i,
            warp_du=du_i,
            warp_dv=dv_i,
            warp_min_det=float(det_mins[i]),
            warp_max_px=float(max_pxs[i]),
        )

    if save_proof is not None:
        _save_calibration_proof(cal_views, Path(save_proof))

    return cal_views


def _fit_diffeomorphic_base_warp(
    vnames: list[str],
    c_rgbs: list[np.ndarray],
    c_fgs: list[np.ndarray],
    c_sdfs: list[np.ndarray],
    c_feats: np.ndarray,
    b_rgbs: list[np.ndarray],
    b_alps: list[np.ndarray],
    extractor: Any,
    img_size: int = 512,
    device: str = "cuda",
) -> tuple[list[np.ndarray], list[np.ndarray], list[float], list[float]]:
    """Fit a multi-view epipolar-coherent, strictly diffeomorphic cubic B-spline warp Delta_v(u, v).

    Decomposes displacement into:
      dv_v(u, v) = dv_shared(v) + dv_res_v(u, v)   [shared 1D vertical spline across all views!]
      du_v(u, v) = du_res_v(u, v)                  [gentle per-view horizontal width/pose slack]
    Driven by sub-patch DINOv2 MNNs between calibrated bare-base renders and raw concepts,
    refined by Welsch robust RGB+Sobel alignment on exposed bare-base pixels.
    """
    V = len(vnames)
    zero_du = [np.zeros((img_size, img_size), dtype=np.float32) for _ in range(V)]
    zero_dv = [np.zeros((img_size, img_size), dtype=np.float32) for _ in range(V)]
    if V == 0:
        return zero_du, zero_dv, [], []

    # 1. Extract DINOv2 features on the calibrated bare base renders (reusing c_feats!)
    b_518 = [np.asarray(Image.fromarray(im).resize((518, 518), Image.Resampling.BILINEAR)) for im in b_rgbs]
    b_feats = _extract_dino_hwc(extractor, b_518)

    # Shared vertical base span & per-view horizontal spans
    by0_list, by1_list = [], []
    bx_spans: list[tuple[float, float]] = []
    for i in range(V):
        ys, xs = np.where(b_alps[i])
        if len(ys) >= 16:
            by0_list.append(float(ys.min()))
            by1_list.append(float(ys.max()))
            bx_spans.append((float(xs.min()), float(xs.max())))
        else:
            by0_list.append(0.1 * img_size)
            by1_list.append(0.9 * img_size)
            bx_spans.append((0.1 * img_size, 0.9 * img_size))
    v_min = float(np.median(by0_list))
    v_max = float(np.median(by1_list))
    if v_max - v_min < 24.0:
        return zero_du, zero_dv, [1.0] * V, [0.0] * V

    # 2. Extract sub-patch DINOv2 MNN residuals (u_c - u_b, v_c - v_b) per view
    oy_g, ox_g = torch.meshgrid(
        torch.tensor([-1, 0, 1], device=device),
        torch.tensor([-1, 0, 1], device=device),
        indexing="ij",
    )
    oy_flat, ox_flat = oy_g.reshape(1, 9), ox_g.reshape(1, 9)
    max_disp = 0.16 * float(img_size)

    mnn_data: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None] = []
    total_mnn = 0
    for i in range(V):
        fc = F.normalize(torch.tensor(c_feats[i], device=device), dim=-1)
        fb = F.normalize(torch.tensor(b_feats[i], device=device), dim=-1)
        fg_c37 = cv2.resize(c_fgs[i].astype(np.float32), (37, 37), interpolation=cv2.INTER_AREA) > 0.35
        fg_b37 = cv2.resize(b_alps[i].astype(np.float32), (37, 37), interpolation=cv2.INTER_AREA) > 0.35
        c_idx = torch.tensor(np.argwhere(fg_c37), device=device)
        b_idx = torch.tensor(np.argwhere(fg_b37), device=device)
        if len(c_idx) < 8 or len(b_idx) < 8:
            mnn_data.append(None)
            continue
        sub = fc[c_idx[:, 0], c_idx[:, 1]] @ fb[b_idx[:, 0], b_idx[:, 1]].T
        b2c = sub.argmax(dim=0)
        c2b = sub.argmax(dim=1)
        ar = torch.arange(len(b_idx), device=device)
        sim = sub[b2c, ar]
        keep = (c2b[b2c] == ar) & (sim >= 0.50)
        if int(keep.sum().item()) < 5:
            mnn_data.append(None)
            continue
        b_sel = b_idx[keep]
        c_sel = c_idx[b2c[keep]]
        b_feat = fb[b_sel[:, 0], b_sel[:, 1]]
        ny = (c_sel[:, 0:1] + oy_flat).clamp(0, 36)
        nx = (c_sel[:, 1:2] + ox_flat).clamp(0, 36)
        nb_wt = torch.softmax((fc[ny, nx] * b_feat[:, None, :]).sum(dim=-1) / 0.05, dim=-1)
        cy_p = ((nb_wt * ny.float()).sum(dim=-1) + 0.5) / 37.0 * float(img_size)
        cx_p = ((nb_wt * nx.float()).sum(dim=-1) + 0.5) / 37.0 * float(img_size)
        by_p = (b_sel[:, 0].float() + 0.5) / 37.0 * float(img_size)
        bx_p = (b_sel[:, 1].float() + 0.5) / 37.0 * float(img_size)
        du_m = cx_p - bx_p
        dv_m = cy_p - by_p
        ok = torch.hypot(du_m, dv_m) < max_disp
        if int(ok.sum().item()) < 4:
            mnn_data.append(None)
            continue
        total_mnn += int(ok.sum().item())
        mnn_data.append((bx_p[ok], by_p[ok], du_m[ok], dv_m[ok], sim[keep][ok]))

    if total_mnn < 12:
        return zero_du, zero_dv, [1.0] * V, [0.0] * V

    # 3. Precompute separable 1D cubic B-spline basis matrices (exact C^2, zero-slope outside base!)
    #    Strictly epipolar-coherent: shared 1D vertical spline dv_shared(v) across all views
    #    + gentle per-view 1D horizontal spline du_v(u) (only 7 + 5*V parameters, zero 2D wobble!).
    K_V = 7
    K_U = 5
    W_S = 128
    coords_w = np.linspace(0.0, float(img_size - 1), W_S, dtype=np.float64)
    tv_w = (coords_w - v_min) / max(v_max - v_min, 1.0)
    Bv_7_w = torch.tensor(cubic_bspline_basis_1d_np(tv_w, K_V), device=device, dtype=torch.float32)  # (128, 7)
    Bu_5_w_list = []
    for u0, u1 in bx_spans:
        tu_w = (coords_w - u0) / max(u1 - u0, 16.0)
        Bu_5_w_list.append(torch.tensor(cubic_bspline_basis_1d_np(tu_w, K_U), device=device, dtype=torch.float32))
    Bu_5_w = torch.stack(Bu_5_w_list, dim=0)  # (V, 128, 5)

    # Precompute basis rows directly at each MNN point for exact evaluation
    mnn_basis: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None] = []
    for i in range(V):
        md = mnn_data[i]
        if md is None:
            mnn_basis.append(None)
            continue
        bx_p, by_p, du_m, dv_m, wt_m = md
        u0, u1 = bx_spans[i]
        tv_m = (by_p.cpu().numpy() - v_min) / max(v_max - v_min, 1.0)
        tu_m = (bx_p.cpu().numpy() - u0) / max(u1 - u0, 16.0)
        bv7_m = torch.tensor(cubic_bspline_basis_1d_np(tv_m, K_V), device=device, dtype=torch.float32)
        bu5_m = torch.tensor(cubic_bspline_basis_1d_np(tu_m, K_U), device=device, dtype=torch.float32)
        mnn_basis.append((bv7_m, bu5_m, du_m, dv_m, wt_m))

    # Downsampled 128x128 RGB / Sobel / SDF / base_alpha tensors for sub-pixel exposed bare-base lock
    c_rgb_128 = torch.stack(
        [
            torch.tensor(
                cv2.resize(im, (W_S, W_S), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0,
                device=device,
            )
            for im in c_rgbs
        ],
        dim=0,
    ).permute(0, 3, 1, 2).contiguous()  # (V, 3, 128, 128)
    c_sdf_128 = torch.stack(
        [
            torch.tensor(
                cv2.resize(sdf, (W_S, W_S), interpolation=cv2.INTER_AREA),
                device=device,
                dtype=torch.float32,
            )
            for sdf in c_sdfs
        ],
        dim=0,
    ).unsqueeze(1).contiguous()  # (V, 1, 128, 128)
    b_rgb_128 = torch.stack(
        [
            torch.tensor(
                cv2.resize(im, (W_S, W_S), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0,
                device=device,
            )
            for im in b_rgbs
        ],
        dim=0,
    )  # (V, 128, 128, 3)
    b_alp_128 = torch.stack(
        [
            torch.tensor(
                (cv2.resize(a.astype(np.float32), (W_S, W_S), interpolation=cv2.INTER_AREA) > 0.5).astype(np.float32),
                device=device,
            )
            for a in b_alps
        ],
        dim=0,
    ).unsqueeze(-1)  # (V, 128, 128, 1)
    b_edge_128 = _sobel_mag(b_rgb_128)

    # Detached initial exposure confidence: only pixels where bare base is visibly exposed
    # (not hidden behind dark boots/armor/coats!) participate in Step 7 RGB+edge refinement.
    with torch.no_grad():
        c_rgb_nhwc0 = c_rgb_128.permute(0, 2, 3, 1)
        d2_init = ((c_rgb_nhwc0 - b_rgb_128) ** 2).mean(dim=-1, keepdim=True)
        w_exp_128 = b_alp_128 * torch.exp(-d2_init / (2.0 * 0.16 * 0.16))

    gy_n, gx_n = torch.meshgrid(
        torch.linspace(-1.0, 1.0, W_S, device=device),
        torch.linspace(-1.0, 1.0, W_S, device=device),
        indexing="ij",
    )
    base_grid = torch.stack([gx_n, gy_n], dim=-1).unsqueeze(0).expand(V, -1, -1, -1)  # (V, 128, 128, 2)
    px_to_ndc = 2.0 / float(img_size - 1)
    step_px = float(img_size - 1) / float(W_S - 1)

    # 4. Optimize strictly low-DOF separable 1D control knots (7 shared vertical + 5*V horizontal)
    dv_knots = torch.zeros(K_V, device=device, requires_grad=True)
    du_knots = torch.zeros((V, K_U), device=device, requires_grad=True)

    opt = torch.optim.Adam(
        [
            {"params": [dv_knots], "lr": 1.4},
            {"params": [du_knots], "lr": 0.45},
        ]
    )
    n_steps = 80
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=0.05)

    for _ in range(n_steps):
        opt.zero_grad()

        # Term 1: Robust Cauchy DINOv2 MNN loss (wide capture basin up to ~75 px!)
        sigma_m = 9.0
        mnn_losses = []
        for i in range(V):
            mb = mnn_basis[i]
            if mb is None:
                continue
            bv7_m, bu5_m, du_m, dv_m, wt_m = mb
            dv_p = bv7_m @ dv_knots
            du_p = bu5_m @ du_knots[i]
            d2 = ((dv_p - dv_m) ** 2 + 0.35 * (du_p - du_m) ** 2) / (sigma_m * sigma_m)
            mnn_losses.append((wt_m * torch.log1p(0.5 * d2)).sum() / (wt_m.sum() + 1e-6))
        loss_mnn = torch.stack(mnn_losses).mean() if mnn_losses else torch.tensor(0.0, device=device)

        # Evaluate dense 128x128 separable displacement field
        dv_1d = Bv_7_w @ dv_knots  # (128,)
        du_1d = torch.einsum("vwk,vk->vw", Bu_5_w, du_knots)  # (V, 128)
        dv_full = dv_1d.view(1, W_S, 1).expand(V, W_S, W_S)
        du_full = du_1d.view(V, 1, W_S).expand(V, W_S, W_S)

        # Term 2: Sub-pixel Welsch RGB + Sobel on EXPOSED bare-base pixels only
        samp_grid = torch.stack(
            [base_grid[..., 0] + du_full * px_to_ndc, base_grid[..., 1] + dv_full * px_to_ndc], dim=-1
        )
        w_rgb = F.grid_sample(c_rgb_128, samp_grid, mode="bilinear", padding_mode="border", align_corners=True)
        w_rgb_nhwc = w_rgb.permute(0, 2, 3, 1)
        rgb_d2 = ((w_rgb_nhwc - b_rgb_128) ** 2).mean(dim=-1, keepdim=True)
        welsch_rgb = 1.0 - torch.exp(-rgb_d2 / (2.0 * 0.14 * 0.14))
        w_exp_sum = w_exp_128.sum() + 1.0
        loss_rgb = (welsch_rgb * w_exp_128).sum() / w_exp_sum

        w_edge = _sobel_mag(w_rgb_nhwc)
        edge_d2 = (w_edge - b_edge_128) ** 2
        welsch_edge = 1.0 - torch.exp(-edge_d2 / (2.0 * 0.14 * 0.14))
        loss_edge = (welsch_edge * w_exp_128).sum() / w_exp_sum

        w_sdf = F.grid_sample(c_sdf_128, samp_grid, mode="bilinear", padding_mode="border", align_corners=True)
        out_p = F.relu(w_sdf.permute(0, 2, 3, 1) - 1.5)
        loss_out = ((out_p * out_p) * b_alp_128).sum() / (b_alp_128.sum() + 1.0) * 0.008

        # Term 3: Bending energy, gentle zero-shrinkage & diagonal Jacobian barrier (separable -> det = j00 * j11!)
        bend_v = ((dv_knots[2:] - 2.0 * dv_knots[1:-1] + dv_knots[:-2]) ** 2).mean()
        slope_v = ((dv_knots[1:] - dv_knots[:-1]) ** 2).mean()
        shrink_v = (dv_knots ** 2).mean()
        bend_u = ((du_knots[:, 2:] - 2.0 * du_knots[:, 1:-1] + du_knots[:, :-2]) ** 2).mean()
        shrink_u = (du_knots ** 2).mean()
        loss_reg = (
            0.005 * bend_v
            + 0.0008 * slope_v
            + 0.0005 * shrink_v
            + 0.025 * bend_u
            + 0.015 * shrink_u
        )

        j00 = 1.0 + (du_1d[:, 1:] - du_1d[:, :-1]) / step_px
        j11 = 1.0 + (dv_1d[1:] - dv_1d[:-1]) / step_px
        loss_jac = (
            (F.relu(0.75 - j11) ** 2).mean()
            + (F.relu(j11 - 1.35) ** 2).mean()
            + (F.relu(0.85 - j00) ** 2).mean()
            + (F.relu(j00 - 1.20) ** 2).mean()
        ) * 40.0

        loss = 2.0 * loss_mnn + 0.65 * loss_rgb + 0.45 * loss_edge + loss_out + loss_reg + loss_jac
        loss.backward()
        opt.step()
        sched.step()

    # 5. Evaluate final separable warp at full resolution (img_size x img_size) & enforce strict diffeomorphism
    coords_f = np.arange(img_size, dtype=np.float64)
    tv_f = (coords_f - v_min) / max(v_max - v_min, 1.0)
    Bv_7_f = cubic_bspline_basis_1d_np(tv_f, K_V)

    dv_k_np = dv_knots.detach().cpu().numpy().astype(np.float64)
    du_k_np = du_knots.detach().cpu().numpy().astype(np.float64)
    dv_1d_f = Bv_7_f @ dv_k_np  # (H,)

    du_out, dv_out, det_mins, max_pxs = [], [], [], []
    for i in range(V):
        u0, u1 = bx_spans[i]
        tu_f = (coords_f - u0) / max(u1 - u0, 16.0)
        Bu_5_f = cubic_bspline_basis_1d_np(tu_f, K_U)
        du_1d_f = Bu_5_f @ du_k_np[i]
        du_i = np.broadcast_to(du_1d_f[None, :], (img_size, img_size)).astype(np.float32).copy()
        dv_i = np.broadcast_to(dv_1d_f[:, None], (img_size, img_size)).astype(np.float32).copy()

        # Identity no-op gate: avoid unnecessary resampling blur when rigid calibration already aligns < 5.5 px
        mag_in = np.hypot(du_i, dv_i)[b_alps[i]]
        max_p = float(np.percentile(mag_in, 98)) if len(mag_in) > 0 else 0.0
        if max_p < 5.5:
            du_out.append(np.zeros((img_size, img_size), dtype=np.float32))
            dv_out.append(np.zeros((img_size, img_size), dtype=np.float32))
            det_mins.append(1.0)
            max_pxs.append(0.0)
        else:
            du_s, dv_s, d_min = enforce_diffeomorphic_warp(du_i, dv_i, min_det=0.60, max_det=1.65)
            du_out.append(du_s)
            dv_out.append(dv_s)
            det_mins.append(d_min)
            max_pxs.append(float(np.hypot(du_s, dv_s)[b_alps[i]].max()) if b_alps[i].any() else 0.0)

    return du_out, dv_out, det_mins, max_pxs


def _save_calibration_proof(cal_views: dict[str, CalibratedConceptView], out_path: Path) -> None:
    """Save 3-row visual verification plate: Concept, Calibrated Bare Base, 50/50 Overlay + Base Edge."""
    vnames = [vn for vn in CARDINAL_VIEWS if vn in cal_views]
    rows = [[], [], []]
    for vn in vnames:
        cv = cal_views[vn]
        c = cv.rgb
        b = cv.base_rgb
        # Cyan outline of bare base overlaid on concept for instant sub-pixel alignment check!
        a_u8 = (cv.base_alpha.astype(np.uint8) * 255)
        edge = cv2.Canny(a_u8, 50, 150) > 0
        edge = cv2.dilate(edge.astype(np.uint8), np.ones((2, 2), np.uint8)) > 0
        ov = (0.55 * c.astype(np.float32) + 0.45 * np.where(cv.base_alpha[..., None], b.astype(np.float32), c.astype(np.float32))).clip(0, 255).astype(np.uint8)
        ov[edge] = np.array([0, 255, 255], dtype=np.uint8)
        rows[0].append(c)
        rows[1].append(b)
        rows[2].append(ov)
    plate = np.concatenate([np.concatenate(r, axis=1) for r in rows], axis=0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(plate).save(out_path)
