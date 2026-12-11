"""Phase 3: Dense 2D-3D UV Template Matching & Closed-Form Orthographic RANSAC PnP.

Replaces brute-force 24-cube sequential sweeping with:
1. 18-view spherical UV-textured + local-XYZ template bank (~5 ms rasterization).
2. Batched GPU DINOv2 (37x37) dense Mutual Nearest Neighbor (MNN) 2D-3D correspondence matching.
3. Exact closed-form multi-view & single-view orthographic Similarity PnP (`det(R) == +1`)
   wrapped in deterministic RANSAC + Huber-IRLS Gauss-Newton on `SO(3) x R^+ x R^3`.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from rigfit.pipeline.common import GpuMesh, NvDiffRenderer, OrthoCamera, unit

if TYPE_CHECKING:
    from rigfit.pipeline.calibrate import CalibratedConceptView
    from rigfit.pipeline.dino import TorchDinoExtractor


def _rodrigues_np(w: np.ndarray) -> np.ndarray:
    """Exponential map so(3) -> SO(3) (guaranteed det == +1)."""
    theta = float(np.linalg.norm(w))
    if theta < 1e-10:
        return np.eye(3, dtype=np.float64)
    k = w / theta
    K = np.array(
        [
            [0.0, -k[2], k[1]],
            [k[2], 0.0, -k[0]],
            [-k[1], k[0], 0.0],
        ],
        dtype=np.float64,
    )
    return np.eye(3, dtype=np.float64) + np.sin(theta) * K + (1.0 - np.cos(theta)) * (K @ K)


def _project_so3(M: np.ndarray) -> tuple[np.ndarray, float]:
    """Polar projection of 3x3 matrix M onto closest s * R with R in SO(3) (det == +1), s > 0."""
    U, S, Vt = np.linalg.svd(M)
    R = U @ Vt
    if np.linalg.det(R) < 0.0:
        U[:, -1] *= -1.0
        R = U @ Vt
    s = float(max(np.mean(S), 1e-5))
    return R, s


def _build_ortho_obs(
    uv_px: np.ndarray,
    cam_indices: np.ndarray,
    cams: Sequence[OrthoCamera],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert pixel observations (N, 2) -> camera projection rows P (N, 2, 3), targets q (N, 2), scales ppm (N,)."""
    N = len(uv_px)
    P = np.empty((N, 2, 3), dtype=np.float64)
    q = np.empty((N, 2), dtype=np.float64)
    ppm = np.empty(N, dtype=np.float64)
    for i in range(N):
        c = cams[int(cam_indices[i])]
        half = 0.5 * float(c.img_size)
        inv_ppm = 1.0 / max(float(c.px_per_m), 1e-6)
        P[i, 0] = c.right
        P[i, 1] = c.up
        q[i, 0] = (float(uv_px[i, 0]) - half) * inv_ppm + float(np.dot(c.right, c.center_3d))
        q[i, 1] = (half - float(uv_px[i, 1])) * inv_ppm + float(np.dot(c.up, c.center_3d))
        ppm[i] = float(c.px_per_m)
    return P, q, ppm


def _reproj_errors_px(
    pts_3d: np.ndarray,
    P: np.ndarray,
    q: np.ndarray,
    ppm: np.ndarray,
    R: np.ndarray,
    s: float,
    t: np.ndarray,
) -> np.ndarray:
    """Compute per-correspondence Euclidean pixel reprojection error (N,)."""
    xw = (s * (pts_3d @ R.T)) + t[None, :]  # (N, 3)
    pred = np.einsum("nij,nj->ni", P, xw)   # (N, 2)
    err_m = np.linalg.norm(pred - q, axis=-1)
    return err_m * ppm


def _refine_ortho_pnp_gn(
    pts_3d: np.ndarray,
    P: np.ndarray,
    q: np.ndarray,
    ppm: np.ndarray,
    R_init: np.ndarray,
    s_init: float,
    t_init: np.ndarray,
    weights: np.ndarray | None = None,
    n_iters: int = 8,
    huber_px: float = 10.0,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Damped Gauss-Newton refinement on SO(3) x R^+ x R^3 with Huber IRLS weights."""
    R = R_init.astype(np.float64).copy()
    s = float(max(s_init, 1e-4))
    t = t_init.astype(np.float64).copy()
    N = len(pts_3d)
    w_base = np.ones(N, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)

    for _ in range(n_iters):
        rp = pts_3d @ R.T                        # (N, 3)
        xw = s * rp + t[None, :]                 # (N, 3)
        pred = np.einsum("nij,nj->ni", P, xw)    # (N, 2)
        res_m = pred - q                         # (N, 2)
        err_px = np.linalg.norm(res_m, axis=-1) * ppm
        if huber_px > 0.0:
            w_h = np.where(err_px <= huber_px, 1.0, huber_px / np.maximum(err_px, 1e-6))
        else:
            w_h = np.ones(N, dtype=np.float64)
        sw = np.sqrt(np.maximum(w_base * w_h, 1e-8)) * ppm  # work in pixel residuals!

        # Build Jacobian J: (2N, 7) w.r.t. [dw_x, dw_y, dw_z, d(log s), dt_x, dt_y, dt_z]
        # Left perturbation: R_new = exp([dw]_x) R => d(s R p)/dw = -s [R p]_x = s (cross(dw, rp))
        # Column j of d(s R p)/dw is cross(e_j, s*rp)
        srp = s * rp
        J = np.zeros((2 * N, 7), dtype=np.float64)
        r_vec = np.zeros(2 * N, dtype=np.float64)

        # d(xw)/dw_0 = (0, -srp_z, srp_y), dw_1 = (srp_z, 0, -srp_x), dw_2 = (-srp_y, srp_x, 0)
        dx_dw0 = np.stack([np.zeros(N), -srp[:, 2], srp[:, 1]], axis=-1)
        dx_dw1 = np.stack([srp[:, 2], np.zeros(N), -srp[:, 0]], axis=-1)
        dx_dw2 = np.stack([-srp[:, 1], srp[:, 0], np.zeros(N)], axis=-1)

        for row_k in range(2):
            Pk = P[:, row_k, :]  # (N, 3)
            idx = slice(row_k, 2 * N, 2)
            J[idx, 0] = (Pk * dx_dw0).sum(axis=-1) * sw
            J[idx, 1] = (Pk * dx_dw1).sum(axis=-1) * sw
            J[idx, 2] = (Pk * dx_dw2).sum(axis=-1) * sw
            J[idx, 3] = (Pk * srp).sum(axis=-1) * sw
            J[idx, 4:7] = Pk * sw[:, None]
            r_vec[idx] = res_m[:, row_k] * sw

        JTJ = J.T @ J + 1e-6 * np.eye(7)
        JTr = J.T @ r_vec
        try:
            delta = -np.linalg.solve(JTJ, JTr)
        except np.linalg.LinAlgError:
            break

        # Cap step size for stability
        dw = delta[:3]
        dn = float(np.linalg.norm(dw))
        if dn > 0.5:
            dw = dw * (0.5 / dn)
        dlog_s = float(np.clip(delta[3], -0.4, 0.4))
        dt = delta[4:7]

        R = _rodrigues_np(dw) @ R
        # Re-orthonormalize strictly onto SO(3)
        R, _ = _project_so3(R)
        s = float(np.clip(s * np.exp(dlog_s), 1e-4, 1e3))
        t = t + dt
        if dn < 1e-7 and abs(dlog_s) < 1e-7 and float(np.linalg.norm(dt)) < 1e-7:
            break

    return R, s, t


def solve_ortho_pnp_closed_form(
    pts_3d: np.ndarray,
    uv_px: np.ndarray,
    cam_indices: np.ndarray,
    cams: Sequence[OrthoCamera],
    weights: np.ndarray | None = None,
    anchor_center_3d: np.ndarray | None = None,
    refine_iters: int = 8,
    huber_px: float = 10.0,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Closed-form calibrated orthographic Similarity PnP (`R in SO(3), s > 0, t in R^3`).

    - Multi-view (`>= 2` distinct views, `N >= 6`): solves exact linear system `P_i (A p_i + t) = q_i`,
      polar-projects `A -> s R` with `det(R) == +1`, then refines via Gauss-Newton on `SO(3) x R^+ x R^3`.
    - Single-view (`1` view, `N >= 4`): solves exact 2x3 orthographic affine projection, Stiefel-projects
      onto orthonormal `(e1, e2)` and completes `e3 = e1 x e2` (`det(R) == +1`), anchoring depth along `ray`.
    """
    pts = np.asarray(pts_3d, dtype=np.float64)
    uv = np.asarray(uv_px, dtype=np.float64)
    cidx = np.asarray(cam_indices, dtype=np.int64)
    N = len(pts)
    uniq_cams = np.unique(cidx)
    P, q, ppm = _build_ortho_obs(uv, cidx, cams)
    w = np.ones(N, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    sw = np.sqrt(np.maximum(w, 1e-8))

    if len(uniq_cams) >= 2 and N >= 6:
        # Linear system in 12 unknowns: [A_00, A_01, A_02, A_10, A_11, A_12, A_20, A_21, A_22, tx, ty, tz]
        M = np.zeros((2 * N, 12), dtype=np.float64)
        b = np.zeros(2 * N, dtype=np.float64)
        for row_k in range(2):
            Pk = P[:, row_k, :]  # (N, 3)
            idx = slice(row_k, 2 * N, 2)
            # (Pk[:, a] * pts[:, b]) for a in 0..2, b in 0..2
            for a in range(3):
                M[idx, 3 * a : 3 * a + 3] = (Pk[:, a : a + 1] * pts) * sw[:, None]
            M[idx, 9:12] = Pk * sw[:, None]
            b[idx] = q[:, row_k] * sw
        sol, _, _, _ = np.linalg.lstsq(M, b, rcond=None)
        A = sol[:9].reshape(3, 3)
        t0 = sol[9:12]
        R0, s0 = _project_so3(A)
        # Closed-form optimal (s, t) given R0 before GN
        rp = pts @ R0.T
        M_st = np.zeros((2 * N, 4), dtype=np.float64)
        for row_k in range(2):
            Pk = P[:, row_k, :]
            idx = slice(row_k, 2 * N, 2)
            M_st[idx, 0] = (Pk * rp).sum(axis=-1) * sw
            M_st[idx, 1:4] = Pk * sw[:, None]
        st_sol, _, _, _ = np.linalg.lstsq(M_st, b, rcond=None)
        if st_sol[0] > 1e-4:
            s0 = float(st_sol[0])
            t0 = st_sol[1:4]
        if refine_iters > 0:
            return _refine_ortho_pnp_gn(pts, P, q, ppm, R0, s0, t0, weights=w, n_iters=refine_iters, huber_px=huber_px)
        return R0, s0, t0

    # Single-view weak-perspective / orthographic PnP (N >= 4)
    cam = cams[int(uniq_cams[0])]
    # Solve [p_i, 1] @ [a1, a2] = [q_x, q_y] (relative to cam.center_3d)
    q_rel = np.empty((N, 2), dtype=np.float64)
    q_rel[:, 0] = q[:, 0] - float(np.dot(cam.right, cam.center_3d))
    q_rel[:, 1] = q[:, 1] - float(np.dot(cam.up, cam.center_3d))
    X = np.concatenate([pts, np.ones((N, 1), dtype=np.float64)], axis=1)  # (N, 4)
    Xw = X * sw[:, None]
    Yw = q_rel * sw[:, None]
    sol_1v, _, _, _ = np.linalg.lstsq(Xw, Yw, rcond=None)  # (4, 2)
    A23 = sol_1v[:3, :].T  # (2, 3): rows are s*e1^T, s*e2^T in local coords
    t2d = sol_1v[3, :]

    U2, S2, Vt2 = np.linalg.svd(A23, full_matrices=False)
    E12 = U2 @ Vt2  # (2, 3) orthonormal rows
    e1, e2 = E12[0], E12[1]
    e3 = np.cross(e1, e2)
    # In right-handed camera basis C_basis = [right, up, -ray] (det == +1):
    # C_basis^T R_world = [e1; e2; e3] => R_world = C_basis @ [e1; e2; e3] (det == +1!)
    C_basis = np.column_stack([cam.right, cam.up, -cam.ray])
    R0 = C_basis @ np.vstack([e1, e2, e3])
    R0, _ = _project_so3(R0)
    s0 = float(max(0.5 * (S2[0] + S2[1]), 1e-4))
    # Depth along cam.ray anchored to anchor_center_3d (or cam.center_3d)
    ref_c = cam.center_3d if anchor_center_3d is None else np.asarray(anchor_center_3d, dtype=np.float64)
    depth_ref = float(np.dot(ref_c - cam.center_3d, cam.ray))
    t0 = cam.center_3d + t2d[0] * cam.right + t2d[1] * cam.up + depth_ref * cam.ray
    if refine_iters > 0:
        R_ref, s_ref, t_ref = _refine_ortho_pnp_gn(
            pts, P, q, ppm, R0, s0, t0, weights=w, n_iters=min(refine_iters, 5), huber_px=huber_px
        )
        # Keep unconstrained ray-depth anchored cleanly
        d_cur = float(np.dot(t_ref - ref_c, cam.ray))
        t_ref = t_ref - d_cur * cam.ray
        return R_ref, s_ref, t_ref
    return R0, s0, t0


def solve_ortho_pnp_ransac(
    pts_3d: np.ndarray,
    uv_px: np.ndarray,
    cam_indices: np.ndarray,
    cams: Sequence[OrthoCamera],
    weights: np.ndarray | None = None,
    anchor_center_3d: np.ndarray | None = None,
    n_trials: int = 96,
    inlier_px: float = 12.0,
    seed: int = 42,
) -> tuple[np.ndarray, float, np.ndarray, int, float] | None:
    """Deterministic RANSAC orthographic Similarity PnP (`det(R) == +1`).

    Returns `(R [3,3] float32, s float, t [3] float32, n_inliers int, rms_px float)` or `None`.
    """
    pts = np.asarray(pts_3d, dtype=np.float64)
    uv = np.asarray(uv_px, dtype=np.float64)
    cidx = np.asarray(cam_indices, dtype=np.int64)
    N = len(pts)
    uniq = np.unique(cidx)
    min_k = 6 if len(uniq) >= 2 else 4
    if N < min_k:
        return None

    P, q, ppm = _build_ortho_obs(uv, cidx, cams)
    w_all = np.ones(N, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    rng = np.random.default_rng(seed)

    # Pre-group indices by camera for balanced multi-view sampling
    by_cam = [np.where(cidx == u)[0] for u in uniq]
    probs = np.maximum(w_all, 1e-4)
    probs = probs / probs.sum()

    best_score = -1e18
    best_pose: tuple[np.ndarray, float, np.ndarray] | None = None
    best_inl_mask: np.ndarray | None = None

    for trial in range(n_trials):
        if trial == 0:
            # First trial: full weighted least squares (fast path when mostly inliers)
            sub = np.arange(N)
        elif len(uniq) >= 2:
            # Stratified multi-view minimal sample (guarantees >= 2 views!)
            picks: list[int] = []
            for grp in by_cam:
                k_take = min(len(grp), max(2, min_k // len(uniq)))
                picks.extend(rng.choice(grp, size=k_take, replace=False).tolist())
            sub = np.unique(np.asarray(picks, dtype=np.int64))
            if len(sub) < min_k:
                extra = rng.choice(N, size=min_k, replace=False, p=probs)
                sub = np.unique(np.concatenate([sub, extra]))[:min_k]
            elif len(sub) > 8:
                sub = rng.choice(sub, size=8, replace=False)
        else:
            sub = rng.choice(N, size=min_k, replace=False, p=probs)

        try:
            R_c, s_c, t_c = solve_ortho_pnp_closed_form(
                pts[sub], uv[sub], cidx[sub], cams,
                weights=w_all[sub],
                anchor_center_3d=anchor_center_3d,
                refine_iters=2 if trial == 0 else 0,
                huber_px=inlier_px,
            )
        except Exception:
            continue
        if not (np.isfinite(s_c) and 1e-4 < s_c < 1e3 and np.all(np.isfinite(R_c)) and np.all(np.isfinite(t_c))):
            continue

        errs = _reproj_errors_px(pts, P, q, ppm, R_c, s_c, t_c)
        inl = errs <= inlier_px
        # Truncated quadratic MSAC score (higher = better)
        score = float((w_all * np.maximum(0.0, 1.0 - (errs / max(inlier_px, 1e-3)) ** 2)).sum())
        if score > best_score and int(inl.sum()) >= min_k:
            best_score = score
            best_pose = (R_c, s_c, t_c)
            best_inl_mask = inl

    if best_pose is None or best_inl_mask is None:
        return None

    # Refit on all winning inliers with full Huber-IRLS Gauss-Newton!
    inl_idx = np.where(best_inl_mask)[0]
    R_fin, s_fin, t_fin = solve_ortho_pnp_closed_form(
        pts[inl_idx], uv[inl_idx], cidx[inl_idx], cams,
        weights=w_all[inl_idx],
        anchor_center_3d=anchor_center_3d,
        refine_iters=10,
        huber_px=0.75 * inlier_px,
    )
    errs_fin = _reproj_errors_px(pts, P, q, ppm, R_fin, s_fin, t_fin)
    inl_fin = errs_fin <= inlier_px
    n_inl = int(inl_fin.sum())
    rms = float(np.sqrt(np.mean(errs_fin[inl_fin] ** 2))) if n_inl > 0 else float(np.sqrt(np.mean(errs_fin ** 2)))
    return R_fin.astype(np.float32), float(s_fin), t_fin.astype(np.float32), n_inl, rms


def _generate_18_template_cameras(extent: float, resolution: int = 256) -> list[OrthoCamera]:
    """18 evenly distributed spherical viewpoints (6 cardinal + 12 mid-elevation +-35 deg)."""
    span = max(float(extent), 1e-4) * 1.20
    ppm = float(resolution) / span
    dirs: list[tuple[np.ndarray, np.ndarray]] = [
        # 6 cardinal faces
        (np.array([0.0, -1.0, 0.0]), np.array([0.0, 0.0, 1.0])),
        (np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])),
        (np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])),
        (np.array([-1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])),
        (np.array([0.0, 0.0, 1.0]), np.array([0.0, 1.0, 0.0])),
        (np.array([0.0, 0.0, -1.0]), np.array([0.0, -1.0, 0.0])),
    ]
    # 12 oblique viewpoints (+35 deg and -35 deg elevation at 60 deg azimuth steps)
    for elev_deg in (35.0, -35.0):
        el = np.deg2rad(elev_deg)
        ce, se = float(np.cos(el)), float(np.sin(el))
        for k in range(6):
            az = np.deg2rad(k * 60.0 + (30.0 if elev_deg < 0 else 0.0))
            eye = np.array([ce * np.cos(az), ce * np.sin(az), se], dtype=np.float64)
            dirs.append((unit(eye), np.array([0.0, 0.0, 1.0])))

    cams: list[OrthoCamera] = []
    for idx, (eye_dir, up_h) in enumerate(dirs):
        ray = -unit(eye_dir)
        u = unit(up_h - ray * float(np.dot(up_h, ray)))
        r = unit(np.cross(ray, u))
        cams.append(OrthoCamera(f"tpl_{idx}", r, u, ray, np.zeros(3), ppm, resolution))
    return cams


def propose_pnp_poses_dense_dino(
    gm: GpuMesh,
    cal_views: dict[str, CalibratedConceptView],
    masks_vis: dict[str, np.ndarray],
    vnames: list[str],
    active_flags: list[bool],
    ren: NvDiffRenderer,
    extractor: TorchDinoExtractor | None,
    vmin: np.ndarray,
    vmax: np.ndarray,
    flip_opts: Sequence[bool],
    device: str = "cuda",
) -> list[tuple[np.ndarray, float, np.ndarray, bool, int]]:
    """Propose continuous-SO(3) `(R, s, t, flip_x, n_inliers)` poses via 18-view dense DINOv2 + ortho RANSAC PnP."""
    if extractor is None:
        return []
    act_vis = [vi for vi, act in enumerate(active_flags) if act and int(masks_vis[vnames[vi]].sum()) >= 40]
    if not act_vis:
        return []

    G = extractor.grid  # 37 for 518x518
    T_RES = 256
    tpl_cams = _generate_18_template_cameras(gm.extent, resolution=T_RES)
    M = len(tpl_cams)

    # 1. Render 18 textured + local-XYZ templates in ONE batched GPU call (~5 ms)
    t_rgb, t_alp, t_xyz = ren.render_views_textured_xyz(
        gm.verts_full, gm.faces_full, gm.uv_full, gm.tex_gpu, gm.vcol_full, gm.norms_full,
        tpl_cams, resolution=T_RES, shade=True, bg_color=0.94,
    )
    t_imgs = [(t_rgb[m].detach().cpu().numpy().clip(0.0, 1.0) * 255.0).astype(np.uint8) for m in range(M)]
    # Downsample template alpha & local XYZ to exact (M, G, G) DINOv2 patch grid
    t_alp_g = F.interpolate(t_alp.unsqueeze(1), size=(G, G), mode="area")[:, 0] > 0.35          # (M, G, G)
    t_xyz_g = F.interpolate(t_xyz.permute(0, 3, 1, 2), size=(G, G), mode="nearest").permute(0, 2, 3, 1)  # (M, G, G, 3)

    # 2. Extract tight crops for active concept views & batch DINOv2 with all 18 templates!
    c_crops: list[np.ndarray] = []
    c_meta: list[tuple[int, int, int, int, int, torch.Tensor]] = []  # (vi, y0, y1, x0, x1, mask_g)
    for vi in act_vis:
        vn = vnames[vi]
        mv = masks_vis[vn]
        ys, xs = np.nonzero(mv)
        H, W = mv.shape
        y0, y1, x0, x1 = int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())
        pad = max(14, int(0.18 * max(y1 - y0, x1 - x0)))
        cy0, cy1 = max(0, y0 - pad), min(H, y1 + pad + 1)
        cx0, cx1 = max(0, x0 - pad), min(W, x1 + pad + 1)
        # Mask background to neutral gray so DINOv2 focuses cleanly on the part's own texture!
        rgb_crop = cal_views[vn].rgb[cy0:cy1, cx0:cx1].copy()
        m_crop = mv[cy0:cy1, cx0:cx1]
        bg_val = np.uint8(240)
        rgb_crop[~m_crop] = bg_val
        c_crops.append(rgb_crop)
        mg_np = cv2.resize(m_crop.astype(np.float32), (G, G), interpolation=cv2.INTER_AREA) > 0.25
        c_meta.append((vi, cy0, cy1, cx0, cx1, torch.tensor(mg_np, device=device, dtype=torch.bool)))

    all_feats = extractor.extract(t_imgs + c_crops)  # (M + V_act, C, G, G)
    t_feats = torch.tensor(all_feats[:M].transpose(0, 2, 3, 1), device=device, dtype=torch.float32)  # (M, G, G, C)
    c_feats = torch.tensor(all_feats[M:].transpose(0, 2, 3, 1), device=device, dtype=torch.float32)  # (V_act, G, G, C)

    # Pre-flatten template foreground features and 3D coordinates per template m
    t_f_list: list[torch.Tensor] = []
    t_p_list: list[np.ndarray] = []
    for m in range(M):
        mask_m = t_alp_g[m]
        if int(mask_m.sum().item()) >= 6:
            t_f_list.append(F.normalize(t_feats[m][mask_m], dim=-1))
            t_p_list.append(t_xyz_g[m][mask_m].detach().cpu().numpy().astype(np.float64))
        else:
            t_f_list.append(torch.zeros((0, t_feats.shape[-1]), device=device))
            t_p_list.append(np.zeros((0, 3), dtype=np.float64))

    # 3. For each active concept view, find top-matching templates via GPU dense MNN!
    cams_full = [cal_views[vn].cam for vn in vnames]
    hull_ctr = (0.5 * (vmin + vmax)).astype(np.float64)
    # Per-view top template match sets: list of (score, pts_3d, uv_px, cam_idx, weights)
    per_view_matches: list[list[tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = []

    for ci, (vi, cy0, cy1, cx0, cx1, mg) in enumerate(c_meta):
        ys_g, xs_g = torch.nonzero(mg, as_tuple=True)
        if len(ys_g) < 6:
            per_view_matches.append([])
            continue
        cf_v = F.normalize(c_feats[ci][ys_g, xs_g], dim=-1)  # (Nc, C)
        # Pixel coords in full 512x512 calibrated concept frame for each grid cell
        u_px = (cx0 + (xs_g.float() + 0.5) * float(cx1 - cx0) / float(G)).cpu().numpy()
        v_px = (cy0 + (ys_g.float() + 0.5) * float(cy1 - cy0) / float(G)).cpu().numpy()
        uv_c = np.stack([u_px, v_px], axis=-1).astype(np.float64)

        view_cands: list[tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        for m in range(M):
            tf_m = t_f_list[m]
            if tf_m.shape[0] < 6:
                continue
            sim = cf_v @ tf_m.T  # (Nc, Nt)
            nn_t = sim.argmax(dim=1)
            nn_c = sim.argmax(dim=0)
            idx_c = torch.arange(cf_v.shape[0], device=device)
            mnn = nn_c[nn_t] == idx_c
            s_val = sim[idx_c, nn_t]
            keep = mnn & (s_val >= 0.42)
            n_k = int(keep.sum().item())
            if n_k < 5:
                continue
            k_c = idx_c[keep].cpu().numpy()
            k_t = nn_t[keep].cpu().numpy()
            k_w = s_val[keep].cpu().numpy().astype(np.float64)
            # Score balances number of MNN matches and average similarity
            tot_sc = float(k_w.sum())
            view_cands.append((
                tot_sc,
                t_p_list[m][k_t],
                uv_c[k_c],
                np.full(n_k, vi, dtype=np.int64),
                k_w,
            ))
        view_cands.sort(key=lambda x: -x[0])
        per_view_matches.append(view_cands[:3])

    # 4. Run multi-view and single-view orthographic RANSAC PnP across flip_opts
    proposals: list[tuple[np.ndarray, float, np.ndarray, bool, int]] = []
    h_diag = float(np.linalg.norm(vmax - vmin))
    s_lo = max(0.18 * h_diag / max(float(gm.extent), 1e-4), 1e-3)
    s_hi = max(2.8 * h_diag / max(float(gm.extent), 1e-4), s_lo * 2.0)

    def _try_add(R_p: np.ndarray, s_p: float, t_p: np.ndarray, fx: bool, n_inl: int) -> None:
        if not (s_lo <= s_p <= s_hi):
            return
        # Deduplicate within ~18 deg rotation for same chirality
        for R_ex, _, _, fx_ex, _ in proposals:
            if fx_ex == fx and float(np.trace(R_p.T @ R_ex)) > 2.90:
                return
        proposals.append((R_p, s_p, t_p, fx, n_inl))

    for flip_x in flip_opts:
        # (A) Combined multi-view top-1 & top-2 template pools
        for rank_k in (0, 1):
            pts_l, uv_l, ci_l, w_l = [], [], [], []
            for vm in per_view_matches:
                if len(vm) > rank_k:
                    _, p3, u2, ci_a, wa = vm[rank_k]
                    pts_l.append(p3)
                    uv_l.append(u2)
                    ci_l.append(ci_a)
                    w_l.append(wa)
            if len(pts_l) >= 2:
                pts_cat = np.concatenate(pts_l, axis=0).copy()
                if flip_x:
                    pts_cat[:, 0] *= -1.0
                res = solve_ortho_pnp_ransac(
                    pts_cat,
                    np.concatenate(uv_l, axis=0),
                    np.concatenate(ci_l, axis=0),
                    cams_full,
                    weights=np.concatenate(w_l, axis=0),
                    anchor_center_3d=hull_ctr,
                    n_trials=96,
                    inlier_px=14.0,
                )
                if res is not None:
                    _try_add(res[0], res[1], res[2], flip_x, res[3])

        # (B) Multi-view pool combining top-2 templates per view (robust when best template is ambiguous)
        pts_all, uv_all, ci_all, w_all = [], [], [], []
        for vm in per_view_matches:
            for _, p3, u2, ci_a, wa in vm[:2]:
                pts_all.append(p3)
                uv_all.append(u2)
                ci_all.append(ci_a)
                w_all.append(wa)
        if pts_all:
            pts_cat = np.concatenate(pts_all, axis=0).copy()
            if flip_x:
                pts_cat[:, 0] *= -1.0
            res = solve_ortho_pnp_ransac(
                pts_cat,
                np.concatenate(uv_all, axis=0),
                np.concatenate(ci_all, axis=0),
                cams_full,
                weights=np.concatenate(w_all, axis=0),
                anchor_center_3d=hull_ctr,
                n_trials=110,
                inlier_px=14.0,
            )
            if res is not None:
                _try_add(res[0], res[1], res[2], flip_x, res[3])

        # (C) Top-2 single-view PnP hypotheses (recovers oblique orientations even on 1-view-dominant parts!)
        sv_best = sorted(
            [item for vm in per_view_matches for item in vm[:1]],
            key=lambda x: -x[0],
        )[:2]
        for _, p3, u2, ci_a, wa in sv_best:
            pts_sv = p3.copy()
            if flip_x:
                pts_sv[:, 0] *= -1.0
            res = solve_ortho_pnp_ransac(
                pts_sv, u2, ci_a, cams_full,
                weights=wa,
                anchor_center_3d=hull_ctr,
                n_trials=64,
                inlier_px=12.0,
            )
            if res is not None:
                _try_add(res[0], res[1], res[2], flip_x, res[3])

    return proposals[:10]
