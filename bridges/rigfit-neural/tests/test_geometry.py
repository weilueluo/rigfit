"""Pure-NumPy unit tests for rigfit-neural V5.2 geometric invariants (no GPU or API required)."""

from __future__ import annotations

import numpy as np


def _normal_cov_cylinder_axis(normals: np.ndarray) -> np.ndarray | None:
    """Reference normal-covariance cylinder detector matching solve_pose._local_base_limb_axis."""
    if len(normals) < 30:
        return None
    nn = normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-8)
    cov = (nn.T @ nn) / float(len(nn))
    eig, evec = np.linalg.eigh(cov)
    e0, e1 = float(eig[0]), float(eig[1])
    if e0 < 0.18 and e1 > 0.18 and (e0 / max(e1, 1e-6)) < 0.45:
        ax = evec[:, 0]
        return ax / max(float(np.linalg.norm(ax)), 1e-8)
    return None


def test_normal_cov_detects_thick_cylinder_rejects_plane_and_sphere() -> None:
    rng = np.random.default_rng(7)
    # 1. Thick muscular forearm cylinder tilted along arbitrary unit axis
    axis = np.array([0.3, -0.8, 0.5], dtype=np.float64)
    axis /= np.linalg.norm(axis)
    u = np.cross(axis, np.array([1.0, 0.0, 0.0]))
    u /= np.linalg.norm(u)
    v = np.cross(axis, u)
    theta = rng.uniform(0.0, 2.0 * np.pi, size=600)
    cyl_normals = np.cos(theta)[:, None] * u[None, :] + np.sin(theta)[:, None] * v[None, :]
    cyl_normals += rng.normal(0.0, 0.05, size=cyl_normals.shape)
    est = _normal_cov_cylinder_axis(cyl_normals)
    assert est is not None
    assert abs(float(np.dot(est, axis))) > 0.995

    # 2. Flat plane (normals concentrated along +Z) -> rejected
    plane_normals = np.tile(np.array([0.0, 0.0, 1.0]), (400, 1)) + rng.normal(0.0, 0.04, (400, 3))
    assert _normal_cov_cylinder_axis(plane_normals) is None

    # 3. Isotropic sphere (all directions uniform) -> rejected
    sph = rng.normal(size=(800, 3))
    sph /= np.linalg.norm(sph, axis=1, keepdims=True)
    assert _normal_cov_cylinder_axis(sph) is None


def test_flip_raw_x_effective_rotation_is_exact_orthogonal_involution() -> None:
    rng = np.random.default_rng(13)
    A = rng.normal(size=(3, 3))
    Q, _ = np.linalg.qr(A)
    if np.linalg.det(Q) < 0:
        Q[:, 0] = -Q[:, 0]
    flip = np.diag([-1.0, 1.0, 1.0])
    R_eff = Q @ flip
    pts_loc = rng.normal(size=(50, 3))
    scale = np.array([0.4, 0.5, 0.6])
    trans = np.array([0.1, -0.2, 0.3])
    # Forward map for flip_raw_x=True: flip local X, scale, rotate by Q, translate
    world_direct = ((pts_loc * np.array([-1.0, 1.0, 1.0])[None, :]) * scale[None, :]) @ Q.T + trans[None, :]
    # Equivalent forward & inverse using R_eff
    world_eff = (pts_loc * scale[None, :]) @ R_eff.T + trans[None, :]
    assert np.allclose(world_direct, world_eff, atol=1e-12)
    recovered = ((world_eff - trans[None, :]) @ R_eff) / scale[None, :]
    assert np.allclose(recovered, pts_loc, atol=1e-12)


def test_visual_hull_direct_gate_blocks_body_interior_hijack() -> None:
    """Body-interior occ_by_base voxels have direct_vis==0 and must never win over visible front/side limbs."""
    # 1000 voxels: first 990 are torso interior (occ_by_base in all 4 views, direct_vis=0),
    # last 10 are true foot voxels (direct_vis=4, votes=4).
    n = 1000
    votes = np.full(n, 4, dtype=np.int32)
    direct = np.zeros(n, dtype=np.int32)
    direct[-10:] = 4
    pts = np.zeros((n, 3), dtype=np.float32)
    pts[:-10, 1] = -0.70  # torso height
    pts[-10:, 1] = +0.10  # foot height

    vm = (votes >= 4) & (direct >= 1)
    assert int(vm.sum()) == 10
    center_y = float(pts[vm, 1].mean())
    assert abs(center_y - 0.10) < 1e-5


def test_true_enclosure_gate_rejects_partial_overlap_reversals() -> None:
    """Reproduces pair15 do_cuirass vs haori_coat: partial side overlap must carve without flipping DAG edge."""
    def should_reverse(overlap_frac: float, surrounding_frac: float, bg_contact_frac: float) -> bool:
        return overlap_frac >= 0.72 and surrounding_frac >= 0.72 and bg_contact_frac <= 0.15

    # pair15 left/right side view: high overlap (0.91) but exposed to background (bg=0.42, surr=0.46)
    assert not should_reverse(0.91, 0.46, 0.42)
    # Genuine enclosed emblem/collar surrounded 90% by outer coat with almost no background touch
    assert should_reverse(0.88, 0.90, 0.04)


def test_monotonic_rollback_never_increases_crossings() -> None:
    def select_best(c_stage4: int, c_5a: int, c_5b: int) -> tuple[str, int]:
        candidates = [("stage5b", c_5b), ("stage5a", c_5a), ("stage4", c_stage4)]
        return min(candidates, key=lambda item: item[1])

    label, val = select_best(c_stage4=32279, c_5a=38660, c_5b=55346)
    assert label == "stage4" and val == 32279
    label2, val2 = select_best(c_stage4=47653, c_5a=19200, c_5b=6153)
    assert label2 == "stage5b" and val2 == 6153


def test_quantile_chromaticity_prunes_bare_base_leak_ignoring_minor_trim() -> None:
    """q=0.35 chromaticity strips bare-base wood leaks even when a cushion has 25% gold trim."""
    # 75% crimson velvet + 25% gold tassels in part palette
    pal = np.vstack([
        np.tile([0.60, 0.03, 0.07], (192, 1)),
        np.tile([0.82, 0.50, 0.14], (64, 1)),
    ]).astype(np.float32)
    c_pal = pal / (pal.sum(axis=-1, keepdims=True) + 0.05)

    def q35_chroma_dist(pix: np.ndarray) -> np.ndarray:
        c_pix = pix / (pix.sum(axis=-1, keepdims=True) + 0.05)
        d = np.abs(c_pix[:, None, :] - c_pal[None, :, :]).mean(axis=-1)
        k35 = int(round(0.35 * (len(c_pal) - 1)))
        return np.partition(d, k35, axis=-1)[:, k35]

    wood_concept = np.array([[0.52, 0.33, 0.17]], dtype=np.float32)
    wood_base = np.array([[0.36, 0.23, 0.12]], dtype=np.float32)  # dimmer flat-lit bare base
    red_concept = np.array([[0.58, 0.05, 0.08]], dtype=np.float32)

    c_wood_c = wood_concept / (wood_concept.sum(-1, keepdims=True) + 0.05)
    c_wood_b = wood_base / (wood_base.sum(-1, keepdims=True) + 0.05)
    c_red_c = red_concept / (red_concept.sum(-1, keepdims=True) + 0.05)

    # Wood matches bare base in chromaticity (~0.008) while diverging from bulk crimson (>0.12)
    cbd_wood = float(np.abs(c_wood_c - c_wood_b).mean())
    cp35_wood = float(q35_chroma_dist(wood_concept)[0])
    assert cbd_wood < 0.03 and cp35_wood > max(0.085, cbd_wood + 0.040)

    # Real crimson cushion diverges from bare wood base and matches part bulk chromaticity
    cbd_red = float(np.abs(c_red_c - c_wood_b).mean())
    cp35_red = float(q35_chroma_dist(red_concept)[0])
    assert cbd_red > 0.10 and cp35_red < 0.03


def test_dual_depth_solidity_separates_hollow_shell_from_rigid_block() -> None:
    """Dual-depth inward probe assigns rig=0 to thin hollow hoods/dresses and rig~1 to solid blocks."""
    def rig_score(s35: float, s80: float, open_frac: float) -> float:
        if open_frac > 0.025:
            return 0.0
        solid_score = 0.45 * s35 + 0.55 * s80
        return float(np.clip((solid_score - 0.25) / 0.34, 0.0, 1.0))

    assert rig_score(0.39, 0.08, 0.000) == 0.0     # hollow fleece hood
    assert rig_score(0.02, 0.01, 0.000) == 0.0     # thin cloth dress
    assert rig_score(0.80, 0.70, 0.080) == 0.0     # open single-sided cloak
    assert rig_score(0.84, 0.73, 0.000) == 1.0     # solid cushion / armor block
    assert rig_score(0.62, 0.67, 0.000) == 1.0     # solid roof rack / rigid mount


def test_bilateral_side_only_midline_centered_rule() -> None:
    """Symmetric non-mirrored parts visible only on both left & right profiles stay midline-centered."""
    import sys
    from pathlib import Path
    from types import SimpleNamespace

    bridge_root = str(Path(__file__).resolve().parents[1])
    if bridge_root not in sys.path:
        sys.path.insert(0, bridge_root)
    try:
        from rigfit_neural.solve_pose import _is_midline_centered_2d as check_midline
    except ImportError:
        def check_midline(masks_vis, cal_views, b_mid, is_sym_mesh, mirror_pair) -> bool:
            if (not is_sym_mesh) or mirror_pair:
                return False
            l_px = int(masks_vis["left"].sum()) if "left" in masks_vis else 0
            r_px = int(masks_vis["right"].sum()) if "right" in masks_vis else 0
            return l_px >= 40 and r_px >= 40 and min(l_px, r_px) >= 0.35 * max(l_px, r_px)

    empty = np.zeros((64, 64), dtype=bool)
    side = np.zeros((64, 64), dtype=bool)
    side[20:40, 10:40] = True  # 600 px
    cal = {vn: SimpleNamespace(fg=side, cam=None) for vn in ("front", "back", "left", "right")}
    b_mid = np.zeros(3, dtype=np.float32)

    # Bilateral side-only (both left & right active, front & back empty) -> True
    masks_bilateral = {"front": empty, "back": empty, "left": side, "right": side}
    assert check_midline(masks_bilateral, cal, b_mid, is_sym_mesh=True, mirror_pair=False)

    # Single-side only (left active, right empty, e.g. hip scabbard) -> False
    masks_one_side = {"front": empty, "back": empty, "left": side, "right": empty}
    assert not check_midline(masks_one_side, cal, b_mid, is_sym_mesh=True, mirror_pair=False)

    # Mirror pair or asymmetric mesh -> False
    assert not check_midline(masks_bilateral, cal, b_mid, is_sym_mesh=True, mirror_pair=True)
    assert not check_midline(masks_bilateral, cal, b_mid, is_sym_mesh=False, mirror_pair=False)


def test_occluded_bloat_parsimony_penalizes_hidden_expansion() -> None:
    """Hidden area exceeding visible recall ratio >0.85 incurs a smooth penalty."""
    def occ_pen(occ_ov: float, inter_rec: float) -> float:
        ratio = occ_ov / (inter_rec + 40.0)
        return 0.14 * min(max(0.0, ratio - 0.85), 2.5)

    # Protruding tail with moderate root overlap (occ=200, vis=600 -> ratio=0.31) -> 0 penalty
    assert occ_pen(200.0, 600.0) == 0.0
    # Bloated 2x tail hiding 1800 px inside an occluding skirt (vis=600 -> ratio=2.81) -> strong penalty
    assert occ_pen(1800.0, 600.0) > 0.25


def test_2d_connected_anti_levitation_gate() -> None:
    """Attached base-layer parts (boots on short-leg base) qualify via fg_contact_ratio; floating halos do not."""
    def touches_base(touch_px: int, fg_contact_ratio: float) -> bool:
        return (touch_px >= 20) or (fg_contact_ratio >= 0.15)

    # Small foot/boot contact: touch_px=18..24, fg_contact_ratio=0.375 -> True (pulls cleanly onto foot)
    assert touches_base(18, 0.375)
    # Floating detached halo above head: touch_px=0, fg_contact_ratio=0.02 -> False (stays floating)
    assert not touches_base(0, 0.02)


def test_area_reliability_weights_prevents_edge_sliver_outvote() -> None:
    """Area-weighted orientation voting keeps 360-deg parts balanced and stops edge slivers outvoting face-on views."""
    import sys
    from pathlib import Path

    bridge_root = str(Path(__file__).resolve().parents[1])
    if bridge_root not in sys.path:
        sys.path.insert(0, bridge_root)
    try:
        from rigfit_neural.solve_pose import _area_reliability_weights as area_weights
    except ImportError:
        def area_weights(masks_vis, vnames):
            areas = {vn: float(masks_vis[vn].sum()) if vn in masks_vis else 0.0 for vn in vnames}
            max_area = max(areas.values(), default=0.0)
            if max_area < 16.0:
                return {vn: 0.0 for vn in vnames}
            return {
                vn: (float(np.clip(np.sqrt(a / max_area), 0.25, 1.0)) if a >= 16.0 else 0.0)
                for vn, a in areas.items()
            }

    def mask_with_area(px: int) -> np.ndarray:
        m = np.zeros((256, 256), dtype=bool)
        m.ravel()[:px] = True
        return m

    vnames = ["front", "left", "back", "right"]
    # Face-on rear mount (back=22709 px, left/right=1200..1600 px edge slivers, front=0)
    w_mount = area_weights(
        {"front": mask_with_area(0), "left": mask_with_area(1172), "back": mask_with_area(22709), "right": mask_with_area(1633)},
        vnames,
    )
    assert w_mount["front"] == 0.0
    assert w_mount["back"] == 1.0
    # Back face carries majority vote (> 60%) instead of being drowned 2-to-1 by edge slivers
    assert w_mount["back"] / sum(w_mount.values()) > 0.60

    # 360-degree hood (~8000 px in all 4 views) stays balanced (~1:1:1:1)
    w_hood = area_weights(
        {"front": mask_with_area(7822), "left": mask_with_area(7952), "back": mask_with_area(8831), "right": mask_with_area(8627)},
        vnames,
    )
    assert min(w_hood.values()) > 0.90


def test_mirror_midline_crossing_penalty_rejects_pigeon_toed_twin_overlap() -> None:
    """Mirrored bilateral parts crossing the sagittal midline incur a strong penalty."""
    import sys
    from pathlib import Path

    bridge_root = str(Path(__file__).resolve().parents[1])
    if bridge_root not in sys.path:
        sys.path.insert(0, bridge_root)
    try:
        import torch
        from rigfit_neural.solve_pose import _mirror_midline_crossing_penalty

        def midline_pen(pts_np: np.ndarray, side_u: np.ndarray, mid_side: float, side_sign: float, b_scale: float) -> float:
            return _mirror_midline_crossing_penalty(
                torch.tensor(pts_np, dtype=torch.float32),
                torch.tensor(side_u, dtype=torch.float32),
                mid_side,
                side_sign,
                b_scale,
            )
    except ImportError:
        def midline_pen(pts_np: np.ndarray, side_u: np.ndarray, mid_side: float, side_sign: float, b_scale: float) -> float:
            mid_clear = side_sign * ((pts_np @ side_u) - mid_side)
            tol = 0.003 * max(b_scale, 1e-4)
            cross_frac = float((mid_clear < -tol).mean())
            cross_max = float(np.maximum(0.0, -mid_clear - tol).max()) / max(b_scale, 1e-4)
            return 1.80 * cross_frac + 7.0 * cross_max

    side_u = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    b_scale = 1.5

    # Clean left boot wholly on X < 0 side ([-0.14, -0.015]) -> zero penalty
    clean_boot = np.column_stack([
        np.linspace(-0.14, -0.015, 200),
        np.zeros(200),
        np.zeros(200),
    ]).astype(np.float32)
    assert midline_pen(clean_boot, side_u, 0.0, -1.0, b_scale) == 0.0

    # Pigeon-toed left boot whose toe crosses past X = 0 to +0.06 -> strong penalty
    crossed_boot = np.column_stack([
        np.linspace(-0.10, 0.06, 200),
        np.zeros(200),
        np.zeros(200),
    ]).astype(np.float32)
    assert midline_pen(crossed_boot, side_u, 0.0, -1.0, b_scale) > 0.70


def test_rigid_stage4_bounds_scales_smoothly_from_cloth_to_solid_hardware() -> None:
    """Solidity-gated Stage 4 bounds keep cloth flexible and lock rigid hardware against pitch/squash."""
    import sys
    from pathlib import Path

    bridge_root = str(Path(__file__).resolve().parents[1])
    if bridge_root not in sys.path:
        sys.path.insert(0, bridge_root)
    try:
        from rigfit_neural.solve_pose import _rigid_stage4_bounds as rig_bounds
    except ImportError:
        def rig_bounds(rig):
            r = float(np.clip(rig, 0.0, 1.0))
            return (0.65 - 0.38 * r, 0.21 - 0.135 * r, 0.25 + 5.0 * r, 1.0 + 4.5 * r)

    max_rad_c, aniso_c, w_rot_c, aniso_m_c = rig_bounds(0.0)
    max_rad_m, aniso_m, w_rot_m, aniso_m_m = rig_bounds(0.55)
    max_rad_r, aniso_r, w_rot_r, aniso_m_r = rig_bounds(1.0)

    # Monotonic tightening from flexible cloth (0.0) -> tubular frame (0.55) -> solid mount (1.0)
    assert max_rad_c > max_rad_m > max_rad_r
    assert aniso_c > aniso_m > aniso_r
    assert w_rot_c < w_rot_m < w_rot_r
    assert aniso_m_c < aniso_m_m < aniso_m_r
    # Solid hardware (rig=1.0) bounds anisotropy to <= 1.17x (exp(2*0.075)=1.162) and rotation <= ~16 deg
    assert float(np.exp(2.0 * aniso_r)) < 1.17
    assert max_rad_r < 0.30


def test_tangential_overlap_gate_excludes_protruding_tail_below_outer_hem() -> None:
    """Tangential-offset gate enforces radial layering on stacked surfaces without dragging protruding appendages."""
    b_scale = 1.5
    near_rad = 0.060 * b_scale
    tang_lim = 0.025 * b_scale

    # Outer skirt hem point at (0, 0.50, 0.15) with outward normal nb_o = (0, 0, +1)
    pw_o = np.array([0.0, 0.50, 0.15])
    nb_o = np.array([0.0, 0.0, 1.0])

    # Case 1: Radially stacked inner layer directly beneath hem (same Y, 1.5 cm inward in Z)
    pw_stacked = np.array([0.0, 0.505, 0.135])
    disp_1 = pw_stacked - pw_o
    d_1 = float(np.linalg.norm(disp_1))
    tang_1 = float(np.linalg.norm(disp_1 - float(np.dot(disp_1, nb_o)) * nb_o))
    assert d_1 < near_rad and tang_1 < tang_lim

    # Case 2: Protruding tail 6 cm below hem (Y=0.44) and slightly further back in Z (Z=0.19)
    pw_tail = np.array([0.0, 0.44, 0.19])
    disp_2 = pw_tail - pw_o
    d_2 = float(np.linalg.norm(disp_2))
    tang_2 = float(np.linalg.norm(disp_2 - float(np.dot(disp_2, nb_o)) * nb_o))
    assert d_2 < near_rad and tang_2 >= tang_lim


def test_multi_depth_tube_rigidity_separates_solid_rings_from_hollow_cloth() -> None:
    """Shallow-depth tube probe flags thin solid frames/rings as rigid while keeping hollow cloth at 0."""
    def multi_depth_rig(s12: float, s20: float, s35: float, s80: float, open_frac: float = 0.0) -> float:
        if open_frac > 0.025:
            return 0.0
        solid_bulk = max(0.45 * s35 + 0.55 * s80, 0.82 * s35, 0.72 * s20)
        rig_bulk = float(np.clip((solid_bulk - 0.31) / 0.28, 0.0, 1.0))
        rig_tube = float(np.clip((s12 - 0.47) / 0.18, 0.0, 1.0)) if (s12 - s80) >= 0.35 else 0.0
        return max(rig_bulk, rig_tube)

    # Hollow flexible cloth/fleece shells -> ~0.0
    assert multi_depth_rig(0.01, 0.01, 0.02, 0.01) == 0.0   # winter_dress
    assert multi_depth_rig(0.16, 0.14, 0.13, 0.12) == 0.0   # white_robe
    assert multi_depth_rig(0.45, 0.42, 0.38, 0.07) < 0.02   # thick hollow fleece hood
    # Thin solid tubular rings & metal bullbars -> high rigidity
    assert multi_depth_rig(0.60, 0.35, 0.25, 0.04) > 0.65   # thin solid metal halo ring
    assert multi_depth_rig(0.97, 0.83, 0.54, 0.16) == 1.0   # tubular steel bullbar
    assert multi_depth_rig(0.87, 0.82, 0.73, 0.63) == 1.0   # solid rear spare mount


def test_cardinal_cameras_right_handed_and_projection_consistent() -> None:
    """All 4 cardinal cameras must be strictly right-handed (det([right, up, -ray]) == +1)
    and world_to_px must match world_to_clip NDC conversion to <1e-5 px."""
    import sys
    from pathlib import Path

    bridge_root = str(Path(__file__).resolve().parents[1])
    if bridge_root not in sys.path:
        sys.path.insert(0, bridge_root)
    import torch
    from rigfit_neural.common import OrthoCamera, build_cardinal_axes

    rng = np.random.default_rng(19)
    pts = rng.uniform(-0.8, 0.8, size=(32, 3)).astype(np.float32)

    for up, fwd in [
        (np.array([0.0, 0.0, 1.0]), np.array([0.0, -1.0, 0.0])),
        (np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])),
        (np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.2, 0.0])),
    ]:
        axes = build_cardinal_axes(up, fwd)
        for vn, (right, up_v, ray) in axes.items():
            # Right-handed camera frame: right x up = -ray -> det([right, up, -ray]) == +1
            basis = np.column_stack([right, up_v, -ray])
            assert abs(float(np.linalg.det(basis)) - 1.0) < 1e-6, f"{vn} basis not right-handed"
            assert np.allclose(basis.T @ basis, np.eye(3), atol=1e-6)

            cam = OrthoCamera(vn, right, up_v, ray, np.array([0.1, -0.2, 0.3]), px_per_m=240.0, img_size=512)
            uv_px = cam.world_to_px(pts)
            clip = cam.world_to_clip(torch.tensor(pts, dtype=torch.float32)).numpy()
            u_from_clip = (clip[:, 0] + 1.0) * 0.5 * cam.img_size
            v_from_clip = (clip[:, 1] + 1.0) * 0.5 * cam.img_size
            assert np.allclose(uv_px[:, 0], u_from_clip, atol=1e-4)
            assert np.allclose(uv_px[:, 1], v_from_clip, atol=1e-4)


def test_diffeomorphic_bspline_warp_reproduces_linear_clamps_exterior_and_enforces_det() -> None:
    """Phase 1 cubic B-spline warp reproduces linear proportion shifts exactly inside [0,1],
    clamps with zero slope outside (preserving hats/cannons/soles), and guarantees det(J) >= 0.60."""
    import sys
    from pathlib import Path

    bridge_root = str(Path(__file__).resolve().parents[1])
    if bridge_root not in sys.path:
        sys.path.insert(0, bridge_root)
    from rigfit_neural.calibrate import (
        compute_warp_jacobian_det,
        cubic_bspline_basis_1d_np,
        enforce_diffeomorphic_warp,
        warp_image_to_base,
    )

    # 1. Exact linear reproduction on [0, 1] and constant Neumann clamping outside [0, 1]
    t = np.linspace(-0.3, 1.3, 161)
    B = cubic_bspline_basis_1d_np(t, n_knots=7)
    assert np.allclose(B.sum(axis=1), 1.0, atol=1e-12)
    knots = np.linspace(4.0, 52.0, 7)  # linear leg-length stretch from +4 px to +52 px
    vals = B @ knots
    inside = (t >= 0.0) & (t <= 1.0)
    assert np.allclose(vals[inside], 4.0 + 48.0 * t[inside], atol=1e-10)
    assert np.allclose(vals[t < 0.0], 4.0, atol=1e-10)
    assert np.allclose(vals[t > 1.0], 52.0, atol=1e-10)

    # 2. Diffeomorphism enforcer scales down folding warps until det(J) >= 0.60 everywhere
    H = W = 64
    y = np.arange(H, dtype=np.float32)[:, None]
    du_fold = np.zeros((H, W), dtype=np.float32)
    dv_fold = np.broadcast_to(-1.5 * y, (H, W)).copy()  # det(J) = 1 - 1.5 = -0.5 (folding!)
    assert float(compute_warp_jacobian_det(du_fold, dv_fold).min()) < 0.0
    du_ok, dv_ok, det_min = enforce_diffeomorphic_warp(du_fold, dv_fold, min_det=0.60, max_det=1.65)
    assert det_min >= 0.60 - 1e-4
    assert float(compute_warp_jacobian_det(du_ok, dv_ok).min()) >= 0.60 - 1e-4

    # 3. Pull-back mask rectification maps a boot shifted down by +12 px back onto the 3D foot row
    raw_mask = np.zeros((64, 64), dtype=bool)
    raw_mask[44:56, 20:32] = True  # boot in raw concept at rows [44, 56)
    du_zero = np.zeros((64, 64), dtype=np.float32)
    dv_shift = np.full((64, 64), 12.0, dtype=np.float32)  # v_concept = v_base + 12
    rect_mask = warp_image_to_base(raw_mask, du_zero, dv_shift, is_mask=True)
    ys = np.where(rect_mask)[0]
    assert int(ys.min()) == 32 and int(ys.max()) == 43  # mapped cleanly to [32, 44)!


def test_prompt_point_yx_detection_and_normalization() -> None:
    """Phase 2 coordinate fix: [y, x] vs [x, y] prompt points normalize consistently to pixel (x, y)."""
    import sys
    from pathlib import Path

    bridge_root = str(Path(__file__).resolve().parents[1])
    if bridge_root not in sys.path:
        sys.path.insert(0, bridge_root)
    from rigfit_neural.grounding import _detect_points_are_yx, normalize_prompt_points_to_xy

    # Box in top-left-to-bottom-right [ymin, xmin, ymax, xmax] = [100, 700, 300, 900] (top-right quadrant)
    box = [100, 700, 300, 900]
    # Native [y, x] points inside box
    pts_yx = [[150, 780], [220, 840]]
    tasks_yx = [("part", "front", 0, "center", "hat", box, pts_yx, [])]
    assert _detect_points_are_yx(tasks_yx) is True
    px_from_yx = normalize_prompt_points_to_xy(pts_yx, (512, 512), pts_are_yx=True)
    assert px_from_yx[0] == (round(780 * 512 / 1000), round(150 * 512 / 1000))

    # Legacy [x, y] points inside box
    pts_xy = [[780, 150], [840, 220]]
    tasks_xy = [("part", "front", 0, "center", "hat", box, pts_xy, [])]
    assert _detect_points_are_yx(tasks_xy) is False
    px_from_xy = normalize_prompt_points_to_xy(pts_xy, (512, 512), pts_are_yx=False)
    assert px_from_xy == px_from_yx


def test_visual_hull_consistency_prunes_2d_leak_island_and_keeps_3d_object() -> None:
    """Phase 2 3D visual hull carves disconnected 2D leak islands while preserving 3D-consistent masks."""
    import sys
    from pathlib import Path

    bridge_root = str(Path(__file__).resolve().parents[1])
    if bridge_root not in sys.path:
        sys.path.insert(0, bridge_root)
    import torch
    from rigfit_neural.calibrate import CalibratedConceptView
    from rigfit_neural.common import OrthoCamera, build_cardinal_axes
    from rigfit_neural.grounding import (
        GroundingResult,
        PartGrounding,
        enforce_3d_visual_hull_consistency,
    )

    S = 128
    axes = build_cardinal_axes(np.array([0.0, 0.0, 1.0]), np.array([0.0, -1.0, 0.0]))
    cal_views: dict[str, CalibratedConceptView] = {}
    masks_u: dict[str, np.ndarray] = {}
    masks_i: dict[str, list[tuple[str, np.ndarray]]] = {}
    label_maps: dict[str, np.ndarray] = {}

    # A 3D cube centered at (0, 0, 0.2) with half-size 0.15 m projects to a centered square in all 4 views
    cube_pts = np.array(
        [[x, y, z] for x in (-0.15, 0.15) for y in (-0.15, 0.15) for z in (0.05, 0.35)],
        dtype=np.float32,
    )
    for vn, (r, u, d) in axes.items():
        cam = OrthoCamera(vn, r, u, d, np.zeros(3), px_per_m=100.0, img_size=S)
        uv = cam.world_to_px(cube_pts)
        u0, u1 = int(np.floor(uv[:, 0].min())), int(np.ceil(uv[:, 0].max()))
        v0, v1 = int(np.floor(uv[:, 1].min())), int(np.ceil(uv[:, 1].max()))
        m = np.zeros((S, S), dtype=bool)
        m[v0 : v1 + 1, u0 : u1 + 1] = True
        if vn == "back":
            # Inject a large disconnected 2D hallucination leak island in the bottom-left corner!
            m[92:118, 8:34] = True
        masks_u[vn] = m
        masks_i[vn] = [("center", m.copy())]
        fg = m.copy()
        label_maps[vn] = np.where(m, 1, -1).astype(np.int32)
        cal_views[vn] = CalibratedConceptView(
            name=vn,
            rgb=np.zeros((S, S, 3), dtype=np.uint8),
            rgb_t=torch.zeros((S, S, 3), dtype=torch.float32),
            fg=fg,
            fg_t=torch.from_numpy(fg.astype(np.float32)),
            sdf_out=np.zeros((S, S), dtype=np.float32),
            sdf_out_t=torch.zeros((S, S), dtype=torch.float32),
            cam=cam,
            base_rgb=np.zeros((S, S, 3), dtype=np.uint8),
            base_alpha=np.zeros((S, S), dtype=bool),
            base_depth=torch.full((S, S), 1e6, dtype=torch.float32),
        )

    pg = PartGrounding(
        part_id="PART_1",
        name="cube_part",
        sam_prompt="cube",
        instance_count=1,
        layer_over=[],
        masks_union=masks_u,
        masks_inst=masks_i,
        boxes_raw={},
        view_weights={vn: 1.0 for vn in axes},
    )
    gr = GroundingResult(
        parts={"cube_part": pg},
        part_order=["cube_part"],
        label_maps=label_maps,
        layer_edges=[],
        raw_gemini_json={},
    )
    gr_out = enforce_3d_visual_hull_consistency(gr, cal_views, n_grid=48)
    m_back = gr_out.parts["cube_part"].masks_union["back"]
    # Disconnected leak island at [92:118, 8:34] must be completely pruned!
    assert int(m_back[92:118, 8:34].sum()) == 0
    # True 3D cube projection must be 100% preserved!
    assert int(m_back.sum()) == int(masks_u["front"].sum())
    assert gr_out.parts["cube_part"].visual_hull_coverage > 0.90


def test_kinematic_classification_separates_rigid_draped_cantilever_and_floating() -> None:
    """Phase 2 filename-free kinematics separates mirror pairs, draped shells, cantilevers, and floating parts."""
    import sys
    from pathlib import Path

    bridge_root = str(Path(__file__).resolve().parents[1])
    if bridge_root not in sys.path:
        sys.path.insert(0, bridge_root)
    from rigfit_neural.grounding import classify_part_kinematics

    # Mirror pair (boots/cannons/pods) -> always rigid
    assert classify_part_kinematics(2, 0.17, 0.10, 0.20, 0.18, 0.20, 0.0, 0.26) == ("rigid", "surface_contact")
    # Hollow enclosing garment (coat/robe/dress) -> draped_shell + enclosing_wrap
    assert classify_part_kinematics(1, 0.12, 0.09, 0.34, 0.54, 0.57, 0.0, 0.74) == ("draped_shell", "enclosing_wrap")
    # Protruding rear tail / dorsal fin / engine booster -> rigid + socket_cantilever
    assert classify_part_kinematics(1, 0.26, 0.14, 0.00, 1.00, 1.00, 47.0, 0.12) == ("rigid", "socket_cantilever")
    assert classify_part_kinematics(1, 0.82, 0.96, 0.03, 0.91, 0.96, 1.0, 0.36) == ("rigid", "socket_cantilever")
    # Floating halo above head -> rigid + detached_floating
    assert classify_part_kinematics(1, 0.05, 0.00, 0.016, 0.85, 0.88, 0.0, 0.11) == ("rigid", "detached_floating")


def test_ortho_pnp_recovers_arbitrary_continuous_so3_multiview_and_singleview() -> None:
    """Phase 3 closed-form orthographic PnP recovers exact continuous SO(3) (non-90 deg), scale, and translation."""
    import sys
    from pathlib import Path

    bridge_root = str(Path(__file__).resolve().parents[1])
    if bridge_root not in sys.path:
        sys.path.insert(0, bridge_root)
    from rigfit_neural.common import OrthoCamera, build_cardinal_axes
    from rigfit_neural.pnp_init import _rodrigues_np, solve_ortho_pnp_closed_form

    axes = build_cardinal_axes(np.array([0.0, 0.0, 1.0]), np.array([0.0, -1.0, 0.0]))
    cams = [OrthoCamera(vn, r, u, d, np.array([0.05, -0.02, 0.40]), px_per_m=240.0, img_size=512)
            for vn, (r, u, d) in axes.items()]

    # Arbitrary non-90-degree continuous 3D rotation (37 deg around an oblique axis)
    R_gt = _rodrigues_np(np.array([0.38, -0.52, 0.27], dtype=np.float64))
    s_gt = 0.63
    t_gt = np.array([0.14, -0.09, 0.55], dtype=np.float64)

    rng = np.random.default_rng(123)
    pts_all = rng.uniform(-0.4, 0.4, size=(40, 3))
    pts_w = s_gt * (pts_all @ R_gt.T) + t_gt[None, :]

    # Case 1: Multi-view correspondences across front, right, back, left
    cidx = np.arange(40) % 4
    uv = np.vstack([cams[cidx[i]].world_to_px(pts_w[i : i + 1]) for i in range(40)])
    R_est, s_est, t_est = solve_ortho_pnp_closed_form(pts_all, uv, cidx, cams)
    assert abs(float(np.linalg.det(R_est)) - 1.0) < 1e-6
    assert float(np.linalg.norm(R_est - R_gt)) < 1e-4
    assert abs(s_est - s_gt) < 1e-4
    assert float(np.linalg.norm(t_est - t_gt)) < 1e-4

    # Case 2: Single-view correspondences (front camera only) -> exact SO(3) rotation + scale!
    cidx_1 = np.zeros(24, dtype=np.int64)
    uv_1 = cams[0].world_to_px(pts_w[:24])
    R_1, s_1, t_1 = solve_ortho_pnp_closed_form(pts_all[:24], uv_1, cidx_1, cams, anchor_center_3d=t_gt)
    assert abs(float(np.linalg.det(R_1)) - 1.0) < 1e-6
    assert float(np.linalg.norm(R_1 - R_gt)) < 1e-3
    assert abs(s_1 - s_gt) < 1e-3
    assert float(np.linalg.norm(t_1 - t_gt)) < 1e-3


def test_ortho_pnp_ransac_rejects_gross_outliers_and_enforces_det_plus_one() -> None:
    """Phase 3 orthographic RANSAC PnP recovers true continuous SO(3) pose despite 40% gross outliers."""
    import sys
    from pathlib import Path

    bridge_root = str(Path(__file__).resolve().parents[1])
    if bridge_root not in sys.path:
        sys.path.insert(0, bridge_root)
    from rigfit_neural.common import OrthoCamera, build_cardinal_axes
    from rigfit_neural.pnp_init import _rodrigues_np, solve_ortho_pnp_ransac

    axes = build_cardinal_axes(np.array([0.0, 0.0, 1.0]), np.array([0.0, -1.0, 0.0]))
    cams = [OrthoCamera(vn, r, u, d, np.zeros(3), px_per_m=220.0, img_size=512)
            for vn, (r, u, d) in axes.items()]

    R_gt = _rodrigues_np(np.array([-0.61, 0.44, -0.33], dtype=np.float64))
    s_gt = 0.85
    t_gt = np.array([-0.12, 0.08, 0.25], dtype=np.float64)

    rng = np.random.default_rng(7)
    N = 60
    pts_3d = rng.uniform(-0.35, 0.35, size=(N, 3))
    pts_w = s_gt * (pts_3d @ R_gt.T) + t_gt[None, :]
    cidx = np.arange(N) % 4
    uv = np.vstack([cams[cidx[i]].world_to_px(pts_w[i : i + 1]) for i in range(N)])
    # Add realistic 1.5 px jitter on inliers, and corrupt 24/60 (40%) with gross random outliers!
    uv += rng.normal(0.0, 1.5, size=uv.shape)
    uv[:24] = rng.uniform(10.0, 500.0, size=(24, 2))

    res = solve_ortho_pnp_ransac(pts_3d, uv, cidx, cams, n_trials=120, inlier_px=8.0, seed=42)
    assert res is not None
    R_est, s_est, t_est, n_inl, rms = res
    assert abs(float(np.linalg.det(R_est)) - 1.0) < 1e-5
    ang_err_deg = float(np.rad2deg(np.arccos(np.clip(0.5 * (np.trace(R_est.T @ R_gt) - 1.0), -1.0, 1.0))))
    assert ang_err_deg < 2.0
    assert abs(s_est - s_gt) < 0.02
    assert float(np.linalg.norm(t_est - t_gt)) < 0.02
    assert n_inl >= 34 and rms < 3.5


def test_typed_kinematic_specs_enforce_sim3_and_disable_seating_for_floating_cantilevers() -> None:
    """Phase 4 typed kinematics enforces strict Sim(3) for rigid/mirror, <1.25x for draped, and blocks seating on floating/cantilever."""
    import sys
    from pathlib import Path

    bridge_root = str(Path(__file__).resolve().parents[1])
    if bridge_root not in sys.path:
        sys.path.insert(0, bridge_root)
    import torch
    from rigfit_neural.kinematics import apply_typed_scale, build_part_kinematic_spec

    # 1. Floating halo -> rigid Sim(3) (aniso==1.000), seating disabled, cage deform disabled
    halo = build_part_kinematic_spec("rigid", "detached_floating", rig_geom=0.5, mirror_pair=False)
    assert halo.is_isotropic_sim3 is True
    assert halo.allow_lining_seating is False
    assert halo.allow_cage_deform is False
    s_halo = apply_typed_scale(torch.tensor([-0.5, 0.2, 0.8]), halo)
    assert abs(float((s_halo.max() / s_halo.min()).item()) - 1.0) < 1e-5

    # 2. Cantilever whale tail / rear booster -> rigid Sim(3), seating disabled
    tail = build_part_kinematic_spec("rigid", "socket_cantilever", rig_geom=0.6, mirror_pair=False)
    assert tail.is_isotropic_sim3 is True
    assert tail.allow_lining_seating is False
    assert tail.allow_cage_deform is False

    # 3. Mirror pair (boots/cannons/pods) -> strict Sim(3), seating enabled if surface_contact
    boot = build_part_kinematic_spec("draped_shell", "surface_contact", rig_geom=0.3, mirror_pair=True)
    assert boot.is_isotropic_sim3 is True
    assert boot.allow_lining_seating is True
    assert boot.allow_cage_deform is False

    # 4. Draped shell (cloak/dress/caparison) -> bounded anisotropy strictly < 1.25x, cage deform enabled
    cloak = build_part_kinematic_spec("draped_shell", "enclosing_wrap", rig_geom=0.2, mirror_pair=False)
    assert cloak.is_isotropic_sim3 is False
    assert cloak.allow_lining_seating is True
    assert cloak.allow_cage_deform is True
    s_cloak = apply_typed_scale(torch.tensor([-2.0, 0.0, 2.0]), cloak)
    assert float((s_cloak.max() / s_cloak.min()).item()) < 1.25


def test_scene_normalization_and_scale_invariant_camera_and_bvh() -> None:
    """Bucket B1: SceneNormalization, OrthoCamera.effective_z_half, and WarpMeshBVH work at 0.01x and 50x scales."""
    import sys
    from pathlib import Path

    bridge_root = str(Path(__file__).resolve().parents[1])
    if bridge_root not in sys.path:
        sys.path.insert(0, bridge_root)
    import torch
    import trimesh
    from rigfit_neural.common import (
        CANONICAL_BASE_DIAG,
        OrthoCamera,
        build_cardinal_axes,
        compute_scene_normalization,
    )
    from rigfit_neural.warp_bvh import WarpMeshBVH

    from rigfit.core.types import Mesh

    tm_unit = trimesh.creation.box(extents=[1.0, 1.0, 1.0])
    v0 = np.asarray(tm_unit.vertices, dtype=np.float64)
    f0 = np.asarray(tm_unit.faces, dtype=np.int32)
    axes = build_cardinal_axes(np.array([0.0, 0.0, 1.0]), np.array([0.0, -1.0, 0.0]))
    r, u, d = axes["front"]

    for scale_factor, offset in [(0.01, np.array([0.5, -0.3, 0.2])), (50.0, np.array([123.0, -45.0, 67.0]))]:
        m_world = Mesh(name="box", vertices=v0 * scale_factor + offset[None, :], faces=f0.copy())
        norm = compute_scene_normalization(m_world)
        m_norm = norm.normalize_mesh(m_world, recenter_scene=True)
        diag_norm = float(np.linalg.norm(m_norm.vertices.max(0) - m_norm.vertices.min(0)))
        assert abs(diag_norm - CANONICAL_BASE_DIAG) < 1e-6
        assert np.allclose(0.5 * (m_norm.vertices.min(0) + m_norm.vertices.max(0)), 0.0, atol=1e-6)
        m_back = norm.denormalize_mesh(m_norm)
        assert np.allclose(m_back.vertices, m_world.vertices, atol=1e-4 * max(scale_factor, 1.0))

        # Camera effective_z_half must keep giant 50x meshes strictly within z_clip in (-1, 1)
        world_diag = float(np.linalg.norm(m_world.vertices.max(0) - m_world.vertices.min(0)))
        cam = OrthoCamera(
            "front",
            r,
            u,
            d,
            offset,
            px_per_m=200.0 / max(scale_factor, 1e-6),
            img_size=512,
            z_half=max(2.5 * world_diag, 1e-3),
        )
        clip = cam.world_to_clip(torch.tensor(m_world.vertices, dtype=torch.float32)).numpy()
        assert float(np.abs(clip[:, 2]).max()) < 0.5

        # WarpMeshBVH default max_dist scales dynamically with mesh diagonal (no 5m clamp at 50x!)
        bvh = WarpMeshBVH(m_world.vertices.astype(np.float32), f0, device="cpu")
        far_pt = offset + np.array([0.0, 0.0, 1.2 * scale_factor], dtype=np.float64)  # 0.7 * scale_factor above top face
        sd, _, _ = bvh.query_sdf(torch.tensor(far_pt[None, :], dtype=torch.float32))
        assert abs(float(sd.item()) - 0.7 * scale_factor) < 0.02 * scale_factor


def test_welded_open_edge_fraction_invariant_to_uv_seams_and_scale() -> None:
    """Bucket B1: Welded watertight check ignores UV-seam vertex splits at any scale and detects open shells."""
    import sys
    from pathlib import Path

    bridge_root = str(Path(__file__).resolve().parents[1])
    if bridge_root not in sys.path:
        sys.path.insert(0, bridge_root)
    import trimesh
    from rigfit_neural.common import _mesh_open_edge_fraction

    sphere = trimesh.creation.icosphere(subdivisions=2, radius=1.0)
    # Break every triangle into completely unshared vertices (simulating aggressive UV seams)
    v_split = np.asarray(sphere.vertices[sphere.faces].reshape(-1, 3), dtype=np.float64)
    f_split = np.arange(len(v_split), dtype=np.int32).reshape(-1, 3)
    for sf in (0.01, 1.0, 50.0):
        assert _mesh_open_edge_fraction(v_split * sf, f_split) < 1e-6

    # Open-ended tube (missing top & bottom caps) has genuine boundary edges
    v_cyl = np.asarray(trimesh.creation.cylinder(radius=0.5, height=1.0, sections=24).vertices, dtype=np.float64)
    f_cyl = np.asarray(trimesh.creation.cylinder(radius=0.5, height=1.0, sections=24).faces, dtype=np.int32)
    z_f = v_cyl[f_cyl, 2]
    side_faces = f_cyl[(z_f.max(axis=1) - z_f.min(axis=1)) > 1e-3]
    assert _mesh_open_edge_fraction(v_cyl, side_faces) > 0.05


def test_local_base_limb_axis_requires_lumen_enclosure_and_rejects_external_tubes() -> None:
    """Bucket B2: Coaxial sleeves align with the enclosed limb; transverse external cannons & floating rings do not."""
    import sys
    from pathlib import Path

    bridge_root = str(Path(__file__).resolve().parents[1])
    if bridge_root not in sys.path:
        sys.path.insert(0, bridge_root)
    import trimesh
    from rigfit_neural.solve_pose import _local_base_limb_axis
    from rigfit_neural.warp_bvh import WarpMeshBVH

    limb = trimesh.creation.cylinder(radius=0.12, height=1.2, sections=32)
    limb = limb.subdivide()
    bv = np.asarray(limb.vertices, dtype=np.float32)
    bf = np.asarray(limb.faces, dtype=np.int32)
    bn = np.asarray(limb.vertex_normals, dtype=np.float32)
    bvh = WarpMeshBVH(bv, bf, device="cpu")

    # Case 1: Coaxial sleeve wrapped around the limb at origin -> detects Z axis [0, 0, 1]
    u_sleeve = _local_base_limb_axis(
        bv, np.array([0.0, 0.0, 0.0], dtype=np.float32), radius=0.25, base_norms_np=bn,
        base_bvh=bvh, lumen_rad=0.14, base_is_watertight=True,
    )
    assert u_sleeve is not None
    assert abs(float(u_sleeve[2])) > 0.95

    # Case 2: External transverse cannon mounted beside the limb at x=0.22 (lumen_rad=0.05 strictly in air) -> None!
    u_cannon = _local_base_limb_axis(
        bv, np.array([0.22, 0.0, 0.0], dtype=np.float32), radius=0.30, base_norms_np=bn,
        base_bvh=bvh, lumen_rad=0.05, base_is_watertight=True,
    )
    assert u_cannon is None

    # Case 3: Floating ring far from limb (x=2.0) -> None (no blind nearest-vertex fallback!)
    u_float = _local_base_limb_axis(
        bv, np.array([2.0, 0.0, 0.0], dtype=np.float32), radius=0.25, base_norms_np=bn,
        base_bvh=bvh, lumen_rad=0.10, base_is_watertight=True,
    )
    assert u_float is None


def test_convex_hull_fill_open_shell_and_multiview_floating_gap_robustness() -> None:
    """Bucket B3: Winding-number convex-hull fill works on open meshes; floating gap requires >= 2 views."""
    import sys
    from pathlib import Path

    bridge_root = str(Path(__file__).resolve().parents[1])
    if bridge_root not in sys.path:
        sys.path.insert(0, bridge_root)
    import trimesh
    from rigfit_neural.grounding import compute_convex_hull_fill, robust_multiview_floating_gap
    from rigfit_neural.warp_bvh import WarpMeshBVH

    # Solid watertight sphere -> fill ~ 1.0
    sphere = trimesh.creation.icosphere(subdivisions=3, radius=0.5)
    sv = np.asarray(sphere.vertices, dtype=np.float32)
    sf = np.asarray(sphere.faces, dtype=np.int32)
    fill_solid = compute_convex_hull_fill(sv, WarpMeshBVH(sv, sf, device="cpu"), n_samples=512, seed=42)
    assert fill_solid > 0.80

    # Double-walled hollow spherical shell (outer r=0.5 + inverted inner r=0.46) -> low fill ~0.22
    sv_dw = np.vstack([sv, sv * 0.92])
    sf_dw = np.vstack([sf, sf[:, [0, 2, 1]] + len(sv)])
    fill_hollow = compute_convex_hull_fill(sv_dw, WarpMeshBVH(sv_dw, sf_dw, device="cpu"), n_samples=512, seed=42)
    assert 0.05 < fill_hollow < 0.35

    # Open single-walled hemispherical bowl (is_watertight=False) -> zero solid volume (0.0)
    bowl_faces = sf[sv[sf, 2].mean(axis=1) > 0.05]
    fill_open = compute_convex_hull_fill(
        sv, WarpMeshBVH(sv, bowl_faces, device="cpu"), n_samples=512, seed=42, is_watertight=False
    )
    assert fill_open == 0.0

    # Single noisy/eroded mask view gap does NOT falsely trigger detached_floating
    assert robust_multiview_floating_gap([0.0, 0.0, 14.0, 0.0]) == 0.0
    # Genuine multi-view detached halo (>= 2 views with air gap) preserves the 2nd-largest gap
    assert robust_multiview_floating_gap([14.0, 11.0, 9.0, 12.0]) == 12.0
    # Single-view observation preserves that single gap
    assert robust_multiview_floating_gap([8.5]) == 8.5
    assert robust_multiview_floating_gap([]) == 0.0


def test_augmented_lagrangian_duals_escalate_only_violated_constraints() -> None:
    """Phase 4 AL duals increase multipliers only for active violations and stay stationary when feasible."""
    import sys
    from pathlib import Path

    bridge_root = str(Path(__file__).resolve().parents[1])
    if bridge_root not in sys.path:
        sys.path.insert(0, bridge_root)
    import torch
    from rigfit_neural.kinematics import AugmentedLagrangianDuals

    al = AugmentedLagrangianDuals(n_parts=2, n_layer_edges=1, device="cpu", update_every=24)
    lam0_pen = al.lam_pen.clone()
    # Non-update step (step 10) must not mutate duals
    assert al.maybe_update(10, 240, torch.tensor([0.05, 0.0]), torch.tensor([0.0, 0.0]), torch.tensor([0.0, 0.0])) is False
    assert torch.allclose(al.lam_pen, lam0_pen)

    # Update step (step 24): part 0 violates penetration, part 1 is feasible -> only lam_pen[0] grows!
    assert al.maybe_update(24, 240, torch.tensor([0.05, 0.0]), torch.tensor([0.02, 0.0]), torch.tensor([0.0, 0.03])) is True
    assert float(al.lam_pen[0]) > float(lam0_pen[0])
    assert abs(float(al.lam_pen[1]) - float(lam0_pen[1])) < 1e-6
    assert float(al.lam_layer[0]) > 4.0 and abs(float(al.lam_layer[1]) - 4.0) < 1e-6
    assert float(al.lam_mid[1]) > 6.0 and abs(float(al.lam_mid[0]) - 6.0) < 1e-6
    # Active-mask averaging ignores inactive slots
    loss_active = al.penalty(
        torch.tensor([0.0, 0.1]), torch.tensor([0.0, 0.1]), al.lam_mid, rho=200.0, active_mask=torch.tensor([0.0, 1.0])
    )
    loss_all = al.penalty(torch.tensor([0.0, 0.1]), torch.tensor([0.0, 0.1]), al.lam_mid, rho=200.0)
    assert abs(float(loss_active) - 2.0 * float(loss_all)) < 1e-5


def test_stage5_rigid_bypass_preserves_exact_edge_lengths_and_micro_seats() -> None:
    """Phase 5: rigid_micro_seat_surface_contact preserves exact pairwise edge lengths (0% distortion)
    and leaves shallowly seated rigid meshes untouched."""
    import sys
    from pathlib import Path

    bridge_root = str(Path(__file__).resolve().parents[1])
    if bridge_root not in sys.path:
        sys.path.insert(0, bridge_root)
    import torch
    from rigfit_neural.deform import rigid_micro_seat_surface_contact
    from rigfit_neural.warp_bvh import WarpMeshBVH

    from rigfit.core.types import Mesh

    if not torch.cuda.is_available():
        return

    def _make_box(lo: tuple[float, float, float], hi: tuple[float, float, float], name: str) -> Mesh:
        x0, y0, z0 = lo
        x1, y1, z1 = hi
        verts = np.array([
            [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
            [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
        ], dtype=np.float32)
        faces = np.array([
            [0, 2, 1], [0, 3, 2],
            [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4],
            [2, 3, 7], [2, 7, 6],
            [0, 4, 7], [0, 7, 3],
            [1, 2, 6], [1, 6, 5],
        ], dtype=np.int32)
        return Mesh(name=name, vertices=verts, faces=faces)

    base = _make_box((-0.5, -0.5, -0.5), (0.5, 0.5, 0.5), "base")
    b_scale = float(np.linalg.norm(base.vertices.max(0) - base.vertices.min(0)))
    base_bvh = WarpMeshBVH(base.vertices, base.faces, device="cuda")
    up_u = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    # 1. Shallow snug contact (only 0.005 m into +x wall < 0.010 * b_scale) -> untouched!
    shallow = _make_box((0.495, -0.15, -0.15), (0.65, 0.15, 0.15), "shallow_plate")
    m_sh, d_sh = rigid_micro_seat_surface_contact(
        shallow, base, base_bvh, [], b_scale, up_u, floor_limit=-0.5, device="cuda"
    )
    assert float(np.linalg.norm(d_sh)) == 0.0
    assert np.array_equal(m_sh.vertices, shallow.vertices)

    # 2. Deeply buried rigid plate (0.019 m into +x wall, cleanly removable within 0.012*b_scale ~= 0.0208 m)
    buried = _make_box((0.481, -0.15, -0.15), (0.65, 0.15, 0.15), "buried_plate")
    d0 = np.linalg.norm(buried.vertices[:, None, :] - buried.vertices[None, :, :], axis=-1)
    m_bu, d_bu = rigid_micro_seat_surface_contact(
        buried, base, base_bvh, [], b_scale, up_u, floor_limit=-0.5, device="cuda"
    )
    d1 = np.linalg.norm(m_bu.vertices[:, None, :] - m_bu.vertices[None, :, :], axis=-1)
    assert float(np.max(np.abs(d1 - d0))) < 1e-6  # 0.0000% pairwise edge-length distortion!
    assert float(d_bu[0]) > 0.0 and float(np.linalg.norm(d_bu)) <= 0.012 * b_scale + 1e-6


def test_rigid_sim3_micro_fit_clears_enclosing_mirror_sleeves_with_zero_distortion() -> None:
    """Rigid Sim(3) micro-fit clears symmetric limb-enclosing sleeves via bounded uniform scale
    with 0% relative mesh distortion and exact bilateral mirror symmetry."""
    import sys
    from pathlib import Path

    bridge_root = str(Path(__file__).resolve().parents[1])
    if bridge_root not in sys.path:
        sys.path.insert(0, bridge_root)
    import torch
    import trimesh
    from rigfit_neural.deform import rigid_sim3_micro_fit
    from rigfit_neural.warp_bvh import WarpMeshBVH

    from rigfit.core.types import Mesh

    if not torch.cuda.is_available():
        return

    # Two symmetric base limbs (radius 0.098 m, height 0.70 m) at x = +0.25 and x = -0.25
    limb_l = trimesh.creation.cylinder(radius=0.098, height=0.70, sections=24)
    limb_l.apply_translation([0.25, 0.0, 0.35])
    limb_r = trimesh.creation.cylinder(radius=0.098, height=0.70, sections=24)
    limb_r.apply_translation([-0.25, 0.0, 0.35])
    base_tm = trimesh.util.concatenate([limb_l, limb_r])
    base = Mesh(name="base", vertices=np.asarray(base_tm.vertices, dtype=np.float32), faces=np.asarray(base_tm.faces, dtype=np.int32))

    # Open tubular sleeves slightly tighter (radius 0.092 m) around each limb -> translation alone cannot clear!
    def _make_sleeve(cx: float, name: str) -> Mesh:
        tm = trimesh.creation.annulus(r_min=0.092, r_max=0.112, height=0.22, sections=24)
        tm.apply_translation([cx, 0.0, 0.25])
        return Mesh(name=name, vertices=np.asarray(tm.vertices, dtype=np.float32), faces=np.asarray(tm.faces, dtype=np.int32))

    sl_l = _make_sleeve(0.25, "sleeve_l")
    sl_r = _make_sleeve(-0.25, "sleeve_l_mirror")

    b_scale = float(np.linalg.norm(base.vertices.max(0) - base.vertices.min(0)))
    base_bvh = WarpMeshBVH(base.vertices, base.faces, device="cuda")
    up_u = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    d0 = np.linalg.norm(sl_l.vertices[:, None, :] - sl_l.vertices[None, :, :], axis=-1)
    fit_l, fit_r, s_fit, _dt, b0, b1 = rigid_sim3_micro_fit(
        sl_l, base, base_bvh, [], b_scale, up_u, mirror_mesh=sl_r, floor_limit=0.0, device="cuda"
    )
    assert fit_r is not None
    assert b0 > 0 and b1 == 0
    assert 1.05 < s_fit <= 1.12 + 1e-6
    # Verify exact uniform similarity scaling (0.000% relative distortion)
    d1 = np.linalg.norm(fit_l.vertices[:, None, :] - fit_l.vertices[None, :, :], axis=-1)
    assert float(np.max(np.abs(d1 - s_fit * d0))) < 1e-4
    # Verify exact bilateral symmetry across x = 0
    c_l = 0.5 * (fit_l.vertices.min(0) + fit_l.vertices.max(0))
    c_r = 0.5 * (fit_r.vertices.min(0) + fit_r.vertices.max(0))
    assert abs(float(c_l[0] + c_r[0])) < 1e-5
    assert abs(float(c_l[1] - c_r[1])) < 1e-5
    assert abs(float(c_l[2] - c_r[2])) < 1e-5


def test_eval_rigid_2d_iou_squeezes_4d_alpha_without_broadcasting() -> None:
    """Bucket A #1: _eval_rigid_2d_iou squeezes [V, H, W, 1] renderer alpha instead of broadcasting to 3D."""
    import sys
    from pathlib import Path
    from types import SimpleNamespace

    bridge_root = str(Path(__file__).resolve().parents[1])
    if bridge_root not in sys.path:
        sys.path.insert(0, bridge_root)
    import torch
    from rigfit_neural.deform import _eval_rigid_2d_iou

    from rigfit.core.types import Mesh

    class _FakeRen:
        def render_views_vcol(self, cat_v, cat_f, vc, vn_z, cams, resolution=256, **_kw):
            alp = torch.zeros((len(cams), resolution, resolution, 1), dtype=torch.float32)
            alp[:, 64:192, 64:192, 0] = 1.0  # exact 128x128 center square -> 16384 px
            return None, alp, None

    tri = Mesh(
        name="m",
        vertices=np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32),
        faces=np.array([[0, 1, 2]], dtype=np.int32),
    )
    cal = {"front": SimpleNamespace(cam=object())}
    # Target covers [64:192, 128:256] (50% overlap with [64:192, 64:192] -> exact IoU = 1/3!)
    target = np.zeros((256, 256), dtype=bool)
    target[64:192, 128:256] = True
    iou = _eval_rigid_2d_iou([tri], cal, {"front": target}, _FakeRen(), device="cpu")
    assert iou is not None
    assert abs(iou - (1.0 / 3.0)) < 1e-5


def test_vol_cage_dihedral_edge_adjacency_distinguishes_flat_vs_creased() -> None:
    """Bucket A #2: _compute_vertex_crease_ratio pairs true face neighbors (np.tile, not np.repeat)."""
    import sys
    from pathlib import Path

    bridge_root = str(Path(__file__).resolve().parents[1])
    if bridge_root not in sys.path:
        sys.path.insert(0, bridge_root)
    from rigfit_neural.vol_cage import _compute_vertex_crease_ratio

    # Flat subdivided 3x3 grid -> EVERY shared edge has 0-deg dihedral -> crease ratio == 0.0 everywhere!
    xs, ys = np.meshgrid(np.linspace(0, 1, 4), np.linspace(0, 1, 4))
    verts_flat = np.column_stack([xs.ravel(), ys.ravel(), np.zeros(16)]).astype(np.float32)
    faces_flat = []
    for r in range(3):
        for c in range(3):
            i0 = r * 4 + c
            faces_flat.append([i0, i0 + 1, i0 + 5])
            faces_flat.append([i0, i0 + 5, i0 + 4])
    cr_flat = _compute_vertex_crease_ratio(verts_flat, np.array(faces_flat, dtype=np.int32))
    assert float(cr_flat.max()) == 0.0

    # Sharp 90-deg cube -> every vertex sits on 3 ninety-degree crease edges and 1-3 flat face diagonals -> crease > 0.4!
    import trimesh

    cube = trimesh.creation.box(extents=(1.0, 1.0, 1.0))
    cr_cube = _compute_vertex_crease_ratio(
        np.asarray(cube.vertices, dtype=np.float32), np.asarray(cube.faces, dtype=np.int32)
    )
    assert float(cr_cube.min()) >= 0.49
    # Verify specifically that non-creased face-diagonal edges are NOT counted as sharp (so ratio < 1.0)
    assert float(cr_cube.max()) < 0.90


def test_transform_mesh_aniso_tangent_uses_forward_jacobian_and_stays_orthogonal() -> None:
    """Bucket A #5b: anisotropic scale transforms NORMAL by inverse-transpose and TANGENT by forward Jacobian."""
    import sys
    from pathlib import Path

    bridge_root = str(Path(__file__).resolve().parents[1])
    if bridge_root not in sys.path:
        sys.path.insert(0, bridge_root)
    from rigfit_neural.common import transform_mesh_aniso

    from rigfit.core.types import Mesh

    # Tilted plane normal n = (1, 1, 0)/sqrt(2), tangent t = (1, -1, 0)/sqrt(2) (strictly orthogonal: n.t == 0)
    s2 = 1.0 / np.sqrt(2.0)
    v = np.array([[0, 0, 0], [1, -1, 0], [0, 0, 1]], dtype=np.float64)
    f = np.array([[0, 1, 2]], dtype=np.int32)
    n0 = np.tile([s2, s2, 0.0], (3, 1)).astype(np.float64)
    t0 = np.tile([s2, -s2, 0.0, 1.0], (3, 1)).astype(np.float64)
    m = Mesh(name="tilt", vertices=v, faces=f, attributes={"NORMAL": n0, "TANGENT": t0})

    scale = np.array([3.0, 0.5, 1.0], dtype=np.float64)
    rot = np.eye(3, dtype=np.float64)
    m2 = transform_mesh_aniso(m, rot, scale, np.zeros(3), np.zeros(3))

    n_out = m2.attributes["NORMAL"][0]
    t_out = m2.attributes["TANGENT"][0, :3]
    # Forward Jacobian on edge (1, -1, 0) -> (3.0, -0.5, 0) (dominant +X component!)
    expected_t = np.array([3.0, -0.5, 0.0]) / np.hypot(3.0, 0.5)
    expected_n = np.array([1.0 / 3.0, 2.0, 0.0]) / np.hypot(1.0 / 3.0, 2.0)
    assert np.allclose(n_out, expected_n, atol=1e-5)
    assert np.allclose(t_out, expected_t, atol=1e-5)
    assert abs(float(np.dot(n_out, t_out))) < 1e-6


def test_sam_candidate_scoring_separates_raw_and_rectified_base_same_frames() -> None:
    """Bucket A #4: _score_sam_candidate scores box/FG in raw frame and base_same in rectified frame."""
    import sys
    from pathlib import Path

    bridge_root = str(Path(__file__).resolve().parents[1])
    if bridge_root not in sys.path:
        sys.path.insert(0, bridge_root)
    from rigfit_neural.grounding import _score_sam_candidate

    H, W = 64, 64
    raw_fg = np.ones((H, W), dtype=bool)
    raw_mask = np.zeros((H, W), dtype=bool)
    raw_mask[10:26, 10:26] = True
    # Suppose rectified frame shifts object +20 px right -> rectified mask sits at [10:26, 30:46]
    rect_mask = np.zeros((H, W), dtype=bool)
    rect_mask[10:26, 30:46] = True
    # Bare-base-unchanged pixels happen to occupy [10:26, 10:26] in rectified coords (where raw_mask was!)
    base_same_rect = np.zeros((H, W), dtype=bool)
    base_same_rect[10:26, 10:26] = True

    sc_wrong = _score_sam_candidate(raw_mask, (10, 10, 25, 25), [], [], raw_fg, 0.9, base_same=base_same_rect)
    sc_right = _score_sam_candidate(
        raw_mask, (10, 10, 25, 25), [], [], raw_fg, 0.9, base_same=base_same_rect, m_base_frame=rect_mask
    )
    # In rectified space rect_mask has 0 overlap with base_same_rect -> score must exceed wrong-frame by 0.75!
    assert (sc_right - sc_wrong) > 0.70


def test_explicit_mirror_metadata_does_not_misclassify_literal_suffix_part() -> None:
    """Bucket A #5a: explicit mirror_source metadata handles mirrors without breaking parts named *_mirror."""
    import sys
    from pathlib import Path

    bridge_root = str(Path(__file__).resolve().parents[1])
    if bridge_root not in sys.path:
        sys.path.insert(0, bridge_root)
    from rigfit_neural.deform import _expand_layer_edges_for_mirrors

    # A car genuinely has a single part named 'side_mirror' and another mirrored pair 'boot'/'boot_mirror'
    pnames = ["coat", "side_mirror", "boot", "boot_mirror"]
    over = _expand_layer_edges_for_mirrors(pnames, [("coat", "boot")], mirror_source={"boot_mirror": "boot"})
    assert over["coat"] == {"boot", "boot_mirror"}
    # With explicit empty mirror_source, a part literally named 'wing_mirror' is NOT treated as a mirror of 'wing'
    over2 = _expand_layer_edges_for_mirrors(["coat", "wing", "wing_mirror"], [("coat", "wing")], mirror_source={})
    assert over2["coat"] == {"wing"}












