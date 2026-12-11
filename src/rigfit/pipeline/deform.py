"""V5 Stage 5: Rest-Volume-Preserving Volumetric Contact Adaptation + Crossing-Driven Welded Polish.

Crucial V5 principle:
  Stage 4's 9-DoF pose IS the sacred concept-locked rest shape!
  - Zero shrink-wrapping, zero deflation of wide scarves / flared robes / hats / saddles!
  - Volumetric Stable Neo-Hookean (SNH) elastic cage with strong Stage 4 rest anchor + concept silhouette guard
    gently adapts ONLY colliding contact zones while preserving sculpted wall thickness, pleats, and armor bevels.
  - Topological inner-to-outer exact GPU BVH clearance + UV-seam-welded Laplacian feathering +
    cumulative displacement budget + crossing-driven welded polish (using ipctk exact crossing detection)
    + mandatory per-part monotonic crossing rollback guard.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field, replace
from pathlib import Path

import cv2
import ipctk
import numpy as np
import torch
import torch.nn.functional as F
from scipy import sparse

from rigfit.core.topology import vertex_normals, weld
from rigfit.core.types import Mesh
from rigfit.pipeline.calibrate import CalibratedConceptView
from rigfit.pipeline.common import (
    CARDINAL_VIEWS,
    NvDiffRenderer,
    build_gpu_mesh,
)
from rigfit.pipeline.crossings import (
    _topological_order,
    audit_full_stack_crossings,
    count_intermesh_crossings,
)
from rigfit.pipeline.export import export_assembled_glb, export_separated_parts
from rigfit.pipeline.grounding import GroundingResult
from rigfit.pipeline.kinematics import PartKinematicSpec, build_part_kinematic_spec
from rigfit.pipeline.vol_cage import build_volumetric_cage
from rigfit.pipeline.warp_bvh import WarpMeshBVH, warp_sdf

ipctk.set_num_threads(min(8, os.cpu_count() or 4))

__all__ = [
    "DeformResult",
    "PartDeformInfo",
    "deform_contact_stage5",
    "export_assembled_glb",
    "export_separated_parts",
    "rigid_micro_seat_surface_contact",
    "rigid_sim3_micro_fit",
]


@dataclass(frozen=True)
class PartDeformInfo:
    """Per-part kinematic routing, Stage 5R Sim(3) delta, and deformation status."""

    kinematic_class: str = "rigid"
    attachment_mode: str = "surface_contact"
    deformed: bool = False
    rigid_fit_scale: float = 1.0
    rigid_fit_shift: tuple[float, float, float] = (0.0, 0.0, 0.0)


@dataclass
class DeformResult:
    meshes: list[Mesh]
    crossings_before: dict[str, int]
    crossings_after: dict[str, int]
    total_before: int
    total_after: int
    timing_s: dict[str, float]
    part_info: dict[str, PartDeformInfo] = field(default_factory=dict)


def _aabb_overlap(m1: Mesh, m2: Mesh, pad: float = 0.005) -> bool:
    lo1, hi1 = m1.vertices.min(axis=0), m1.vertices.max(axis=0)
    lo2, hi2 = m2.vertices.min(axis=0), m2.vertices.max(axis=0)
    return bool(np.all(hi1 + pad >= lo2) and np.all(hi2 + pad >= lo1))


def _build_laplacian_avg(n_v: int, faces: np.ndarray) -> sparse.csr_matrix:
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]], axis=0)
    rows = np.concatenate([e[:, 0], e[:, 1], np.arange(n_v)])
    cols = np.concatenate([e[:, 1], e[:, 0], np.arange(n_v)])
    data = np.ones(len(rows), dtype=np.float32)
    A = sparse.coo_matrix((data, (rows, cols)), shape=(n_v, n_v)).tocsr()
    A.data[:] = 1.0
    deg = np.asarray(A.sum(axis=1)).ravel()
    return sparse.diags(1.0 / np.maximum(deg, 1.0)) @ A


def _build_laplacian_avg_cached(n_v: int, faces: np.ndarray) -> sparse.csr_matrix:
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]], axis=0)
    rows = np.concatenate([e[:, 0], e[:, 1], np.arange(n_v)])
    cols = np.concatenate([e[:, 1], e[:, 0], np.arange(n_v)])
    data = np.ones(len(rows), dtype=np.float32)
    A = sparse.coo_matrix((data, (rows, cols)), shape=(n_v, n_v)).tocsr()
    A.sum_duplicates()
    A.data[:] = 1.0
    deg = np.asarray(A.sum(axis=1)).ravel()
    return (sparse.diags(1.0 / np.maximum(deg, 1.0)) @ A).tocsr()


_WELD_TOPO_CACHE: dict[tuple[str, int, int], tuple[np.ndarray, np.ndarray, int, sparse.csr_matrix]] = {}


def _smooth_push_welded(
    mesh: Mesh,
    push_vec: np.ndarray,
    active_mask: np.ndarray,
    smooth_rounds: int = 16,
    max_step_m: float | None = None,
    smooth_radius_m: float | None = None,
    rest_verts: np.ndarray | None = None,
    max_total_disp_m: float | None = None,
    ref_scale: float | None = None,
) -> Mesh:
    """Apply C2-smooth wide-radius Dirichlet Screened-Poisson displacement welded across UV seams.
    1) Pre-smooths push directions so discontinuous torso/armpit normals blend into one coherent drape vector.
    2) Runs cached wide-radius harmonic relaxation (~14-18 rings = ~3-4cm!) while guaranteeing >=98% exact
       clearance on colliding vertices on round 1.
    3) Enforces an optional cumulative rest-displacement cap (RC6) so multi-round pushes never crumple thin parts!
    """
    if not active_mask.any():
        return mesh
    mesh_ext = (
        max(float(np.linalg.norm(mesh.vertices.max(0) - mesh.vertices.min(0))), 1e-6)
        if len(mesh.vertices) > 0
        else 1.0
    )
    ckey = (mesh.name, len(mesh.vertices), len(mesh.faces))
    cached = _WELD_TOPO_CACHE.get(ckey)
    if cached is None:
        w = weld(mesh.vertices, mesh.faces, tolerance=max(1e-5 * mesh_ext, 1e-9))
        weld_inv = w.inverse
        w_faces = w.faces
        n_w = len(w.vertices)
        L_avg = _build_laplacian_avg_cached(n_w, w_faces)
        if len(_WELD_TOPO_CACHE) > 32:
            _WELD_TOPO_CACHE.clear()
        _WELD_TOPO_CACHE[ckey] = (weld_inv, w_faces, n_w, L_avg)
    else:
        weld_inv, w_faces, n_w, L_avg = cached

    p_w = np.zeros((n_w, 3), dtype=np.float64)
    c_w = np.zeros(n_w, dtype=np.float64)
    np.add.at(p_w, weld_inv, push_vec)
    np.add.at(c_w, weld_inv, active_mask.astype(np.float64))
    act_w = c_w > 0
    p_w[act_w] /= c_w[act_w, None]

    if max_step_m is not None:
        nrm_p = np.linalg.norm(p_w, axis=1, keepdims=True)
        p_w = np.where(nrm_p > max_step_m, p_w * (max_step_m / np.maximum(nrm_p, 1e-12)), p_w)

    # 1) Pre-smooth push directions across 5 rings so discontinuous torso/armpit normals blend cleanly!
    p_len = np.linalg.norm(p_w, axis=1, keepdims=True)
    p_dir_raw = p_w / np.maximum(p_len, 1e-12)
    dir_sm = p_w.copy()
    for _ in range(5):
        dir_sm = L_avg @ dir_sm
    dir_sm_n = np.linalg.norm(dir_sm, axis=1, keepdims=True)
    p_dir = np.where(dir_sm_n > 1e-8, dir_sm / np.maximum(dir_sm_n, 1e-12), p_dir_raw)

    # 2) Wide-radius Dirichlet Screened-Poisson relaxation (~14-18 rings -> scale-relative harmonic drape!)
    n_iter = int(np.clip(smooth_rounds, 10, 22))
    if smooth_radius_m is not None:
        rs = float(ref_scale) if (ref_scale is not None and float(ref_scale) > 0.0) else 2.0
        n_iter = int(np.clip(round(16.0 * (smooth_radius_m / max(0.018 * rs, 1e-6))), 10, 22))
    disp = p_len * p_dir
    for _ in range(n_iter):
        sm = L_avg @ disp
        proj = (sm * p_dir).sum(axis=1, keepdims=True)
        need_keep = np.maximum(0.0, 0.98 * p_len - proj)
        disp = np.where(act_w[:, None], sm + need_keep * p_dir, 0.97 * sm)

    v_new = mesh.vertices + disp[weld_inv]
    if rest_verts is not None and max_total_disp_m is not None:
        tot_d = v_new - rest_verts
        tot_n = np.linalg.norm(tot_d, axis=1, keepdims=True)
        v_new = np.where(
            tot_n > max_total_disp_m,
            rest_verts + tot_d * (max_total_disp_m / np.maximum(tot_n, 1e-12)),
            v_new,
        )
    attrs = dict(mesh.attributes)
    if "NORMAL" in attrs:
        v_w_new = np.zeros((n_w, 3), dtype=np.float64)
        v_w_new[weld_inv] = v_new
        n_w_new = vertex_normals(v_w_new, w_faces)
        attrs["NORMAL"] = n_w_new[weld_inv].astype(np.float32)
    return replace(mesh, vertices=v_new, attributes=attrs)


def _expand_layer_edges_for_mirrors(
    part_names: list[str],
    layer_edges: list[tuple[str, str]],
    mirror_source: dict[str, str] | None = None,
) -> dict[str, set[str]]:
    """Expand Stage 2 (outer, inner) edges to also include explicit mirror twins cleanly."""
    ms = mirror_source or {}
    over: dict[str, set[str]] = {n: set() for n in part_names}
    for outer, inner in layer_edges:
        o_list = [n for n in part_names if n == outer or ms.get(n) == outer]
        i_list = [n for n in part_names if n == inner or ms.get(n) == inner]
        for o in o_list:
            for i in i_list:
                if o != i:
                    over[o].add(i)
    return over


def _compute_stage5a_floor_limit(
    vp_rest_np: np.ndarray,
    b_v: np.ndarray,
    up_u: np.ndarray,
) -> float | None:
    """Return a minimum world-up floor barrier for floor-contacting parts so Stage 5A
    contact pushes (e.g. closed boot top-cuff vs ankle) can never shove a resting sole
    deeper below the ground plane than Stage 4's rest pose.
    """
    if len(vp_rest_np) < 4 or len(b_v) < 8:
        return None
    u = np.asarray(up_u, dtype=np.float64)
    u_n = float(np.linalg.norm(u))
    if u_n < 1e-8:
        return None
    u = u / u_n
    b_up = np.asarray(b_v, dtype=np.float64) @ u
    b_up_min = float(b_up.min())
    b_height = float(b_up.max() - b_up_min)
    if b_height < 1e-4:
        return None
    part_up_min0 = float((np.asarray(vp_rest_np, dtype=np.float64) @ u).min())
    if part_up_min0 <= b_up_min + 0.035 * b_height:
        return float(part_up_min0 - 0.004 * b_height)
    return None


def rigid_micro_seat_surface_contact(
    mesh: Mesh,
    base_mesh: Mesh,
    base_bvh: WarpMeshBVH,
    other_meshes: list[Mesh],
    b_scale: float,
    up_u_np: np.ndarray,
    floor_limit: float | None = None,
    max_shift_frac: float = 0.012,
    deep_thresh_frac: float = 0.010,
    device: str = "cuda",
) -> tuple[Mesh, np.ndarray]:
    """Bounded pure-rigid translation (0% mesh distortion) for deeply buried surface_contact parts.

    Only fires when a rigid surface-contact part is deeply sunk into the base body
    (`q05(sd_base) < -deep_thresh_frac * b_scale`) AND a small outward rigid translation
    (`<= max_shift_frac * b_scale`, floor-clamped) strictly reduces exact `ipctk` crossings
    against the base without increasing crossings against any sibling/layered part.
    """
    zero = np.zeros(3, dtype=np.float64)
    vt = torch.tensor(np.ascontiguousarray(mesh.vertices, dtype=np.float32), device=device)
    sd_b, _, nb_b = base_bvh.query_sdf(vt)
    q05 = float(torch.quantile(sd_b, 0.05).item())
    if q05 >= -deep_thresh_frac * b_scale:
        return mesh, zero

    deep_mask = sd_b < (-0.5 * deep_thresh_frac * b_scale)
    if not bool(deep_mask.any().item()):
        return mesh, zero
    dir_v = nb_b[deep_mask].mean(dim=0).detach().cpu().numpy().astype(np.float64)
    dir_n = float(np.linalg.norm(dir_v))
    if dir_n < 1e-4:
        return mesh, zero
    dir_u = dir_v / dir_n

    base_cnt0 = count_intermesh_crossings(base_mesh, mesh)[0]
    if base_cnt0 == 0:
        return mesh, zero
    near_others = [om for om in other_meshes if _aabb_overlap(om, mesh, pad=0.02 * b_scale)]
    other_cnt0 = sum(count_intermesh_crossings(om, mesh)[0] for om in near_others)

    u_norm = float(np.linalg.norm(up_u_np))
    up_u = up_u_np / u_norm if u_norm > 1e-8 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
    v0 = mesh.vertices.astype(np.float64)
    v0_up_min = float((v0 @ up_u).min())

    best_mesh = mesh
    best_delta = zero
    best_base_cnt = base_cnt0
    for frac in (0.35, 0.70, 1.00):
        delta = (frac * max_shift_frac * b_scale) * dir_u
        if floor_limit is not None:
            cand_up_min = v0_up_min + float(np.dot(delta, up_u))
            if cand_up_min < floor_limit:
                delta = delta + (floor_limit - cand_up_min) * up_u
        if float(np.linalg.norm(delta)) < 1e-6:
            continue
        cand = replace(mesh, vertices=(v0 + delta[None, :]).astype(mesh.vertices.dtype))
        base_cnt = count_intermesh_crossings(base_mesh, cand)[0]
        if base_cnt >= best_base_cnt:
            continue
        other_cnt = sum(count_intermesh_crossings(om, cand)[0] for om in near_others)
        if other_cnt <= other_cnt0 and (base_cnt + other_cnt) < (base_cnt0 + other_cnt0):
            best_mesh = cand
            best_delta = delta
            best_base_cnt = base_cnt
            break
    return best_mesh, best_delta


def _eval_rigid_2d_iou(
    meshes: list[Mesh],
    cal_views: dict[str, CalibratedConceptView],
    target_masks: dict[str, np.ndarray],
    ren: NvDiffRenderer,
    device: str = "cuda",
) -> float | None:
    """Fast 256x256 multi-view 2D silhouette IoU for gating rigid Sim(3) micro-fits."""
    vnames = [vn for vn in CARDINAL_VIEWS if vn in cal_views and vn in target_masks and int(target_masks[vn].sum()) >= 20]
    if not vnames:
        return None
    cams = [cal_views[vn].cam for vn in vnames]
    v_parts, f_parts = [], []
    v_off = 0
    for m in meshes:
        v_t = torch.tensor(np.ascontiguousarray(m.vertices, dtype=np.float32), device=device)
        f_t = torch.tensor(np.ascontiguousarray(m.faces, dtype=np.int32), device=device)
        v_parts.append(v_t)
        f_parts.append(f_t + v_off)
        v_off += v_t.shape[0]
    cat_v = torch.cat(v_parts, dim=0)
    cat_f = torch.cat(f_parts, dim=0)
    vc = torch.ones_like(cat_v)
    vn_z = torch.zeros_like(cat_v)
    _, alp, _ = ren.render_views_vcol(
        cat_v, cat_f, vc, vn_z, cams, resolution=256, shade=False, antialias=False, bg_color=0.0
    )
    alp_np = alp.detach().cpu().numpy()
    if alp_np.ndim == 4:
        alp_np = alp_np[..., 0]
    alp_np = alp_np > 0.5
    inter_tot = 0.0
    union_tot = 0.0
    for vi, vn in enumerate(vnames):
        tm = cv2.resize(target_masks[vn].astype(np.float32), (256, 256), interpolation=cv2.INTER_NEAREST) > 0.5
        pm = alp_np[vi]
        if pm.shape != tm.shape:
            raise ValueError(f"_eval_rigid_2d_iou shape mismatch: pred {pm.shape} vs target {tm.shape}")
        inter_tot += float((pm & tm).sum())
        union_tot += float((pm | tm).sum())
    return inter_tot / max(union_tot, 1.0)


def rigid_sim3_micro_fit(
    mesh: Mesh,
    base_mesh: Mesh,
    base_bvh: WarpMeshBVH,
    other_meshes: list[Mesh],
    b_scale: float,
    up_u_np: np.ndarray,
    mirror_mesh: Mesh | None = None,
    floor_limit: float | None = None,
    cal_views: dict[str, CalibratedConceptView] | None = None,
    target_masks: dict[str, np.ndarray] | None = None,
    ren: NvDiffRenderer | None = None,
    max_scale_up: float = 1.12,
    max_shift_frac: float = 0.022,
    max_iou_drop: float = 0.035,
    device: str = "cuda",
) -> tuple[Mesh, Mesh | None, float, np.ndarray, int, int]:
    """Pure Sim(3) rigid contact clearance (uniform scale 1.0-max_scale_up + bounded translation).

    Preserves 0.000% relative edge-length distortion and exact bilateral symmetry when
    `mirror_mesh` is provided. Clears both off-axis rigid shells and tight limb-enclosing
    sleeves (boots, gauntlets, leg wraps, collars) around thicker 3D base limbs. Accepted
    ONLY when exact C++ `ipctk` crossings strictly decrease without worsening sibling/twin
    crossings or degrading 2D multi-view silhouette IoU beyond `max_iou_drop`.
    """
    zero = np.zeros(3, dtype=np.float64)
    base_cnt0 = count_intermesh_crossings(base_mesh, mesh)[0]
    if mirror_mesh is not None:
        base_cnt0 += count_intermesh_crossings(base_mesh, mirror_mesh)[0]
    if base_cnt0 == 0:
        return mesh, mirror_mesh, 1.0, zero, 0, 0

    v0 = mesh.vertices.astype(np.float64)
    c0 = 0.5 * (v0.min(axis=0) + v0.max(axis=0))
    u_norm = float(np.linalg.norm(up_u_np))
    up_u = up_u_np / u_norm if u_norm > 1e-8 else np.array([0.0, 1.0, 0.0], dtype=np.float64)

    v_mir0: np.ndarray | None = None
    c_mir: np.ndarray | None = None
    n_sym: np.ndarray | None = None
    c_mid: np.ndarray | None = None
    if mirror_mesh is not None:
        v_mir0 = mirror_mesh.vertices.astype(np.float64)
        c_mir = 0.5 * (v_mir0.min(axis=0) + v_mir0.max(axis=0))
        d_lr = c0 - c_mir
        d_lr_n = float(np.linalg.norm(d_lr))
        if d_lr_n > 1e-5:
            n_sym = d_lr / d_lr_n
            c_mid = 0.5 * (c0 + c_mir)

    near_others = [
        om
        for om in other_meshes
        if _aabb_overlap(om, mesh, pad=0.03 * b_scale)
        or (mirror_mesh is not None and _aabb_overlap(om, mirror_mesh, pad=0.03 * b_scale))
    ]
    other_cnt0 = sum(count_intermesh_crossings(om, mesh)[0] for om in near_others)
    if mirror_mesh is not None:
        other_cnt0 += sum(count_intermesh_crossings(om, mirror_mesh)[0] for om in near_others)

    # Sample vertices for fast GPU Warp-BVH Sim(3) clearance solve (~12 ms)
    n_v = len(v0)
    idx_s = np.linspace(0, n_v - 1, min(n_v, 2048)).astype(np.int64)
    c0_t = torch.tensor(c0, device=device, dtype=torch.float32)
    dv_t = torch.tensor((v0[idx_s] - c0[None, :]).astype(np.float32), device=device)
    up_t = torch.tensor(up_u.astype(np.float32), device=device)
    n_sym_t = torch.tensor(n_sym.astype(np.float32), device=device) if n_sym is not None else None
    c_mid_t = torch.tensor(c_mid.astype(np.float32), device=device) if c_mid is not None else None
    max_shift_m = float(max_shift_frac * b_scale)
    max_ls = float(np.log(max(max_scale_up, 1.0001)))

    def _solve_sim3(allow_scale: bool) -> tuple[float, np.ndarray]:
        raw_dt = torch.zeros(3, device=device, dtype=torch.float32, requires_grad=True)
        params = [raw_dt]
        raw_ls: torch.Tensor | None = None
        if allow_scale and max_scale_up > 1.001:
            raw_ls = torch.zeros((), device=device, dtype=torch.float32, requires_grad=True)
            params.append(raw_ls)
        opt = torch.optim.Adam(params, lr=0.025)
        for _ in range(30):
            opt.zero_grad()
            dt_n = torch.linalg.norm(raw_dt) + 1e-8
            dt = raw_dt * torch.clamp(max_shift_m / dt_n, max=1.0)
            s = torch.exp(torch.clamp(raw_ls, 0.0, max_ls)) if raw_ls is not None else torch.tensor(1.0, device=device)
            v_p = c0_t[None, :] + s * dv_t + dt[None, :]
            sd_b = warp_sdf(v_p, base_bvh)
            pen = F.relu(-sd_b + 0.0025 * b_scale) / max(b_scale, 1e-4)
            loss = (pen * pen).mean() + 0.25 * pen.mean()
            loss = loss + 0.015 * ((s - 1.0) ** 2) + 0.015 * ((dt / max(b_scale, 1e-4)) ** 2).sum()
            if floor_limit is not None:
                v_up_min = (v_p @ up_t).min()
                loss = loss + 8.0 * (F.relu(float(floor_limit) - v_up_min) / max(b_scale, 1e-4)) ** 2
            if n_sym_t is not None and c_mid_t is not None:
                mid_cl = (v_p - c_mid_t[None, :]) @ n_sym_t
                loss = loss + 12.0 * (F.relu(0.003 * b_scale - mid_cl) / max(b_scale, 1e-4)).pow(2).mean()
            loss.backward()
            opt.step()
        with torch.no_grad():
            dt_np = raw_dt.detach().cpu().numpy().astype(np.float64)
            dn = float(np.linalg.norm(dt_np))
            if dn > max_shift_m:
                dt_np = dt_np * (max_shift_m / dn)
            s_val = float(np.exp(np.clip(float(raw_ls.item()), 0.0, max_ls))) if raw_ls is not None else 1.0
        return s_val, dt_np

    def _apply_cand(s_val: float, dt_np: np.ndarray) -> tuple[Mesh, Mesh | None, np.ndarray]:
        v_c = c0[None, :] + s_val * (v0 - c0[None, :]) + dt_np[None, :]
        dt_eff = dt_np.copy()
        if floor_limit is not None:
            up_min = float((v_c @ up_u).min())
            if up_min < floor_limit:
                corr = (floor_limit - up_min) * up_u
                v_c = v_c + corr[None, :]
                dt_eff = dt_eff + corr
        if n_sym is not None and c_mid is not None:
            min_mid = float(((v_c - c_mid[None, :]) @ n_sym).min())
            if min_mid < 0.0025 * b_scale:
                corr_m = (0.0025 * b_scale - min_mid) * n_sym
                v_c = v_c + corr_m[None, :]
                dt_eff = dt_eff + corr_m
        m_c = replace(mesh, vertices=v_c.astype(mesh.vertices.dtype))
        m_mir_c: Mesh | None = None
        if mirror_mesh is not None and v_mir0 is not None and c_mir is not None:
            dt_mir = dt_eff - 2.0 * float(np.dot(dt_eff, n_sym)) * n_sym if n_sym is not None else dt_eff
            v_mc = c_mir[None, :] + s_val * (v_mir0 - c_mir[None, :]) + dt_mir[None, :]
            m_mir_c = replace(mirror_mesh, vertices=v_mc.astype(mirror_mesh.vertices.dtype))
        return m_c, m_mir_c, dt_eff

    s_tr, dt_tr = _solve_sim3(allow_scale=False)
    s_sm, dt_sm = _solve_sim3(allow_scale=True)
    candidates: list[tuple[float, np.ndarray]] = [(s_tr, dt_tr)]
    if s_sm > 1.005 or float(np.linalg.norm(dt_sm - dt_tr)) > 1e-4 * b_scale:
        candidates.append((1.0 + 0.5 * (s_sm - 1.0), 0.5 * dt_sm))
        candidates.append((s_sm, dt_sm))

    iou0: float | None = None
    if cal_views is not None and target_masks is not None and ren is not None:
        base_pair = [mesh] + ([mirror_mesh] if mirror_mesh is not None else [])
        iou0 = _eval_rigid_2d_iou(base_pair, cal_views, target_masks, ren, device=device)

    best_out: tuple[Mesh, Mesh | None, float, np.ndarray, int, int] = (
        mesh,
        mirror_mesh,
        1.0,
        zero,
        base_cnt0,
        base_cnt0,
    )
    best_tot = base_cnt0 + other_cnt0
    best_is_pure_trans = False

    for s_c, dt_c in candidates:
        if s_c <= 1.0005 and float(np.linalg.norm(dt_c)) < 1e-5:
            continue
        m_c, m_mir_c, dt_eff = _apply_cand(s_c, dt_c)
        if m_mir_c is not None and count_intermesh_crossings(m_c, m_mir_c)[0] > 0:
            continue
        b_cnt = count_intermesh_crossings(base_mesh, m_c)[0]
        if m_mir_c is not None:
            b_cnt += count_intermesh_crossings(base_mesh, m_mir_c)[0]
        if b_cnt >= base_cnt0:
            continue
        o_cnt = sum(count_intermesh_crossings(om, m_c)[0] for om in near_others)
        if m_mir_c is not None:
            o_cnt += sum(count_intermesh_crossings(om, m_mir_c)[0] for om in near_others)
        tot_c = b_cnt + o_cnt
        if o_cnt > other_cnt0 + 150 or tot_c >= (base_cnt0 + other_cnt0):
            continue
        if s_c > 1.005 and iou0 is not None and cal_views is not None and target_masks is not None and ren is not None:
            pair_c = [m_c] + ([m_mir_c] if m_mir_c is not None else [])
            iou_c = _eval_rigid_2d_iou(pair_c, cal_views, target_masks, ren, device=device)
            if iou_c is not None and iou_c < (iou0 - max_iou_drop):
                continue
        # Prefer pure translation (s==1.0) if within 5% of best Sim(3) crossing count
        is_pure_t = s_c <= 1.001
        if (tot_c < best_tot and not (best_is_pure_trans and not is_pure_t and tot_c >= 0.95 * best_tot)):
            best_tot = tot_c
            best_is_pure_trans = is_pure_t
            best_out = (m_c, m_mir_c, s_c, dt_eff, base_cnt0, b_cnt)

    return best_out


def deform_contact_stage5(
    base_mesh: Mesh,
    posed_parts: list[tuple[str, Mesh]],
    cal_views: dict[str, CalibratedConceptView],
    grounding: GroundingResult,
    ren: NvDiffRenderer,
    n_cage_steps: int = 100,
    run_ipctk_polish: bool = True,
    save_proof: str | Path | None = None,
    device: str = "cuda",
    poses: dict | None = None,
    mirror_of: dict[str, str] | None = None,
    trajectory: dict | None = None,
) -> DeformResult:
    """Run V5 Stage 5 rest-volume-preserving elastic contact adaptation + exact C++ ipctk polish."""
    t_all = time.perf_counter()
    timing: dict[str, float] = {}
    pnames = [n for n, _ in posed_parts]
    pnames_set = set(pnames)
    meshes_in = [replace(m, name=n) for n, m in posed_parts]
    if mirror_of is not None:
        mirror_source: dict[str, str] = {m: s for m, s in mirror_of.items() if m in pnames_set and s in pnames_set}
    elif poses is not None:
        mirror_source = {
            f"{pn}_mirror": pn
            for pn, p in poses.items()
            if getattr(p, "mirror_pair", False) and f"{pn}_mirror" in pnames_set and pn in pnames_set
        }
    else:
        mirror_source = {
            n: n[:-7] for n in pnames if n.endswith("_mirror") and n[:-7] in pnames_set
        }
    twin_of: dict[str, str] = {src: mir for mir, src in mirror_source.items()}
    over_edges = _expand_layer_edges_for_mirrors(pnames, grounding.layer_edges, mirror_source=mirror_source)
    topo_names = _topological_order(pnames, over_edges)
    vnames = [vn for vn in CARDINAL_VIEWS if vn in cal_views]

    b_v = base_mesh.vertices.astype(np.float32)
    b_scale = float(np.linalg.norm(b_v.max(0) - b_v.min(0)))
    base_bvh = WarpMeshBVH(b_v, base_mesh.faces.astype(np.int32), device=device)

    # Audit crossings BEFORE Stage 5
    t0 = time.perf_counter()
    cross_before, tot_before = audit_full_stack_crossings(base_mesh, meshes_in)
    timing["audit_before_s"] = time.perf_counter() - t0
    print(f"  [Stage 5] Crossings BEFORE polish: total={tot_before}  {cross_before}", flush=True)

    # Precompute view-facing cameras + pixel label maps for genuine Stage 2 enclosed-hole interlocking reversals!
    S = cal_views[vnames[0]].cam.img_size
    vname_to_vi = {vn: vi for vi, vn in enumerate(vnames)}
    cam_rays_t = torch.stack(
        [torch.tensor(-cal_views[vn].cam.ray, device=device, dtype=torch.float32) for vn in vnames], dim=0
    )
    cam_proj_list: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
    for vn in vnames:
        cam = cal_views[vn].cam
        r_t = torch.tensor(cam.right, device=device, dtype=torch.float32) * float(cam.px_per_m)
        u_t = -torch.tensor(cam.up, device=device, dtype=torch.float32) * float(cam.px_per_m)
        c_t = torch.tensor(cam.center_3d, device=device, dtype=torch.float32)
        half = 0.5 * float(S)
        bu = half - torch.dot(c_t, r_t)
        bv = half - torch.dot(c_t, u_t)
        cam_proj_list.append((r_t, bu, u_t, bv))

    # Map base part name -> 1-based class ID in grounding.label_maps so _inner_visible_in_front verifies
    # exact 2D concept pixel winners (fixing RC6: never tucking outer flanks when inner isn't actually drawn there!)
    lbl_maps_t = torch.stack(
        [torch.tensor(grounding.label_maps[vn], device=device, dtype=torch.long) for vn in vnames], dim=0
    )
    part_cls_id = {pn: idx + 1 for idx, pn in enumerate(grounding.part_order)}

    interlock_rev_map: dict[tuple[str, str], set[int]] = {}
    for o_n, i_n, vn in getattr(grounding, "interlock_reversals", []):
        if vn in vname_to_vi:
            interlock_rev_map.setdefault((o_n, i_n), set()).add(vname_to_vi[vn])

    def _base_part_key(nm: str) -> str:
        return mirror_source.get(nm, nm)

    def _allows_radial_layer_order(name_a: str, name_b: str) -> bool:
        """Apply base-radial layer ordering ONLY between concentric surface/wrapping parts."""
        sa, sb = part_specs[name_a], part_specs[name_b]
        return (
            sa.attachment_mode in ("enclosing_wrap", "surface_contact")
            and sb.attachment_mode in ("enclosing_wrap", "surface_contact")
        )

    def _inner_visible_in_front(pts_t: torch.Tensor, nb_t: torch.Tensor, in_name: str, out_name: str = "") -> torch.Tensor:
        """True ONLY where BOTH (a) genuine Stage 2 enclosed-hole reversal exists on view rvi,
        (b) surface faces camera rvi (align > 0.25), AND (c) 2D concept pixel at projection shows inner part winning!
        """
        in_key = _base_part_key(in_name)
        rev_vis = interlock_rev_map.get((_base_part_key(out_name), in_key))
        if not rev_vis or pts_t.shape[0] == 0:
            return torch.zeros(pts_t.shape[0], device=device, dtype=torch.bool)
        cid_in = part_cls_id.get(in_key, -1)
        if cid_in < 1:
            return torch.zeros(pts_t.shape[0], device=device, dtype=torch.bool)
        align_v = nb_t @ cam_rays_t.T
        mask = torch.zeros(pts_t.shape[0], device=device, dtype=torch.bool)
        for rvi in rev_vis:
            r_t, bu, u_t, bv = cam_proj_list[rvi]
            px_u = torch.clamp((pts_t @ r_t + bu).long(), 0, S - 1)
            px_v = torch.clamp((pts_t @ u_t + bv).long(), 0, S - 1)
            inner_wins = lbl_maps_t[rvi, px_v, px_u] == cid_in
            mask |= (align_v[:, rvi] > 0.25) & inner_wins
        return mask

    stage4_by_name: dict[str, Mesh] = {m.name: m for m in meshes_in}
    rest_verts_by_name: dict[str, np.ndarray] = {m.name: m.vertices.copy() for m in meshes_in}
    max_cum_disp = 0.038 * b_scale
    part_rigidity: dict[str, float] = {m.name: 0.0 for m in meshes_in}
    max_cum_disp_by_name: dict[str, float] = {m.name: max_cum_disp for m in meshes_in}

    up_u_np_init = cal_views[vnames[0]].cam.up.astype(np.float64)
    up_u_np_init = up_u_np_init / max(float(np.linalg.norm(up_u_np_init)), 1e-12)

    # Phase 5: Typed kinematic routing from Phase 2 (`rigid` vs `draped_shell`).
    # Rigid parts & mirror pairs NEVER enter VolumetricCage or welded vertex distortion (0% mesh distortion).
    part_specs: dict[str, PartKinematicSpec] = {}
    hi_by_name: dict[str, Mesh] = {m.name: m for m in meshes_in}
    rigid_names: list[str] = []
    rigid_fit_deltas: dict[str, tuple[float, tuple[float, float, float]]] = {}
    part_needs_cage: list[bool] = []
    t_rigid = time.perf_counter()
    for i, m in enumerate(meshes_in):
        bkey = _base_part_key(m.name)
        pg = grounding.parts.get(bkey)
        kc = getattr(pg, "kinematic_class", "rigid") if pg is not None else "rigid"
        att = getattr(pg, "attachment_mode", "surface_contact") if pg is not None else "surface_contact"
        is_mir = (m.name in mirror_source) or (m.name in twin_of)
        pose_spec = getattr(poses.get(bkey), "kinematic_spec", None) if poses is not None else None
        spec_i = pose_spec if pose_spec is not None else build_part_kinematic_spec(kc, att, rig_geom=0.0, mirror_pair=is_mir)
        part_specs[m.name] = spec_i

        if not spec_i.allow_cage_deform:
            rigid_names.append(m.name)
            part_rigidity[m.name] = 1.0
            max_cum_disp_by_name[m.name] = 0.0
            part_needs_cage.append(False)
            # Mirror twins are fitted jointly & symmetrically with their primary part
            if m.name in mirror_source and bkey in hi_by_name:
                continue
            mir_name = twin_of.get(m.name) if twin_of.get(m.name) in hi_by_name else None
            base_xing_i = cross_before.get(f"base<->{m.name}", 0) + (
                cross_before.get(f"base<->{mir_name}", 0) if mir_name is not None else 0
            )
            if spec_i.attachment_mode != "detached_floating" and base_xing_i > 0:
                fl_r = _compute_stage5a_floor_limit(m.vertices, b_v, up_u_np_init)
                skip_set = {m.name} | ({mir_name} if mir_name is not None else set())
                others = [hi_by_name[n] for n in pnames if n not in skip_set]
                mir_m_in = hi_by_name[mir_name] if mir_name is not None else None
                t_masks_i = pg.masks_union if pg is not None else None
                fit_m, fit_mir, s_fit, dt_fit, b0_cnt, b1_cnt = rigid_sim3_micro_fit(
                    m,
                    base_mesh,
                    base_bvh,
                    others,
                    b_scale,
                    up_u_np_init,
                    mirror_mesh=mir_m_in,
                    floor_limit=fl_r,
                    cal_views=cal_views,
                    target_masks=t_masks_i,
                    ren=ren,
                    device=device,
                )
                shift_mm = float(np.linalg.norm(dt_fit)) * 1000.0
                if b1_cnt < b0_cnt and (s_fit > 1.0005 or shift_mm > 1e-3):
                    hi_by_name[m.name] = fit_m
                    rest_verts_by_name[m.name] = fit_m.vertices.copy()
                    rigid_fit_deltas[m.name] = (
                        float(s_fit),
                        (float(dt_fit[0]), float(dt_fit[1]), float(dt_fit[2])),
                    )
                    if mir_name is not None and fit_mir is not None and mir_m_in is not None:
                        hi_by_name[mir_name] = fit_mir
                        rest_verts_by_name[mir_name] = fit_mir.vertices.copy()
                        c_mir0 = 0.5 * (mir_m_in.vertices.min(axis=0) + mir_m_in.vertices.max(axis=0))
                        c_mir1 = 0.5 * (fit_mir.vertices.min(axis=0) + fit_mir.vertices.max(axis=0))
                        dt_mir = c_mir1 - c_mir0
                        rigid_fit_deltas[mir_name] = (
                            float(s_fit),
                            (float(dt_mir[0]), float(dt_mir[1]), float(dt_mir[2])),
                        )
                    pair_tag = " (+mirror)" if mir_name is not None else ""
                    print(
                        f"  [Stage 5R] Rigid Sim(3) fit '{m.name}'{pair_tag} [{spec_i.kinematic_class}/{spec_i.attachment_mode}] "
                        f"s={s_fit:.3f}x shift={shift_mm:.1f}mm base_xing={b0_cnt}->{b1_cnt} (0% mesh distortion)",
                        flush=True,
                    )
                    continue
            pair_tag = " (+mirror)" if mir_name is not None else ""
            print(
                f"  [Stage 5R] Rigid bypass '{m.name}'{pair_tag} [{spec_i.kinematic_class}/{spec_i.attachment_mode}] "
                f"(0% mesh distortion)",
                flush=True,
            )
            continue

        has_base_pen = cross_before.get(f"base<->{m.name}", 0) > 0
        has_pair_pen = any(
            v > 0 and (m.name in k.split("<->"))
            for k, v in cross_before.items()
        )
        vt = torch.tensor(np.ascontiguousarray(m.vertices, dtype=np.float32), device=device)
        sd, _, _ = base_bvh.query_sdf(vt)
        has_close_contact = bool((sd < 0.020 * b_scale).any().item())
        part_needs_cage.append(has_base_pen or has_pair_pen or has_close_contact)
    timing["rigid_bypass_s"] = time.perf_counter() - t_rigid

    # ==================== STEP 5A: REST-ANCHORED VOLUMETRIC SNH CONTACT ADAPTATION (DRAPED SHELLS ONLY) ====================
    t0 = time.perf_counter()
    cages = []
    cage_indices = [i for i, need in enumerate(part_needs_cage) if need]

    if cage_indices and n_cage_steps > 0:
        for idx in cage_indices:
            c = build_volumetric_cage(
                meshes_in[idx].name,
                meshes_in[idx],
                b_scale,
                target_proxy_tris=3500,
                device=device,
            )
            cages.append((idx, c))

        node_params = [c.nodes_rest.clone().detach().requires_grad_(True) for _, c in cages]
        part_bvhs = [
            WarpMeshBVH(
                c.proxy_verts_rest.detach().cpu().numpy().astype(np.float32),
                c.proxy_faces.detach().cpu().numpy().astype(np.int32),
                device=device,
            )
            for _, c in cages
        ]
        cage_names = [meshes_in[idx].name for idx, _ in cages]

        # Auto-detect hidden thick-solid underside vertices on each proxy mesh (zero heuristics!):
        # A vertex qualifies ONLY when ALL THREE pure geometric conditions hold:
        #   1) It faces into the base body (ndot < -0.25),
        #   2) Continuous solid material extends >= 2.8% b_scale directly behind it along +nrm_base (both 1.2% and 2.8%
        #      probes sit strictly inside self_bvh — impossible on thin cloth, knit scarves, or hollow folds!), AND
        #   3) The solid volume at +2.8% b_scale is strictly OUTSIDE the base body (zero chance of outer poke-through!).
        thick_probe_mid = 0.008 * b_scale
        thick_probe_far = 0.016 * b_scale
        thick_seat_base = 0.0055 * b_scale
        thick_seat_layer = 0.0045 * b_scale
        import cv2 as _cv2
        _k_dil = _cv2.getStructuringElement(_cv2.MORPH_ELLIPSE, (17, 17))
        _base_dil = {vn: _cv2.dilate(cal_views[vn].base_alpha.astype(np.uint8), _k_dil) > 0 for vn in vnames}
        _rev_occ_map: dict[tuple[str, str], set[str]] = {}
        for _on, _in, _vn in getattr(grounding, "interlock_reversals", []):
            _rev_occ_map.setdefault((_on, _vn), set()).add(_in)

        proxy_hidden_inner: list[torch.Tensor] = []
        proxy_inner_lining: list[torch.Tensor] = []
        cage_rigidity: list[float] = []
        for k, (idx_c, c) in enumerate(cages):
            vp0 = c.proxy_verts_rest.detach()
            fp0_np = c.proxy_faces.cpu().numpy().astype(np.int32)
            vp0_np = vp0.cpu().numpy().astype(np.float64)
            vn0_np = vertex_normals(vp0_np, fp0_np).astype(np.float32)
            vn0 = torch.tensor(vn0_np, device=device, dtype=torch.float32)
            # Pure-geometry volumetric solidity / rigidity classification (zero keywords!):
            # Dual-depth inward probing (3.5% and 8.0% of part extent along -vertex_normal inside self_bvh).
            # Hollow cloth/hoods/dresses have open edges OR thin walls (s80 ~ 0.01-0.10 -> solid_score < 0.25 -> rig=0);
            # Thick solid/rigid armor plates, cushions, racks & mounts have high s35 AND s80 -> rig ~ 1!
            e01 = np.sort(fp0_np[:, [0, 1]], axis=1)
            e12 = np.sort(fp0_np[:, [1, 2]], axis=1)
            e20 = np.sort(fp0_np[:, [2, 0]], axis=1)
            _, e_cnt = np.unique(np.concatenate([e01, e12, e20], axis=0), axis=0, return_counts=True)
            open_frac = float((e_cnt == 1).sum()) / max(len(e_cnt), 1)
            part_ext = float(np.linalg.norm(vp0_np.max(0) - vp0_np.min(0))) + 1e-6
            sd_in35, _, _ = part_bvhs[k].query_sdf(vp0 - (0.035 * part_ext) * vn0)
            sd_in80, _, _ = part_bvhs[k].query_sdf(vp0 - (0.080 * part_ext) * vn0)
            s35 = float((sd_in35 < -0.002 * part_ext).float().mean().item())
            s80 = float((sd_in80 < -0.002 * part_ext).float().mean().item())
            solid_frac = 0.45 * s35 + 0.55 * s80
            rig_k = 0.0 if open_frac > 0.025 else float(np.clip((solid_frac - 0.25) / 0.34, 0.0, 1.0))
            cage_rigidity.append(rig_k)
            part_rigidity[cage_names[k]] = rig_k
            max_cum_disp_by_name[cage_names[k]] = (0.038 - 0.022 * rig_k) * b_scale
            if rig_k > 0.05:
                print(
                    f"  [Stage 5] Geometry rigidity on '{cage_names[k]}': rig={rig_k:.2f} "
                    f"(s35={s35:.2f}, s80={s80:.2f}, open={open_frac:.3f})",
                    flush=True,
                )
            sd_b0, _, nb0 = base_bvh.query_sdf(vp0)
            ndot0 = (vn0 * nb0).sum(dim=-1)
            sd_p_mid, _, _ = part_bvhs[k].query_sdf(vp0 + thick_probe_mid * nb0)
            p_far = vp0 + thick_probe_far * nb0
            sd_p_far, _, _ = part_bvhs[k].query_sdf(p_far)
            sd_b_far, _, _ = base_bvh.query_sdf(p_far)
            hid = (
                (ndot0 < -0.25)
                & (sd_p_mid < -0.001 * b_scale)
                & (sd_p_far < -0.0015 * b_scale)
                & (sd_b_far > 0.004 * b_scale)
            )
            proxy_hidden_inner.append(hid)
            # Base-layer floating-part inner-lining conformity: ONLY on direct-on-body parts that genuinely touch
            # the base in 2D concept art (never pulling floating halos/drones!) and float > 0.42% b_scale in 3D!
            bkey_k = _base_part_key(cage_names[k])
            touches_2d = True
            if bkey_k in grounding.parts:
                t_px = sum(
                    int((grounding.parts[bkey_k].masks_union[vn] & _base_dil[vn]).sum())
                    for vn in vnames
                    if int(grounding.parts[bkey_k].masks_union[vn].sum()) >= 20
                )
                touches_2d = t_px >= 25
            is_base_k = len(over_edges.get(cage_names[k], set())) == 0
            allow_lin_k = part_specs[cage_names[k]].allow_lining_seating
            q05_all_k = float(torch.quantile(sd_b0, 0.05).item())
            lining_cand = (ndot0 < -0.35) & (~hid) & (sd_b0 > 0.0018 * b_scale) & (sd_b0 < 0.045 * b_scale)
            if allow_lin_k and touches_2d and is_base_k and q05_all_k > (0.0042 * b_scale) and int(lining_cand.sum().item()) >= 20:
                sd_l = sd_b0[lining_cand]
                q55 = float(torch.quantile(sd_l, 0.55).item())
                proxy_inner_lining.append(lining_cand & (sd_b0 <= q55))
            else:
                proxy_inner_lining.append(torch.zeros_like(hid))
            if int(hid.sum().item()) > 0:
                print(
                    f"  [Stage 5] Thick-underside seating detected on {cage_names[k]}: "
                    f"{int(hid.sum().item())}/{vp0.shape[0]} proxy verts",
                    flush=True,
                )

        # Build bilateral sagittal-symmetry node pairings for symmetric single-instance parts (keeps left/right
        # shoulders on cloaks/armor perfectly mirror-symmetric through volumetric deformation!)
        from scipy.spatial import cKDTree as _cKDTree
        if "front" in cal_views:
            side_u_np = cal_views["front"].cam.right.astype(np.float64)
        elif "back" in cal_views:
            side_u_np = -cal_views["back"].cam.right.astype(np.float64)
        elif "right" in cal_views:
            side_u_np = cal_views["right"].cam.ray.astype(np.float64)
        elif "left" in cal_views:
            side_u_np = -cal_views["left"].cam.ray.astype(np.float64)
        else:
            side_u_np = cal_views[vnames[0]].cam.right.astype(np.float64)
        side_u_np = side_u_np / max(float(np.linalg.norm(side_u_np)), 1e-12)
        mid_side = float(np.dot(0.5 * (b_v.min(0) + b_v.max(0)), side_u_np))
        side_u_t = torch.tensor(side_u_np, device=device, dtype=torch.float32)
        M_refl_dir = torch.eye(3, device=device, dtype=torch.float32) - 2.0 * torch.outer(side_u_t, side_u_t)

        cage_sym_pairs: list[tuple[torch.Tensor, torch.Tensor] | None] = []
        for k, (idx, c) in enumerate(cages):
            nm = cage_names[k]
            if nm in mirror_source or nm in twin_of:
                cage_sym_pairs.append(None)
                continue
            vp0_np = c.proxy_verts_rest.detach().cpu().numpy().astype(np.float64)
            ext_p = float(np.linalg.norm(vp0_np.max(0) - vp0_np.min(0))) + 1e-6
            vp0_ref = vp0_np - 2.0 * ((vp0_np @ side_u_np) - mid_side)[:, None] * side_u_np[None, :]
            d_p, _ = _cKDTree(vp0_np).query(vp0_ref, k=1)
            if float(np.median(d_p)) / ext_p < 0.038:
                nd_np = c.nodes_rest.detach().cpu().numpy().astype(np.float64)
                nd_ref = nd_np - 2.0 * ((nd_np @ side_u_np) - mid_side)[:, None] * side_u_np[None, :]
                d_n, idx_n = _cKDTree(nd_np).query(nd_ref, k=1)
                valid_n = np.where(d_n < 0.035 * b_scale)[0]
                if len(valid_n) >= 8:
                    cage_sym_pairs.append((
                        torch.tensor(valid_n, device=device, dtype=torch.long),
                        torch.tensor(idx_n[valid_n], device=device, dtype=torch.long),
                    ))
                    continue
            cage_sym_pairs.append(None)

        # Precompute projection matrices & PER-PART occlusion-safe silhouette guard SDFs (in pixels!)
        # Using each part's OWN allowed mask (mv | transitive upper occluders) stops collars/scarves/pods from
        # sliding across underlying garments or poking out onto visible bare neck/skin!
        from scipy.ndimage import distance_transform_edt as _edt

        def _trans_occ(nm: str) -> set[str]:
            res: set[str] = set()
            stk = [nm]
            while stk:
                cur = stk.pop()
                for o, i in grounding.layer_edges:
                    if i == cur and o not in res:
                        res.add(o)
                        stk.append(o)
            return res

        part_sdf_nchw: list[dict[str, torch.Tensor | None]] = []
        for idx, _ in cages:
            bkey = _base_part_key(meshes_in[idx].name)
            occ_set = _trans_occ(bkey)
            p_map: dict[str, torch.Tensor | None] = {}
            for vn in vnames:
                if bkey in grounding.parts:
                    mv = grounding.parts[bkey].masks_union[vn]
                    ma = mv.copy()
                    for oname in occ_set | _rev_occ_map.get((bkey, vn), set()):
                        if oname in grounding.parts:
                            ma |= grounding.parts[oname].masks_union[vn]
                    if int(mv.sum()) >= 20:
                        sdf_px = _edt(~ma).astype(np.float32)
                    else:
                        sdf_px = cal_views[vn].sdf_out_t.detach().cpu().numpy().astype(np.float32)
                    p_map[vn] = torch.tensor(sdf_px, device=device, dtype=torch.float32).view(1, 1, S, S)
                else:
                    p_map[vn] = cal_views[vn].sdf_out_t.view(1, 1, S, S)
            part_sdf_nchw.append(p_map)
        cam_mats = {}
        for vn in vnames:
            cam = cal_views[vn].cam
            r_t = torch.tensor(cam.right, device=device, dtype=torch.float32) * float(cam.px_per_m)
            u_t = -torch.tensor(cam.up, device=device, dtype=torch.float32) * float(cam.px_per_m)
            c_t = torch.tensor(cam.center_3d, device=device, dtype=torch.float32)
            half = 0.5 * float(S)
            bu = half - torch.dot(c_t, r_t)
            bv = half - torch.dot(c_t, u_t)
            cam_mats[vn] = (r_t, bu, u_t, bv)

        # Exact orthographic Z-buffer of the opaque base body in every view so the per-part silhouette guard
        # ONLY constrains vertices actually visible in each view (never penalizing front/side armor like a
        # chamfron or breastplate when occluded behind the base body in the opposite view!).
        with torch.no_grad():
            base_vt = torch.tensor(b_v, device=device, dtype=torch.float32)
            base_ft = torch.tensor(np.ascontiguousarray(base_mesh.faces, dtype=np.int32), device=device, dtype=torch.int32)
            base_vc = torch.ones((len(b_v), 1), device=device, dtype=torch.float32)
            cams_list = [cal_views[vn].cam for vn in vnames]
            _, b_alpha_all, b_depth_all = ren.render_views_vcol(
                base_vt, base_ft, base_vc, None, cams_list, resolution=S, shade=False, antialias=False
            )
            base_z_nchw: dict[str, torch.Tensor] = {}
            base_a_nchw: dict[str, torch.Tensor] = {}
            cam_ray_mats: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
            for vi, vn in enumerate(vnames):
                cam = cams_list[vi]
                base_z_nchw[vn] = (b_depth_all[vi, :, :, 0] * float(cam.effective_z_half)).view(1, 1, S, S)
                base_a_nchw[vn] = b_alpha_all[vi, :, :, 0].view(1, 1, S, S)
                d_t = torch.tensor(cam.ray, device=device, dtype=torch.float32)
                c_t = torch.tensor(cam.center_3d, device=device, dtype=torch.float32)
                cam_ray_mats[vn] = (d_t, torch.dot(c_t, d_t))

            # Universal ground-plane floor support: lock a ground-plane barrier at each floor-contacting part's Stage 4 sole height.
            up_u_np = cal_views[vnames[0]].cam.up.astype(np.float64)
            up_u_np = up_u_np / max(float(np.linalg.norm(up_u_np)), 1e-12)
            up_u_t = torch.tensor(up_u_np, device=device, dtype=torch.float32)
            cage_floor_limit: list[float | None] = []
            for k, (_, c) in enumerate(cages):
                vp0 = c.proxy_verts_rest.detach()
                fl_k = _compute_stage5a_floor_limit(vp0.cpu().numpy(), b_v, up_u_np)
                cage_floor_limit.append(fl_k)

        # Pair modes among caged draped shells
        pair_modes: list[tuple[int, int, str]] = []
        for i in range(len(cages)):
            for j in range(i + 1, len(cages)):
                ni, nj = cage_names[i], cage_names[j]
                if nj in over_edges.get(ni, set()):
                    pair_modes.append((i, j, "i_over_j"))
                elif ni in over_edges.get(nj, set()):
                    pair_modes.append((i, j, "j_over_i"))
                else:
                    pair_modes.append((i, j, "sibling"))

        # Static collision walls for rigid parts so draped shells drape over or tuck under unyielding rigid plates!
        rigid_static_bvhs: dict[str, WarpMeshBVH] = {}
        rigid_static_aabb: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        for rn in rigid_names:
            rm = hi_by_name[rn]
            rv = np.ascontiguousarray(rm.vertices, dtype=np.float32)
            rf = np.ascontiguousarray(rm.faces, dtype=np.int32)
            rigid_static_bvhs[rn] = WarpMeshBVH(rv, rf, device=device)
            rigid_static_aabb[rn] = (
                torch.tensor(rv.min(axis=0), device=device, dtype=torch.float32),
                torch.tensor(rv.max(axis=0), device=device, dtype=torch.float32),
            )
        draped_rigid_pairs: list[tuple[int, str, str]] = []
        for k_idx, dn in enumerate(cage_names):
            for rn in rigid_names:
                if rn in over_edges.get(dn, set()):
                    draped_rigid_pairs.append((k_idx, rn, "draped_over_rigid"))
                elif dn in over_edges.get(rn, set()):
                    draped_rigid_pairs.append((k_idx, rn, "rigid_over_draped"))
                else:
                    draped_rigid_pairs.append((k_idx, rn, "sibling"))

        gap_base = 0.0014 * b_scale
        gap_layer = 0.0024 * b_scale
        near_lat = 0.022 * b_scale

        opt = torch.optim.Adam(node_params, lr=0.0042 * b_scale)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_cage_steps, eta_min=0.08 * 0.0042 * b_scale)
        traj_snap_steps: set[int] = set()
        if trajectory is not None:
            trajectory["stage5_cage_names"] = list(cage_names)
            trajectory["stage5_rigid_names"] = list(rigid_names)
            trajectory["stage5_cage_snapshots"] = []
            traj_snap_steps = set(np.linspace(0, max(n_cage_steps - 1, 0), 8, dtype=int).tolist())

        for step in range(n_cage_steps):
            opt.zero_grad()
            prog = float(step) / max(n_cage_steps - 1, 1)
            w_col = 0.5 + 1.5 * prog

            vps = [c.deform_proxy(node_params[k]) for k, (_, c) in enumerate(cages)]
            for k in range(len(cages)):
                part_bvhs[k].refit(vps[k])

            loss = torch.zeros((), device=device)
            sd_base_list = []

            for k, (_, c) in enumerate(cages):
                vp = vps[k]
                rig_k = cage_rigidity[k]
                # 1. STRONG Stage 4 Rest-Volume Anchor + soft drift barrier + Bilateral Symmetry!
                #    Thick rigid shells automatically receive up to 3.2x stronger rest/SNH stiffness so chamfered
                #    metal armor, canopies & cushions keep crisp geometry while thin cloth drapes smoothly!
                d_rest = (node_params[k] - c.nodes_rest) / b_scale
                d_norm = torch.sqrt((d_rest * d_rest).sum(dim=-1) + 1e-10)
                drift_lim = 0.032 - 0.016 * rig_k
                excess_drift = F.relu(d_norm - drift_lim)
                w_rest = 16.0 + 36.0 * rig_k
                loss = loss + w_rest * (d_rest * d_rest).mean() + (260.0 + 400.0 * rig_k) * (excess_drift * excess_drift).mean()
                if cage_sym_pairs[k] is not None:
                    v_s, j_s = cage_sym_pairs[k]
                    d_refl = d_rest[j_s] @ M_refl_dir.T
                    loss = loss + 360.0 * ((d_rest[v_s] - d_refl) ** 2).mean()

                # 2. Stronger Stable Neo-Hookean Elasticity + Smoothness (prevents cloth folding AND rigid denting!)
                w_snh = 0.95 + 2.65 * rig_k
                w_sm = 0.55 + 1.25 * rig_k
                loss = loss + w_snh * c.snh_energy(node_params[k]) + w_sm * c.smooth_energy(node_params[k])

                # 3. Exact Base Non-Penetration + Gentle Close-Armor Inner-Lining Conformity!
                sd_b = warp_sdf(vp, base_bvh)
                sd_base_list.append(sd_b)
                hid_k = proxy_hidden_inner[k]
                req_b = torch.where(hid_k, -thick_seat_base, gap_base)
                pen_b = F.relu(req_b - sd_b) / b_scale
                loss = loss + w_col * (1200.0 * (pen_b * pen_b).mean() + 2500.0 * (pen_b * pen_b * pen_b).mean())

                lin_k = proxy_inner_lining[k]
                if bool(lin_k.any().item()):
                    seat_gap = F.relu(sd_b[lin_k] - 0.0018 * b_scale) / b_scale
                    loss = loss + (10.0 * seat_gap + 220.0 * (seat_gap * seat_gap)).mean()

                # 4. Crisp Z-Buffered Per-Part Concept Silhouette Guard (keeps visible collars/scarves/armor strictly
                #    inside mv | mo while ignoring vertices genuinely occluded behind the opaque base body!)
                for vn in vnames:
                    sdf_map_vn = part_sdf_nchw[k][vn]
                    if sdf_map_vn is None:
                        continue
                    r_t, bu, u_t, bv = cam_mats[vn]
                    d_t, bd = cam_ray_mats[vn]
                    px_u = vp @ r_t + bu
                    px_v = vp @ u_t + bv
                    gx = (px_u / float(S)) * 2.0 - 1.0
                    gy = (px_v / float(S)) * 2.0 - 1.0
                    grid = torch.stack([gx, gy], dim=-1).view(1, -1, 1, 2)
                    with torch.no_grad():
                        z_v = vp.detach() @ d_t - bd
                        z_base = F.grid_sample(base_z_nchw[vn], grid.detach(), mode="nearest", padding_mode="border", align_corners=False).view(-1)
                        a_base = F.grid_sample(base_a_nchw[vn], grid.detach(), mode="nearest", padding_mode="border", align_corners=False).view(-1)
                        vis_w = ((a_base < 0.5) | (z_v <= z_base + 0.015 * b_scale)).float()
                    sdf_out = F.grid_sample(sdf_map_vn, grid, mode="bilinear", padding_mode="border", align_corners=False).view(-1)
                    spill = (F.relu(sdf_out - 1.5) / float(S)) * vis_w
                    loss = loss + 165.0 * (spill * spill).mean()

                # 4b. Universal Ground-Plane Support Barrier (floor-contacting soles/tires cannot be shoved deeper underground!)
                if cage_floor_limit[k] is not None:
                    below_fl = F.relu(cage_floor_limit[k] - (vp @ up_u_t)) / b_scale
                    loss = loss + 3600.0 * (below_fl * below_fl).mean()

            # 5. View-Gated Bidirectional Inter-part Layer Clearance (respects both topological order & interlocking front/back!)
            for i, j, mode in pair_modes:
                mn1, mx1 = vps[i].min(0).values, vps[i].max(0).values
                mn2, mx2 = vps[j].min(0).values, vps[j].max(0).values
                if not bool(((mx1 + near_lat >= mn2) & (mx2 + near_lat >= mn1)).all().item()):
                    continue
                sd_ij = warp_sdf(vps[i], part_bvhs[j])
                sd_ji = warp_sdf(vps[j], part_bvhs[i])
                req_ij = torch.where(proxy_hidden_inner[i], -thick_seat_layer, gap_layer)
                req_ji = torch.where(proxy_hidden_inner[j], -thick_seat_layer, gap_layer)
                p_ij = F.relu(req_ij - sd_ij) / b_scale
                p_ji = F.relu(req_ji - sd_ji) / b_scale
                loss = loss + w_col * 900.0 * ((p_ij * p_ij).mean() + (p_ji * p_ji).mean())

                if mode in ("i_over_j", "j_over_i") and _allows_radial_layer_order(cage_names[i], cage_names[j]):
                    out_k, in_k = (i, j) if mode == "i_over_j" else (j, i)
                    vp_out = vps[out_k]
                    vp_in = vps[in_k]
                    sd_b_out = sd_base_list[out_k]
                    sd_b_in = sd_base_list[in_k]
                    hid_out = proxy_hidden_inner[out_k]

                    # A) Lift outer layer radially over inner layer — EXCEPT where concept explicitly shows inner in front!
                    with torch.no_grad():
                        dist_in, cp_in, _ = part_bvhs[in_k].query_unsigned(vp_out, max_dist=near_lat * 1.4)
                        near_m = (dist_in < near_lat) & (~hid_out)
                        if near_m.any():
                            idx_all = torch.nonzero(near_m, as_tuple=False).squeeze(-1)
                            _, _, nb_out_nm = base_bvh.query_sdf(vp_out[idx_all])
                            in_vis = _inner_visible_in_front(vp_out[idx_all], nb_out_nm, cage_names[in_k], cage_names[out_k])
                            idx_nm = idx_all[~in_vis]
                            idx_rev = idx_all[in_vis]
                            sd_b_cp = base_bvh.query_sdf(cp_in[idx_nm])[0] if idx_nm.numel() > 0 else None
                            sd_b_cp_rev = base_bvh.query_sdf(cp_in[idx_rev])[0] if idx_rev.numel() > 0 else None
                        else:
                            idx_nm = torch.zeros(0, dtype=torch.long, device=device)
                            idx_rev = torch.zeros(0, dtype=torch.long, device=device)
                            sd_b_cp = sd_b_cp_rev = None
                    if idx_nm.numel() > 0:
                        short_out = F.relu((sd_b_cp + gap_layer) - sd_b_out[idx_nm]) / b_scale
                        loss = loss + w_col * 1100.0 * (short_out * short_out).mean()
                    if idx_rev.numel() > 0:
                        # Interlocking reversal zone (e.g. front chest carapace over harness): keep `out_k` tucked BEHIND `in_k`!
                        short_rev = F.relu((sd_b_out[idx_rev] + gap_layer) - sd_b_cp_rev) / b_scale
                        loss = loss + w_col * 1100.0 * (short_rev * short_rev).mean()

                    # B) Bidirectional inner tuck (skipped where concept explicitly shows inner in front!)
                    with torch.no_grad():
                        dist_out, cp_out, _ = part_bvhs[out_k].query_unsigned(vp_in, max_dist=near_lat * 1.4)
                        near_in = (dist_out < near_lat) & (sd_b_in.detach() > gap_base + 0.002 * b_scale)
                        if near_in.any():
                            idx_in_all = torch.nonzero(near_in, as_tuple=False).squeeze(-1)
                            _, _, nb_in_nm = base_bvh.query_sdf(vp_in[idx_in_all])
                            in_vis_b = _inner_visible_in_front(vp_in[idx_in_all], nb_in_nm, cage_names[in_k], cage_names[out_k])
                            idx_in = idx_in_all[~in_vis_b]
                            sd_b_out_cp = base_bvh.query_sdf(cp_out[idx_in])[0] if idx_in.numel() > 0 else None
                        else:
                            idx_in = torch.zeros(0, dtype=torch.long, device=device)
                            sd_b_out_cp = None
                    if idx_in.numel() > 0:
                        short_in = F.relu((sd_b_in[idx_in] + gap_layer) - sd_b_out_cp) / b_scale
                        loss = loss + w_col * 1400.0 * (short_in * short_in).mean()

            # 5b. Draped-vs-Static-Rigid Obstacle Clearance (draped shells lift over or tuck under unyielding rigid walls!)
            for k_dr, rn, rmode in draped_rigid_pairs:
                mn1, mx1 = vps[k_dr].min(0).values, vps[k_dr].max(0).values
                mn2, mx2 = rigid_static_aabb[rn]
                if not bool(((mx1 + near_lat >= mn2) & (mx2 + near_lat >= mn1)).all().item()):
                    continue
                r_bvh = rigid_static_bvhs[rn]
                vp_dr = vps[k_dr]
                sd_b_dr = sd_base_list[k_dr]
                hid_dr = proxy_hidden_inner[k_dr]
                sd_kr = warp_sdf(vp_dr, r_bvh)
                req_kr = torch.where(hid_dr, -thick_seat_layer, gap_layer)
                p_kr = F.relu(req_kr - sd_kr) / b_scale
                loss = loss + w_col * 900.0 * (p_kr * p_kr).mean()

                if rmode == "draped_over_rigid" and _allows_radial_layer_order(cage_names[k_dr], rn):
                    with torch.no_grad():
                        dist_r, cp_r, _ = r_bvh.query_unsigned(vp_dr, max_dist=near_lat * 1.4)
                        near_m = (dist_r < near_lat) & (~hid_dr)
                        if near_m.any():
                            idx_all = torch.nonzero(near_m, as_tuple=False).squeeze(-1)
                            _, _, nb_dr_nm = base_bvh.query_sdf(vp_dr[idx_all])
                            in_vis = _inner_visible_in_front(vp_dr[idx_all], nb_dr_nm, rn, cage_names[k_dr])
                            idx_nm = idx_all[~in_vis]
                            idx_rev = idx_all[in_vis]
                            sd_b_cp = base_bvh.query_sdf(cp_r[idx_nm])[0] if idx_nm.numel() > 0 else None
                            sd_b_cp_rev = base_bvh.query_sdf(cp_r[idx_rev])[0] if idx_rev.numel() > 0 else None
                        else:
                            idx_nm = torch.zeros(0, dtype=torch.long, device=device)
                            idx_rev = torch.zeros(0, dtype=torch.long, device=device)
                            sd_b_cp = sd_b_cp_rev = None
                    if idx_nm.numel() > 0:
                        short_out = F.relu((sd_b_cp + gap_layer) - sd_b_dr[idx_nm]) / b_scale
                        loss = loss + w_col * 1100.0 * (short_out * short_out).mean()
                    if idx_rev.numel() > 0:
                        short_rev = F.relu((sd_b_dr[idx_rev] + gap_layer) - sd_b_cp_rev) / b_scale
                        loss = loss + w_col * 1100.0 * (short_rev * short_rev).mean()
                elif rmode == "rigid_over_draped" and _allows_radial_layer_order(cage_names[k_dr], rn):
                    with torch.no_grad():
                        dist_r, cp_r, _ = r_bvh.query_unsigned(vp_dr, max_dist=near_lat * 1.4)
                        near_in = (dist_r < near_lat) & (sd_b_dr.detach() > gap_base + 0.002 * b_scale)
                        if near_in.any():
                            idx_in_all = torch.nonzero(near_in, as_tuple=False).squeeze(-1)
                            _, _, nb_in_nm = base_bvh.query_sdf(vp_dr[idx_in_all])
                            in_vis_b = _inner_visible_in_front(vp_dr[idx_in_all], nb_in_nm, cage_names[k_dr], rn)
                            idx_in = idx_in_all[~in_vis_b]
                            sd_b_r_cp = base_bvh.query_sdf(cp_r[idx_in])[0] if idx_in.numel() > 0 else None
                        else:
                            idx_in = torch.zeros(0, dtype=torch.long, device=device)
                            sd_b_r_cp = None
                    if idx_in.numel() > 0:
                        short_in = F.relu((sd_b_dr[idx_in] + gap_layer) - sd_b_r_cp) / b_scale
                        loss = loss + w_col * 1400.0 * (short_in * short_in).mean()

            loss.backward()
            torch.nn.utils.clip_grad_norm_(node_params, 0.03 * b_scale)
            opt.step()
            sched.step()
            if trajectory is not None and step in traj_snap_steps:
                with torch.no_grad():
                    snap_verts = {
                        meshes_in[idx].name: c.lift_highres(node_params[k]).vertices.astype(np.float32).copy()
                        for k, (idx, c) in enumerate(cages)
                    }
                    trajectory["stage5_cage_snapshots"].append({
                        "step": int(step),
                        "loss": float(loss.detach().item()),
                        "verts": snap_verts,
                    })

        # Exact Polar-Jacobian High-Res Lift (~100k verts/part!)
        for k, (idx, c) in enumerate(cages):
            hi_m = c.lift_highres(node_params[k])
            hi_by_name[meshes_in[idx].name] = replace(hi_m, name=meshes_in[idx].name)

    timing["cage_s"] = time.perf_counter() - t0
    print(f"  [Stage 5A] Volumetric cage ({n_cage_steps} steps, {len(cages)} parts) done in {timing['cage_s']:.2f}s", flush=True)

    # Snapshot Stage 5A meshes & audit so the monotonic rollback guard can always revert any part degraded by Pass B/C!
    stage5a_by_name: dict[str, Mesh] = {n: hi_by_name[n] for n in pnames}
    cross_5a, tot_5a = audit_full_stack_crossings(base_mesh, [stage5a_by_name[n] for n in pnames])

    # ==================== STEP 5B: HIGH-RES C2-SMOOTH WELDED CLEARANCE + CROSSING-DRIVEN MICRO-POLISH ====================
    t0 = time.perf_counter()
    hi_gap_base = 0.0011 * b_scale
    hi_gap_layer = 0.0018 * b_scale
    hi_thick_probe_mid = 0.008 * b_scale
    hi_thick_probe_far = 0.016 * b_scale
    hi_thick_seat_base = 0.0055 * b_scale
    hi_thick_seat_layer = 0.0045 * b_scale
    hi_bvhs: dict[str, WarpMeshBVH] = {}
    hi_hidden_inner: dict[str, np.ndarray] = {}

    def _compute_hi_hidden_inner(mesh_in: Mesh, self_bvh: WarpMeshBVH) -> np.ndarray:
        vt = torch.tensor(np.ascontiguousarray(mesh_in.vertices, dtype=np.float32), device=device)
        vn_np = vertex_normals(mesh_in.vertices.astype(np.float64), mesh_in.faces.astype(np.int32)).astype(np.float32)
        vn = torch.tensor(vn_np, device=device, dtype=torch.float32)
        _, _, nb = base_bvh.query_sdf(vt)
        ndot = (vn * nb).sum(dim=-1)
        sd_mid, _, _ = self_bvh.query_sdf(vt + hi_thick_probe_mid * nb)
        p_far = vt + hi_thick_probe_far * nb
        sd_far, _, _ = self_bvh.query_sdf(p_far)
        sd_b_far, _, _ = base_bvh.query_sdf(p_far)
        return (
            (ndot < -0.25)
            & (sd_mid < -0.001 * b_scale)
            & (sd_far < -0.0015 * b_scale)
            & (sd_b_far > 0.004 * b_scale)
        ).cpu().numpy()

    def _clear_base_welded(mesh_in: Mesh, hid_mask: np.ndarray | None = None, rounds: int = 3) -> Mesh:
        if part_rigidity.get(mesh_in.name, 0.0) >= 0.65:
            return mesh_in
        m_cur = mesh_in
        req = np.where(hid_mask, -hi_thick_seat_base, hi_gap_base) if hid_mask is not None else hi_gap_base
        r_v = rest_verts_by_name.get(mesh_in.name)
        m_cap = max_cum_disp_by_name.get(mesh_in.name, max_cum_disp)
        for _ in range(rounds):
            vt = torch.tensor(np.ascontiguousarray(m_cur.vertices, dtype=np.float32), device=device)
            sd, _, nrm = base_bvh.query_sdf(vt)
            need = np.maximum(0.0, req - sd.cpu().numpy())
            hit = need > 1e-6
            if not hit.any():
                break
            m_cur = _smooth_push_welded(
                m_cur, need[:, None] * nrm.cpu().numpy(), hit,
                max_step_m=0.014 * b_scale, smooth_radius_m=0.022 * b_scale,
                rest_verts=r_v, max_total_disp_m=m_cap, ref_scale=b_scale,
            )
        return m_cur

    for pname in topo_names:
        m = hi_by_name[pname]
        idx_orig = pnames.index(pname)
        init_bvh = WarpMeshBVH(m.vertices.astype(np.float32), m.faces.astype(np.int32), device=device)
        hid_m = _compute_hi_hidden_inner(m, init_bvh)
        hi_hidden_inner[pname] = hid_m
        pname_is_rigid = (not part_specs[pname].allow_cage_deform) or (part_rigidity.get(pname, 0.0) >= 0.65)
        under_parts = [b for b in over_edges.get(pname, set()) if b in hi_bvhs]
        has_soft_under = any(part_specs[b].allow_cage_deform and part_rigidity.get(b, 0.0) < 0.65 for b in under_parts)
        if (not part_needs_cage[idx_orig]) and (not has_soft_under):
            hi_bvhs[pname] = init_bvh
            continue

        m = _clear_base_welded(m, hid_mask=hid_m, rounds=3)

        # Clear underlying layers strictly in topological order (outer over inner) with view-conditioned visibility!
        for bname in under_parts:
            if not _aabb_overlap(m, hi_by_name[bname], pad=0.025 * b_scale):
                continue

            # Step 1: Bidirectional inner tuck on `bname` under `pname` (skipping zones where `bname` is visibly in front,
            #         non-concentric pairs, and rigid thick shells so chamfered armor never dents!)
            radial_ok = _allows_radial_layer_order(pname, bname)
            m_bvh_tmp = WarpMeshBVH(m.vertices.astype(np.float32), m.faces.astype(np.int32), device=device)
            mb_under = hi_by_name[bname]
            hid_under = hi_hidden_inner.get(bname)
            if radial_ok and part_rigidity.get(bname, 0.0) < 0.65:
                for _ in range(3):
                    vt_u = torch.tensor(np.ascontiguousarray(mb_under.vertices, dtype=np.float32), device=device)
                    dist_o, cp_o, _ = m_bvh_tmp.query_unsigned(vt_u, max_dist=0.045 * b_scale)
                    near_u = dist_o < 0.032 * b_scale
                    if not bool(near_u.any().item()):
                        break
                    idx_u = torch.nonzero(near_u, as_tuple=False).squeeze(-1)
                    sd_base_u, _, nrm_base_u = base_bvh.query_sdf(vt_u[idx_u])
                    in_vis_u = _inner_visible_in_front(vt_u[idx_u], nrm_base_u, bname, pname)
                    if bool(in_vis_u.all().item()):
                        break
                    keep_u = ~in_vis_u
                    idx_u = idx_u[keep_u]
                    sd_base_u = sd_base_u[keep_u]
                    nrm_base_u = nrm_base_u[keep_u]
                    sd_base_ocp, _, _ = base_bvh.query_sdf(cp_o[idx_u])
                    over_rad = F.relu((sd_base_u + hi_gap_layer) - sd_base_ocp)
                    avail_u = F.relu(sd_base_u - (hi_gap_base + 0.0015 * b_scale))
                    tuck_u = torch.minimum(over_rad, 0.85 * avail_u).clamp(max=0.016 * b_scale)
                    hit_u = tuck_u > 1e-5
                    if not bool(hit_u.any().item()):
                        break
                    u_idx_np = idx_u[hit_u].cpu().numpy()
                    push_u = np.zeros_like(mb_under.vertices)
                    mask_u = np.zeros(len(mb_under.vertices), dtype=bool)
                    push_u[u_idx_np] = -(tuck_u[hit_u, None] * nrm_base_u[hit_u]).cpu().numpy()
                    mask_u[u_idx_np] = True
                    mb_under = _smooth_push_welded(
                        mb_under, push_u, mask_u, max_step_m=0.012 * b_scale, smooth_radius_m=0.020 * b_scale,
                        rest_verts=rest_verts_by_name[bname], max_total_disp_m=max_cum_disp_by_name[bname],
                        ref_scale=b_scale,
                    )
                    mb_under = _clear_base_welded(mb_under, hid_mask=hid_under, rounds=1)
                hi_by_name[bname] = mb_under
                hi_bvhs[bname] = WarpMeshBVH(mb_under.vertices.astype(np.float32), mb_under.faces.astype(np.int32), device=device)

            if pname_is_rigid:
                continue

            # Step 2: Lift outer layer `pname` cleanly above tucked `bname` (or tuck `pname` behind where `bname` is visibly in front!)
            b_bvh = hi_bvhs[bname]
            hid_m_t = torch.tensor(hid_m, device=device, dtype=torch.bool)
            req_l_t = torch.where(hid_m_t, -hi_thick_seat_layer, hi_gap_layer)
            for _ in range(4):
                vt = torch.tensor(np.ascontiguousarray(m.vertices, dtype=np.float32), device=device)
                dist_b, cp_b, _ = b_bvh.query_unsigned(vt, max_dist=0.045 * b_scale)
                near_m = (dist_b < 0.032 * b_scale) & (~hid_m_t)
                sd_b, _, nrm_b = b_bvh.query_sdf(vt)
                sd_base_m, _, nrm_base_m = base_bvh.query_sdf(vt)

                push = np.zeros_like(m.vertices)
                hit = np.zeros(len(m.vertices), dtype=bool)

                if radial_ok and bool(near_m.any().item()):
                    idx_nm = torch.nonzero(near_m, as_tuple=False).squeeze(-1)
                    in_vis_m = _inner_visible_in_front(vt[idx_nm], nrm_base_m[idx_nm], bname, pname)
                    sd_base_cp, _, _ = base_bvh.query_sdf(cp_b[idx_nm])
                    # Normal outer-over-inner lift
                    idx_norm = idx_nm[~in_vis_m]
                    if idx_norm.numel() > 0:
                        rad_need = torch.clamp(F.relu((sd_base_cp[~in_vis_m] + hi_gap_layer) - sd_base_m[idx_norm]), max=0.022 * b_scale)
                        rad_hit = rad_need > 1e-6
                        if bool(rad_hit.any().item()):
                            hi_idx = idx_norm[rad_hit].cpu().numpy()
                            push[hi_idx] = (rad_need[rad_hit, None] * nrm_base_m[idx_norm[rad_hit]]).cpu().numpy()
                            hit[hi_idx] = True
                    # Interlocking front/back reversal: tuck `pname` cleanly BEHIND visibly-front `bname`!
                    idx_rev = idx_nm[in_vis_m]
                    if idx_rev.numel() > 0:
                        over_rev = F.relu((sd_base_m[idx_rev] + hi_gap_layer) - sd_base_cp[in_vis_m])
                        avail_rev = F.relu(sd_base_m[idx_rev] - (hi_gap_base + 0.0012 * b_scale))
                        tuck_rev = torch.minimum(over_rev, 0.85 * avail_rev).clamp(max=0.018 * b_scale)
                        rev_hit = tuck_rev > 1e-5
                        if bool(rev_hit.any().item()):
                            ri_idx = idx_rev[rev_hit].cpu().numpy()
                            push[ri_idx] = -(tuck_rev[rev_hit, None] * nrm_base_m[idx_rev[rev_hit]]).cpu().numpy()
                            hit[ri_idx] = True

                # Direct inner-mesh SDF wall clearance (skip reversal zone where we already tucked behind!)
                pen_wall = torch.clamp(F.relu(req_l_t - sd_b), max=0.016 * b_scale)
                m_wall = pen_wall > 1e-6
                if bool(m_wall.any().item()):
                    wi_t = torch.nonzero(m_wall, as_tuple=False).squeeze(-1)
                    in_vis_w = _inner_visible_in_front(vt[wi_t], nrm_base_m[wi_t], bname, pname)
                    wi_t = wi_t[~in_vis_w]
                    if wi_t.numel() > 0:
                        w_dir = nrm_b[wi_t]
                        nb_m = nrm_base_m[wi_t]
                        inward = (w_dir * nb_m).sum(dim=-1, keepdim=True).clamp(max=0.0)
                        w_dir = F.normalize(w_dir - inward * nb_m + 0.35 * nb_m, dim=-1)
                        wi = wi_t.cpu().numpy()
                        p_wall = (pen_wall[wi_t, None] * w_dir).cpu().numpy()
                        use_w = np.linalg.norm(p_wall, axis=1) > np.linalg.norm(push[wi], axis=1)
                        push[wi[use_w]] = p_wall[use_w]
                        hit[wi] = True

                if not hit.any():
                    break
                m = _smooth_push_welded(
                    m, push, hit, max_step_m=0.014 * b_scale, smooth_radius_m=0.020 * b_scale,
                    rest_verts=rest_verts_by_name[pname], max_total_disp_m=max_cum_disp_by_name[pname],
                    ref_scale=b_scale,
                )

        # Clear sibling parts gently (skip local denting on rigid thick shells!)
        if not pname_is_rigid:
            for sname, s_bvh in hi_bvhs.items():
                if sname in under_parts or not _aabb_overlap(m, hi_by_name[sname], pad=0.01 * b_scale):
                    continue
                for _ in range(2):
                    vt = torch.tensor(np.ascontiguousarray(m.vertices, dtype=np.float32), device=device)
                    sd_s, _, nrm_s = s_bvh.query_sdf(vt)
                    need = np.maximum(0.0, 0.0012 * b_scale - sd_s.cpu().numpy())
                    hit = need > 1e-6
                    if not hit.any():
                        break
                    m = _smooth_push_welded(
                        m, need[:, None] * nrm_s.cpu().numpy(), hit,
                        max_step_m=0.010 * b_scale, smooth_radius_m=0.016 * b_scale,
                        rest_verts=rest_verts_by_name[pname], max_total_disp_m=max_cum_disp_by_name[pname],
                        ref_scale=b_scale,
                    )

        m = _clear_base_welded(m, hid_mask=hid_m, rounds=2)
        hi_by_name[pname] = m
        hi_bvhs[pname] = WarpMeshBVH(m.vertices.astype(np.float32), m.faces.astype(np.int32), device=device)

    # Pass C: Exact Crossing-Driven Welded Micro-Polish (using ipctk collision detection, up to 6 fast dirty-tracked rounds!)
    if run_ipctk_polish:
        dirty: set[str] = {pnames[i] for i in cage_indices}
        for _rnd in range(6):
            next_dirty: set[str] = set()
            for pname in topo_names:
                if pname not in dirty or part_rigidity.get(pname, 0.0) >= 0.65:
                    continue
                m = hi_by_name[pname]
                hid_m = hi_hidden_inner.get(pname)
                cnt, _, vb_hit = count_intermesh_crossings(base_mesh, m)
                if cnt > 0 and len(vb_hit) > 0:
                    vt = torch.tensor(np.ascontiguousarray(m.vertices[vb_hit], dtype=np.float32), device=device)
                    sd, _, nrm = base_bvh.query_sdf(vt)
                    sd_np = sd.cpu().numpy()
                    if hid_m is not None:
                        keep = (~hid_m[vb_hit]) | (sd_np < -hi_thick_seat_base)
                        vb_hit = vb_hit[keep]
                        sd_np = sd_np[keep]
                        nrm_np = nrm.cpu().numpy()[keep]
                    else:
                        nrm_np = nrm.cpu().numpy()
                    if len(vb_hit) > 0:
                        next_dirty.add(pname)
                        step_push = np.maximum(0.0014 * b_scale, hi_gap_base - sd_np + 0.0012 * b_scale)
                        push = np.zeros_like(m.vertices)
                        mask = np.zeros(len(m.vertices), dtype=bool)
                        push[vb_hit] = step_push[:, None] * nrm_np
                        mask[vb_hit] = True
                        m = _smooth_push_welded(
                            m, push, mask, max_step_m=0.010 * b_scale, smooth_radius_m=0.018 * b_scale,
                            rest_verts=rest_verts_by_name[pname], max_total_disp_m=max_cum_disp_by_name[pname],
                            ref_scale=b_scale,
                        )
                        hi_by_name[pname] = m
                        hi_bvhs[pname] = WarpMeshBVH(m.vertices.astype(np.float32), m.faces.astype(np.int32), device=device)

            for i_idx in range(len(topo_names)):
                for j_idx in range(i_idx + 1, len(topo_names)):
                    na, nb = topo_names[i_idx], topo_names[j_idx]  # nb is outer or later sibling
                    if na not in dirty and nb not in dirty:
                        continue
                    ma, mb = hi_by_name[na], hi_by_name[nb]
                    if not _aabb_overlap(ma, mb, pad=0.005 * b_scale):
                        continue
                    cnt, va_hit, vb_hit = count_intermesh_crossings(ma, mb)
                    if cnt == 0:
                        continue
                    is_ordered = na in over_edges.get(nb, set())
                    hid_b = hi_hidden_inner.get(nb)
                    hid_a = hi_hidden_inner.get(na)

                    if is_ordered and hid_b is not None and len(vb_hit) > 0:
                        vt_chk = torch.tensor(np.ascontiguousarray(mb.vertices[vb_hit], dtype=np.float32), device=device)
                        sd_a_chk, _, _ = hi_bvhs[na].query_sdf(vt_chk)
                        keep_b = (~hid_b[vb_hit]) | (sd_a_chk.cpu().numpy() < -hi_thick_seat_layer)
                        vb_hit = vb_hit[keep_b]
                        if len(vb_hit) == 0:
                            continue

                    # 1) When inner layer na protrudes through outer layer nb (and na is NOT visibly in front, and na is soft!), tuck na inward!
                    if is_ordered and len(va_hit) > 0 and part_rigidity.get(na, 0.0) < 0.65:
                        vt_a = torch.tensor(np.ascontiguousarray(ma.vertices[va_hit], dtype=np.float32), device=device)
                        sd_base_a, _, nrm_base_a = base_bvh.query_sdf(vt_a)
                        in_vis_a = _inner_visible_in_front(vt_a, nrm_base_a, na, nb).cpu().numpy()
                        avail = np.maximum(0.0, sd_base_a.cpu().numpy() - (hi_gap_base + 0.0015 * b_scale))
                        tuck = np.where(in_vis_a, 0.0, np.minimum(0.010 * b_scale, 0.75 * avail))
                        if (tuck > 1e-5).any():
                            next_dirty.add(na)
                            push_a = np.zeros_like(ma.vertices)
                            mask_a = np.zeros(len(ma.vertices), dtype=bool)
                            push_a[va_hit] = -tuck[:, None] * nrm_base_a.cpu().numpy()
                            mask_a[va_hit] = tuck > 1e-5
                            ma = _smooth_push_welded(
                                ma, push_a, mask_a, max_step_m=0.010 * b_scale, smooth_radius_m=0.016 * b_scale,
                                rest_verts=rest_verts_by_name[na], max_total_disp_m=max_cum_disp_by_name[na],
                                ref_scale=b_scale,
                            )
                            ma = _clear_base_welded(ma, hid_mask=hid_a, rounds=1)
                            hi_by_name[na] = ma
                            hi_bvhs[na] = WarpMeshBVH(ma.vertices.astype(np.float32), ma.faces.astype(np.int32), device=device)

                    # 2) Resolve remaining crossings on nb (skip denting rigid thick shells!)
                    if len(vb_hit) > 0 and part_rigidity.get(nb, 0.0) < 0.65:
                        next_dirty.add(nb)
                        vt_b = torch.tensor(np.ascontiguousarray(mb.vertices[vb_hit], dtype=np.float32), device=device)
                        sd_base_b, _, nrm_base_b = base_bvh.query_sdf(vt_b)
                        if is_ordered:
                            in_vis_b = _inner_visible_in_front(vt_b, nrm_base_b, na, nb).cpu().numpy()
                            _, cp_a, _ = hi_bvhs[na].query_unsigned(vt_b, max_dist=0.05 * b_scale)
                            sd_base_cp, _, _ = base_bvh.query_sdf(cp_a)
                            sd_b_np = sd_base_b.cpu().numpy()
                            sd_cp_np = sd_base_cp.cpu().numpy()
                            rad_gap = sd_cp_np - sd_b_np
                            lift_push = np.maximum(0.0020 * b_scale, rad_gap + hi_gap_layer + 0.0012 * b_scale)
                            avail_b = np.maximum(0.0, sd_b_np - (hi_gap_base + 0.0012 * b_scale))
                            tuck_b = -np.minimum(np.maximum(0.0018 * b_scale, sd_b_np - sd_cp_np + hi_gap_layer), 0.80 * avail_b)
                            step_push = np.where(in_vis_b, tuck_b, lift_push)
                            w_dir_np = nrm_base_b.cpu().numpy()
                        else:
                            sd_a, _, nrm_a = hi_bvhs[na].query_sdf(vt_b)
                            inward = (nrm_a * nrm_base_b).sum(dim=-1, keepdim=True).clamp(max=0.0)
                            w_dir = F.normalize(nrm_a - inward * nrm_base_b + 0.35 * nrm_base_b, dim=-1)
                            step_push = np.maximum(0.0016 * b_scale, hi_gap_layer - sd_a.cpu().numpy() + 0.0012 * b_scale)
                            w_dir_np = w_dir.cpu().numpy()
                        push = np.zeros_like(mb.vertices)
                        mask = np.zeros(len(mb.vertices), dtype=bool)
                        push[vb_hit] = step_push[:, None] * w_dir_np
                        mask[vb_hit] = np.abs(step_push) > 1e-6
                        if mask.any():
                            mb = _smooth_push_welded(
                                mb, push, mask, max_step_m=0.010 * b_scale, smooth_radius_m=0.016 * b_scale,
                                rest_verts=rest_verts_by_name[nb], max_total_disp_m=max_cum_disp_by_name[nb],
                                ref_scale=b_scale,
                            )
                            mb = _clear_base_welded(mb, hid_mask=hid_b, rounds=1)
                        hi_by_name[nb] = mb
                        hi_bvhs[nb] = WarpMeshBVH(mb.vertices.astype(np.float32), mb.faces.astype(np.int32), device=device)

            if not next_dirty:
                break
            dirty = next_dirty

    timing["polish_s"] = time.perf_counter() - t0

    # ==================== STEP 5D: MANDATORY PER-PART MONOTONIC CROSSING ROLLBACK GUARD ====================
    t0 = time.perf_counter()
    final_meshes = [hi_by_name[n] for n in pnames]
    cross_after, tot_after = audit_full_stack_crossings(base_mesh, final_meshes)

    def _inc_cross(cmap: dict[str, int], nm: str) -> int:
        return sum(v for k, v in cmap.items() if nm in k.split("<->"))

    # Per-part monotonic check: if Pass B/C (or 5A) regressed crossings on any part, test reverting that part
    # to Stage 5A (and Stage 4) and accept immediately whenever total stack crossings strictly decrease!
    for idx_p, pname in enumerate(pnames):
        inc_now = _inc_cross(cross_after, pname)
        inc_5a = _inc_cross(cross_5a, pname)
        inc_4 = _inc_cross(cross_before, pname)
        if inc_now > inc_5a:
            cand = list(final_meshes)
            cand[idx_p] = stage5a_by_name[pname]
            c_try, t_try = audit_full_stack_crossings(base_mesh, cand)
            if t_try < tot_after:
                print(
                    f"  [Stage 5 Rollback] Reverted '{pname}' -> Stage 5A (crossings {tot_after}->{t_try})",
                    flush=True,
                )
                final_meshes, cross_after, tot_after = cand, c_try, t_try
                hi_by_name[pname] = stage5a_by_name[pname]
        inc_now = _inc_cross(cross_after, pname)
        if inc_now > inc_4:
            cand = list(final_meshes)
            cand[idx_p] = stage4_by_name[pname]
            c_try, t_try = audit_full_stack_crossings(base_mesh, cand)
            if t_try < tot_after:
                print(
                    f"  [Stage 5 Rollback] Reverted '{pname}' -> Stage 4 (crossings {tot_after}->{t_try})",
                    flush=True,
                )
                final_meshes, cross_after, tot_after = cand, c_try, t_try
                hi_by_name[pname] = stage4_by_name[pname]

    # Global monotonic floor: guarantee Stage 5 NEVER returns worse total crossings than Stage 5A or Stage 4!
    if tot_5a < tot_after:
        print(f"  [Stage 5 Rollback] Global revert -> Stage 5A ({tot_after}->{tot_5a})", flush=True)
        final_meshes = [stage5a_by_name[n] for n in pnames]
        cross_after, tot_after = cross_5a, tot_5a
    if tot_before < tot_after:
        print(f"  [Stage 5 Rollback] Global revert -> Stage 4 ({tot_after}->{tot_before})", flush=True)
        final_meshes = [stage4_by_name[n] for n in pnames]
        cross_after, tot_after = cross_before, tot_before

    timing["audit_after_s"] = time.perf_counter() - t0
    timing["total_s"] = time.perf_counter() - t_all
    print(
        f"  [Stage 5] Crossings AFTER  polish: total={tot_after} (was {tot_before})  "
        f"time={timing['total_s']:.2f}s  {cross_after}",
        flush=True,
    )

    if trajectory is not None:
        trajectory["stage5_cross_before"] = int(tot_before)
        trajectory["stage5_cross_5a"] = int(tot_5a)
        trajectory["stage5_cross_after"] = int(tot_after)
        trajectory["stage5_cross_before_map"] = dict(cross_before)
        trajectory["stage5_cross_after_map"] = dict(cross_after)
        trajectory["stage5_stage4_verts"] = {n: stage4_by_name[n].vertices.astype(np.float32).copy() for n in pnames}
        trajectory["stage5_5r_verts"] = {n: hi_by_name[n].vertices.astype(np.float32).copy() for n in rigid_names if n in hi_by_name}
        trajectory["stage5_final_verts"] = {m.name: m.vertices.astype(np.float32).copy() for m in final_meshes}

    if save_proof is not None:
        _save_stage5_proof(base_mesh, final_meshes, cal_views, ren, Path(save_proof), mirror_source=mirror_source)

    part_info_out: dict[str, PartDeformInfo] = {}
    for fm in final_meshes:
        spec_f = part_specs[fm.name]
        s4_mesh = stage4_by_name[fm.name]
        reverted_to_s4 = (fm is s4_mesh) or np.allclose(fm.vertices, s4_mesh.vertices, atol=1e-7)
        if spec_f.allow_cage_deform:
            deformed_f = not reverted_to_s4
            s_fit_f, dt_fit_f = 1.0, (0.0, 0.0, 0.0)
        else:
            deformed_f = False
            s_fit_f, dt_fit_f = (
                (1.0, (0.0, 0.0, 0.0))
                if reverted_to_s4
                else rigid_fit_deltas.get(fm.name, (1.0, (0.0, 0.0, 0.0)))
            )
        part_info_out[fm.name] = PartDeformInfo(
            kinematic_class=spec_f.kinematic_class,
            attachment_mode=spec_f.attachment_mode,
            deformed=deformed_f,
            rigid_fit_scale=s_fit_f,
            rigid_fit_shift=dt_fit_f,
        )

    return DeformResult(
        meshes=final_meshes,
        crossings_before=cross_before,
        crossings_after=cross_after,
        total_before=tot_before,
        total_after=tot_after,
        timing_s=timing,
        part_info=part_info_out,
    )


_PART_COLORS = [
    (0.90, 0.30, 0.30),
    (0.18, 0.76, 0.56),
    (0.95, 0.76, 0.25),
    (0.95, 0.50, 0.20),
    (0.60, 0.38, 0.94),
    (0.30, 0.65, 0.96),
]


def _save_stage5_proof(
    base_mesh: Mesh,
    part_meshes: list[Mesh],
    cal_views: dict[str, CalibratedConceptView],
    ren: NvDiffRenderer,
    out_path: Path,
    device: str = "cuda",
    mirror_source: dict[str, str] | None = None,
) -> None:
    """Save 3-row visual proof: Row 1 Concept, Row 2 V5 Stage 5 Final Textured, Row 3 V5 Stage 5 By-Part."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    vnames = [vn for vn in CARDINAL_VIEWS if vn in cal_views]
    cams = [cal_views[vn].cam for vn in vnames]
    RES = 512

    base_gpu = build_gpu_mesh(base_mesh, "base", center=False, proxy_faces=len(base_mesh.faces), bvh_faces=2000, device=device)
    part_gpus = [build_gpu_mesh(m, m.name, center=False, proxy_faces=len(m.faces), bvh_faces=2000, device=device) for m in part_meshes]

    v_list = [base_gpu.verts_full]
    f_list = [base_gpu.faces_full]
    n_list = [base_gpu.norms_full]
    c_tex = [base_gpu.vcol_full]
    c_bp = [torch.full_like(base_gpu.vcol_full, 0.86)]
    off = base_gpu.verts_full.shape[0]

    # Match color index by base part name so mirror twins share the same part color!
    ms = mirror_source or {}
    base_names: list[str] = []
    for m, gm in zip(part_meshes, part_gpus):
        bn = ms.get(m.name, m.name)
        if bn not in base_names:
            base_names.append(bn)
        col = _PART_COLORS[base_names.index(bn) % len(_PART_COLORS)]
        v_list.append(gm.verts_full)
        f_list.append(gm.faces_full + off)
        n_list.append(gm.norms_full)
        c_tex.append(gm.vcol_full)
        c_bp.append(torch.tensor(col, device=device, dtype=torch.float32).view(1, 3).expand(gm.verts_full.shape[0], 3))
        off += gm.verts_full.shape[0]

    V_all = torch.cat(v_list, dim=0)
    F_all = torch.cat(f_list, dim=0)
    N_all = torch.cat(n_list, dim=0)

    rgb_tex, _, _ = ren.render_views_vcol(V_all, F_all, torch.cat(c_tex, dim=0), N_all, cams, resolution=RES, shade=True, bg_color=0.47)
    rgb_bp, _, _ = ren.render_views_vcol(V_all, F_all, torch.cat(c_bp, dim=0), N_all, cams, resolution=RES, shade=True, bg_color=0.47)

    r1 = np.concatenate([cv2.resize(cal_views[vn].rgb, (RES, RES)) for vn in vnames], axis=1)
    r2 = np.concatenate([(rgb_tex[vi].detach().cpu().numpy().clip(0, 1) * 255).astype(np.uint8) for vi in range(len(vnames))], axis=1)
    r3 = np.concatenate([(rgb_bp[vi].detach().cpu().numpy().clip(0, 1) * 255).astype(np.uint8) for vi in range(len(vnames))], axis=1)
    grid = np.concatenate([r1, r2, r3], axis=0)
    cv2.imwrite(str(out_path), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))
